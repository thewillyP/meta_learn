from collections.abc import Callable
import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from pyrsistent import pmap

from meta_learn_lib.choices.activations import Tanh, activation
from meta_learn_lib.choices.initializers import Constant
from meta_learn_lib.choices.starters import Fresh
from meta_learn_lib.environment.env import Env
from meta_learn_lib.environment.record import recordwise, restrict_keys
from meta_learn_lib.environment.shared_gradient import SharedGradient, SummedAfter, SummedInside
from meta_learn_lib.language.build import build
from meta_learn_lib.language.layout import layout
from meta_learn_lib.language.term import Term
from meta_learn_lib.lib_types import DATA
from meta_learn_lib.library.layers import conv2d, source
from meta_learn_lib.library.learning_rules import rtrl
from meta_learn_lib.library.optimizers import sgd
from meta_learn_lib.library.wiring import total
from meta_learn_lib.utility.util import to_vector

from .by_hand import Weights, weights_of
from .small_programs import (
    WEIGHTS,
    batched_rnn_loss,
    one_training_step,
    random_batches,
    rnn_cell,
    started,
    train_then_validate,
    value_and_gradient,
)

type Run[Y] = Callable[[Term[tuple[()], Y], Env, Env, Env], tuple[Y, Env]]

FEW, MANY = 8, 64
CHANNELS = 32
IMAGE = (CHANNELS, 4, 4)

loss = batched_rnn_loss(rnn_cell, SummedInside())
training_step = one_training_step(
    loss,
    sgd(
        trained=(WEIGHTS, Fresh()),
        learning_rate=("lr", Constant(0.3)),
        weight_decay=("wd", Constant(0.01)),
        momentum=("mom", Constant(0.0)),
        optstate="opt",
    ),
)
STEP = {
    "backpropagation": training_step,
    "rtrl": training_step.gradient(
        rtrl(targets=frozenset({"lr", "wd"}), states=WEIGHTS, influence="influence_of_hyperparameters")
    ),
}
CARRIED_BY_STEP = {
    "backpropagation": WEIGHTS,
    "rtrl": frozenset({"influence_of_hyperparameters"}),
}


def value_and_last_state[Y](
    program: Term[tuple[()], Y],
    parameters: Env,
    state: Env,
    data: Env,
) -> tuple[Y, Env]:
    everything = recordwise().mappend(parameters, data)
    (after, value), _ = build(program).step.arrow.run((everything, (state, ()))).value
    return value, after


def work_bytes[Y](run: Run[Y], program: Term[tuple[()], Y], parameters: Env, state: Env, data: Env) -> int:
    compiled = eqx.filter_jit(run, donate="none").lower(program, parameters, state, data).compile()  # pyright: ignore[reportFunctionMemberAccess]
    return compiled.compiled.memory_analysis().temp_size_in_bytes


def bytes_per_training_step(run: Run[jax.Array], outer: str) -> tuple[float, int]:
    def bytes_for(steps: int) -> tuple[int, int]:
        program = train_then_validate(step=STEP[outer], steps=steps, validation=loss)
        parameters, state = started(program)
        data = recordwise().mappend(
            random_batches(name="train_", leading=(steps,), number=1),
            random_batches(name="val_", leading=(), number=2),
        )
        carried = to_vector(restrict_keys(CARRIED_BY_STEP[outer])(state)).vector
        return work_bytes(run, program, parameters, state, data), carried.nbytes

    few, carried = bytes_for(FEW)
    many, _ = bytes_for(MANY)
    assert few > 0
    return (many - few) / (MANY - FEW), carried


@pytest.mark.parametrize("outer", STEP)
def test_running_forward_only_does_not_keep_every_step(outer: str):
    growth, carried = bytes_per_training_step(value_and_last_state, outer)
    assert growth < carried


@pytest.mark.parametrize("outer", STEP)
def test_running_backward_does_keep_every_step(outer: str):
    growth, carried = bytes_per_training_step(value_and_gradient, outer)
    assert growth >= carried


def test_running_forward_needs_no_more_memory_per_step_than_plain_jax():
    def loss_by_hand(weights: Weights, x: jax.Array, y: jax.Array) -> jax.Array:
        def one_example(xs: jax.Array, label: jax.Array) -> jax.Array:
            def step(h: jax.Array, x_now: jax.Array) -> tuple[jax.Array, None]:
                return jnp.tanh(weights["W"] @ h + weights["U"] @ x_now + weights["b"]), None

            h, _ = jax.lax.scan(step, jnp.zeros(weights["b"].shape), xs)
            return -jax.nn.log_softmax(weights["V"] @ h + weights["c"])[label]

        return jnp.mean(jax.vmap(one_example)(x, y))

    def train_by_hand(weights: Weights, x: jax.Array, y: jax.Array) -> Weights:
        def step(held: Weights, batch: tuple[jax.Array, jax.Array]) -> tuple[Weights, None]:
            x_now, y_now = batch
            gradient = jax.grad(loss_by_hand)(held, x_now, y_now)
            return {name: w - 0.3 * (gradient[name] + 0.01 * w) for name, w in held.items()}, None

        trained, _ = jax.lax.scan(step, weights, (x, y))
        return trained

    def bytes_for(steps: int) -> int:
        _, state = started(training_step)
        data = random_batches(name="", leading=(steps,), number=1).data
        compiled = jax.jit(train_by_hand).lower(weights_of(state), data["x"], data["y"]).compile()
        return compiled.memory_analysis().temp_size_in_bytes  # pyright: ignore[reportOptionalMemberAccess]

    growth, _ = bytes_per_training_step(value_and_last_state, "rtrl")
    assert growth <= (bytes_for(MANY) - bytes_for(FEW)) / (MANY - FEW)


def test_a_scanned_oho_does_not_keep_the_influence_of_every_meta_step():
    meta_learner = sgd(
        trained=(frozenset({"lr", "wd"}), Fresh()),
        learning_rate=("meta_lr", Constant(0.01)),
        weight_decay=("meta_wd", Constant(0.0)),
        momentum=("meta_mom", Constant(0.0)),
        optstate="meta_opt",
    )
    meta_step = one_training_step(train_then_validate(step=STEP["rtrl"], steps=1, validation=loss), meta_learner)

    def bytes_for(meta_steps: int) -> tuple[int, int]:
        program = meta_step.scan(to_scan=frozenset(layout(meta_step)), length=meta_steps)
        parameters, state = started(program)
        data = recordwise().mappend(
            random_batches(name="train_", leading=(meta_steps, 1), number=1),
            random_batches(name="val_", leading=(meta_steps,), number=2),
        )
        influence = state.influences["influence_of_hyperparameters"]
        return work_bytes(value_and_last_state, program, parameters, state, data), influence.nbytes

    few, influence = bytes_for(FEW)
    many, _ = bytes_for(MANY)
    assert few > 0
    assert (many - few) / (MANY - FEW) < influence


def bytes_per_example(shared_gradient: SharedGradient) -> tuple[float, int]:
    kernel = conv2d(
        c_in=CHANNELS,
        c_out=CHANNELS,
        kernel_size=3,
        stride=1,
        padding=1,
        use_bias=False,
        weights="K",
    )
    example = source("x", IMAGE) >> kernel >> activation(Tanh())

    def bytes_for(size: int) -> tuple[int, int]:
        program = example.batch(to_map=frozenset({"x"}), size=size, shared_gradient=shared_gradient) >> total()
        parameters, state = started(program)
        images = Env(data=pmap({"x": DATA(jax.random.normal(jax.random.key(1), (size, *IMAGE)))}))
        weights = parameters.convs["K"].weight
        return work_bytes(value_and_gradient, program, parameters, state, images), weights.nbytes

    few, weights = bytes_for(FEW)
    many, _ = bytes_for(MANY)
    assert few > 0
    return (many - few) / (MANY - FEW), weights


def test_summed_inside_makes_no_weight_gradient_per_example():
    growth, weights = bytes_per_example(SummedInside())
    assert growth < weights / 2


def test_summed_after_makes_one_weight_gradient_per_example():
    growth, weights = bytes_per_example(SummedAfter())
    assert growth >= weights
