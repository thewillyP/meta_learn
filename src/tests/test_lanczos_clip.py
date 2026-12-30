import math
import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from pyrsistent import pmap

from meta_learn_lib.choices.activations import Tanh
from meta_learn_lib.choices.influence_clips import (
    ClipInput,
    ColumnClip,
    Highest,
    HowManyClipped,
    InfluenceClip,
    LanczosClip,
    Lowest,
    influence_clip,
)
from meta_learn_lib.choices.initializers import Constant, Zeros
from meta_learn_lib.choices.norms import NoNorm
from meta_learn_lib.choices.products import Relative
from meta_learn_lib.choices.starters import Fresh, Stored
from meta_learn_lib.choices.step_changes import Damped, Mixed
from meta_learn_lib.environment.env import Env
from meta_learn_lib.environment.learning_rule import LearningRule
from meta_learn_lib.environment.record import fold, recordwise
from meta_learn_lib.environment.shared_gradient import SummedInside
from meta_learn_lib.language.build import build
from meta_learn_lib.lib_types import DATA, JACOBIAN, PRNG
from meta_learn_lib.library.layers import recall, rnn, source
from meta_learn_lib.library.learning_rules import (
    changed,
    column_clipped,
    finite_difference,
    lanczos_clipped,
    rtrl,
    uoro,
)
from meta_learn_lib.library.optimizers import sgd
from meta_learn_lib.library.wiring import drop, total
from meta_learn_lib.utility.distributions import rademacher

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

SIZE = 60
INPUTS = 2
STATE = frozenset({"h"})
OUTSIDE = (-2.5, 1.8, 3.1)
LOGS = (("lowest", Lowest()), ("highest", Highest()), ("clipped", HowManyClipped()))

cell = (
    source("x", (INPUTS,))
    >> rnn(
        n_in=INPUTS,
        n=SIZE,
        act=Tanh(),
        w_rec="W",
        w_in="U",
        offset="b",
        normalization=("ln", NoNorm()),
        time_constant=("alpha", Constant(1.0)),
        hidden=("h", Zeros(), Stored()),
    )
    >> drop()
)
read_h = recall(shape=(SIZE,), hidden=("h", Zeros(), Stored()))


def clipped(rule: LearningRule[tuple[()], tuple[()]], limit: float) -> LearningRule[tuple[()], tuple[()]]:
    return lanczos_clipped(
        rule=rule,
        limit=limit,
        vectors=30,
        tolerance=1e-3,
        prng="lanczos",
        logs=LOGS,
    )


def every_column_clipped(rule: LearningRule[tuple[()], tuple[()]]) -> LearningRule[tuple[()], tuple[()]]:
    return column_clipped(rule=rule, limit=0.999, vectors=30)


def symmetric_matrix() -> tuple[jax.Array, jax.Array]:
    inside_key, direction_key = jax.random.split(jax.random.key(1))
    inside = jax.random.uniform(inside_key, (SIZE - len(OUTSIDE),), minval=-0.9, maxval=0.9)
    directions = jax.random.orthogonal(direction_key, SIZE)
    eigenvalues = jnp.concatenate([jnp.array(OUTSIDE), inside])
    clipped_eigenvalues = jnp.clip(eigenvalues, -0.999, 0.999)
    return (directions * eigenvalues) @ directions.T, (directions * clipped_eigenvalues) @ directions.T


# With h, x and b at zero the slope of tanh is one, so the Jacobian of the step is the recurrent matrix itself.
def one_step(rule: LearningRule[tuple[()], tuple[()]], influence: jax.Array) -> tuple[Env, Env, Env]:
    program = cell.gradient(rule) >> read_h >> total()
    parameters, state = started(program)
    J, _ = symmetric_matrix()
    parameters = eqx.tree_at(lambda p: p.linears["W"].weight, parameters, J)
    state = eqx.tree_at(lambda s: s.influences["M"], state, JACOBIAN(influence))
    data = Env(data=pmap({"x": DATA(jnp.zeros(INPUTS))}))
    stepped = build(program).step.arrow.run((recordwise().mappend(parameters, data), (state, ())))
    (after, _), _ = stepped.value
    _, gradient = value_and_gradient(program, parameters, state, data)
    return after, gradient, fold(stepped.log)


biases = rtrl(targets=frozenset({"b"}), states=STATE, influence="M")
RULES = {
    "exact": clipped(biases, 0.999),
    "finite difference": finite_difference(rule=clipped(biases, 0.999), epsilon=1e-5, step=Relative()),
    "clipped after the finite difference": clipped(
        finite_difference(rule=biases, epsilon=1e-5, step=Relative()), 0.999
    ),
    "damped and mixed": changed(rule=clipped(biases, 0.999), changes=(Damped(mu=0.05), Mixed(beta=0.3))),
}
COLUMN_RULES = {
    "exact": every_column_clipped(biases),
    "finite difference": finite_difference(rule=every_column_clipped(biases), epsilon=1e-5, step=Relative()),
    "damped and mixed": changed(rule=every_column_clipped(biases), changes=(Damped(mu=0.05), Mixed(beta=0.3))),
}


def influence_and_gradient(name: str, M: jax.Array) -> tuple[jax.Array, jax.Array]:
    _, clipped_J = symmetric_matrix()

    def moved(times_M: jax.Array) -> jax.Array:
        match name:
            case "damped and mixed":
                return 0.3 * (times_M + jnp.eye(SIZE) - 0.05 * M) + 0.7 * M
            case _:
                return times_M + jnp.eye(SIZE)

    influence = moved(clipped_J @ M)
    return influence, jnp.sum(influence, axis=0)


@pytest.mark.parametrize("name", RULES)
def test_the_clip_equals_clipping_all_eigenvalues(name: str):
    M = jax.random.normal(jax.random.key(2), (SIZE, SIZE))
    J, clipped_J = symmetric_matrix()
    after, gradient, logs = one_step(RULES[name], M)
    influence, true_gradient = influence_and_gradient(name, M)
    assert jnp.allclose(after.influences["M"], influence, rtol=0, atol=1e-7)
    assert jnp.allclose(gradient.biases["b"], true_gradient, rtol=0, atol=1e-6)
    assert not jnp.allclose(J @ M, clipped_J @ M, rtol=0, atol=1e-1)
    assert jnp.allclose(logs.arrays["lowest"], -2.5, atol=1e-7)
    assert jnp.allclose(logs.arrays["highest"], 3.1, atol=1e-7)
    assert logs.arrays["clipped"] == len(OUTSIDE)


@pytest.mark.parametrize("name", COLUMN_RULES)
def test_clipping_every_column_equals_clipping_all_eigenvalues(name: str):
    M = jax.random.normal(jax.random.key(2), (SIZE, SIZE)).at[:, 0].set(0.0)
    after, gradient, _ = one_step(COLUMN_RULES[name], M)
    influence, true_gradient = influence_and_gradient(name, M)
    assert jnp.allclose(after.influences["M"], influence, rtol=0, atol=1e-6)
    assert jnp.allclose(gradient.biases["b"], true_gradient, rtol=0, atol=1e-6)


CLIPS = {
    "lanczos": LanczosClip(limit=0.999, vectors=30, tolerance=1e-3, prng="lanczos", logs=LOGS),
    "every column": ColumnClip(limit=0.999, vectors=30),
}


@pytest.mark.parametrize("clip", CLIPS.values(), ids=CLIPS)
@pytest.mark.parametrize("eigenvalues", [(1.0, 1.0, 1.0), (2.0, -1.5, 0.5)], ids=["lr is zero", "three directions"])
def test_the_clip_stops_when_no_direction_is_left(clip: InfluenceClip, eigenvalues: tuple[float, ...]):
    J = jnp.repeat(jnp.array(eigenvalues, jnp.float32), SIZE // len(eigenvalues))
    weights = jax.random.normal(jax.random.key(3), (100, 3), jnp.float32)

    def excess(weight: jax.Array) -> jax.Array:
        column = jnp.repeat(weight, SIZE // len(eigenvalues))[:, None]
        memory = Env(prngs=pmap({"lanczos": PRNG(jax.random.key(4))}))
        given = ClipInput(times_J=lambda v: J * v, columns=column, memory=memory)
        return influence_clip(clip)(given).value.excess[:, 0]

    columns = jnp.repeat(weights, SIZE // len(eigenvalues), axis=1)
    expected = columns * (J - jnp.clip(J, -0.999, 0.999))
    assert jnp.allclose(jax.vmap(excess)(weights), expected, rtol=0, atol=1e-5)


UORO = uoro(targets=frozenset({"b"}), states=STATE, distribution=rademacher, aux="aux", prng="noise")
CLIPPED_UORO = {"lanczos": clipped(UORO, 0.999), "every column": every_column_clipped(UORO)}


@pytest.mark.parametrize("name", CLIPPED_UORO)
def test_the_clip_reaches_uoro(name: str):
    rule = CLIPPED_UORO[name]
    program = cell.gradient(rule) >> read_h >> total()
    parameters, state = started(program)
    J, clipped_J = symmetric_matrix()
    parameters = eqx.tree_at(lambda p: p.linears["W"].weight, parameters, J)
    data = Env(data=pmap({"x": DATA(jnp.zeros(INPUTS))}))
    A, B = jax.random.normal(jax.random.key(2), (2, SIZE))
    state = Env.uoros["aux"].set(state, (A, B))
    (after, _), _ = build(program).step.arrow.run((recordwise().mappend(parameters, data), (state, ()))).value
    _, gradient = value_and_gradient(program, parameters, state, data)
    moved_A = clipped_J @ A
    next_A, _ = after.uoros["aux"]
    signs = next_A - jnp.sqrt(jnp.linalg.norm(B) / jnp.linalg.norm(moved_A)) * moved_A
    assert jnp.allclose(jnp.abs(signs), 1.0, rtol=0, atol=1e-6)
    assert jnp.allclose(gradient.biases["b"], jnp.sum(moved_A) * B + 1.0, rtol=0, atol=1e-7)


def test_a_clip_without_a_limit_changes_nothing_and_still_logs():
    learner = sgd(
        trained=(WEIGHTS, Fresh()),
        learning_rate=("lr", Constant(0.3)),
        weight_decay=("wd", Constant(0.01)),
        momentum=("mom", Constant(0.0)),
        optstate="opt",
    )
    plain = rtrl(targets=frozenset({"lr", "wd"}), states=WEIGHTS, influence="M")
    loss = batched_rnn_loss(rnn_cell, SummedInside())
    data = recordwise().mappend(
        random_batches(name="train_", leading=(4,), number=1),
        random_batches(name="val_", leading=(), number=2),
    )

    def hypergradient(rule: LearningRule[tuple[()], tuple[()]]) -> tuple[jax.Array, Env]:
        program = train_then_validate(one_training_step(loss, learner).gradient(rule), 4, loss)
        parameters, state = started(program)
        _, gradient = value_and_gradient(program, parameters, state, data)
        logs = fold(build(program).step.arrow.run((recordwise().mappend(parameters, data), (state, ()))).log)
        return jnp.array([gradient.scalars["lr"], gradient.scalars["wd"]]), logs

    without, _ = hypergradient(plain)
    unlimited, logs = hypergradient(clipped(plain, math.inf))
    limited, _ = hypergradient(clipped(plain, 0.9))
    assert jnp.allclose(unlimited, without, rtol=1e-12)
    assert not jnp.allclose(limited, without, rtol=1e-3)
    assert logs.arrays["lowest"].shape == (4,)
    assert jnp.all(logs.arrays["clipped"] == 0)
    assert jnp.all(logs.arrays["highest"] >= logs.arrays["lowest"])
