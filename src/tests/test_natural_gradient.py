import jax
import jax.flatten_util
import jax.numpy as jnp
import pytest

from meta_learn_lib.blocks.classifiers import classifier_outputs, classifier_scores
from meta_learn_lib.blocks.labels import Integers
from meta_learn_lib.blocks.readouts import linear_readout
from meta_learn_lib.blocks.setups import held_out_pass
from meta_learn_lib.choices.clips import Clip, HardClip, SoftClip
from meta_learn_lib.choices.initializers import Constant
from meta_learn_lib.choices.parametrizations import Softplus
from meta_learn_lib.choices.starters import Fresh
from meta_learn_lib.environment.env import Env
from meta_learn_lib.environment.record import recordwise, restrict_keys, without_keys
from meta_learn_lib.environment.shared_gradient import SummedAfter, SummedInside
from meta_learn_lib.language.build import build
from meta_learn_lib.language.term import Term
from meta_learn_lib.library.learning_rules import natural_gradient, rtrl
from meta_learn_lib.library.losses import masked_mean
from meta_learn_lib.library.optimizers import sgd
from meta_learn_lib.library.reparametrizations import elementwise, gradient_clip
from meta_learn_lib.library.wiring import fst, last

from .small_programs import (
    BATCH,
    CARRIED,
    CLASSES,
    HIDDEN,
    PER_EXAMPLE,
    TIME,
    WEIGHTS,
    batched_rnn_loss,
    one_training_step,
    random_batches,
    rnn_cell,
    started,
    train_then_validate,
    value_and_gradient,
)

DAMPING = 1e-3
STEPS = 3
HYPERPARAMETERS = frozenset({"lr", "wd"})
CLIPS = {
    "no clip": None,
    "hard clip": HardClip(0.01),
    "soft clip": SoftClip(threshold=0.01, sharpness=5.0),
}

outputs = classifier_outputs(
    features=rnn_cell.scan(to_scan=frozenset({"x"}), length=TIME) >> last(),
    readout=linear_readout(n_in=HIDDEN, classes=CLASSES),
    target="y",
    labels=Integers(),
).batch(to_map=PER_EXAMPLE, size=BATCH, shared_gradient=SummedInside())
loss = (
    classifier_scores(label_mask=-1.0, labels=Integers()).batch(
        to_map=frozenset(), size=BATCH, shared_gradient=SummedAfter()
    )
    >> fst()
    >> masked_mean()
)
learner = sgd(
    trained=(WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(0.3)),
    weight_decay=("wd", Constant(0.05)),
    momentum=("mom", Constant(0.0)),
    optstate="opt",
)
training_step = (
    one_training_step(batched_rnn_loss(rnn_cell, SummedInside()), learner)
    .reparam(elementwise(names=HYPERPARAMETERS, kind=Softplus()))
    .gradient(rtrl(targets=HYPERPARAMETERS, states=WEIGHTS, influence="influence_of_hyperparameters"))
)


def clipped[X, Y](term: Term[X, Y], clip: Clip | None) -> Term[X, Y]:
    match clip:
        case None:
            return term
        case _:
            return term.reparam(gradient_clip(names=WEIGHTS, kind=clip, memory="clip"))


def after_training[Y](validation: Term[tuple[()], Y]) -> Term[tuple[()], Y]:
    return train_then_validate(training_step, STEPS, validation)


def held_out[Y](body: Term[tuple[()], Y]) -> Term[tuple[()], Y]:
    return held_out_pass(
        body=body,
        trained=(WEIGHTS, Fresh()),
        to_reset=CARRIED,
        prng="resets",
        own=PER_EXAMPLE | {"resets"},
        prefix="val_",
    )


def by_hand(
    program: Term[tuple[()], tuple[jax.Array, jax.Array]],
    targets: frozenset[str],
    parameters: Env,
    state: Env,
    data: Env,
    gradient: jax.Array,
) -> jax.Array:
    values, to_targets = jax.flatten_util.ravel_pytree(restrict_keys(targets)(parameters))
    everything_else = recordwise().mappend(without_keys(targets)(parameters), data)

    def logits_and_labels(moved: jax.Array) -> tuple[jax.Array, jax.Array]:
        everything = recordwise().mappend(everything_else, to_targets(moved))
        (_, found), _ = build(program).step.arrow.run((everything, (state, ()))).value
        return found

    def cross_entropy_of(logits: jax.Array) -> jax.Array:
        right = jnp.take_along_axis(jax.nn.log_softmax(logits), labels.astype(int)[:, None], axis=1)
        return -jnp.mean(right)

    logits, labels = logits_and_labels(values)
    K = jax.jit(jax.jacfwd(lambda moved: logits_and_labels(moved)[0]))(values)
    H = jax.hessian(cross_entropy_of)(logits)
    F = jnp.einsum("bci,bcde,dej->ij", K, H, K)
    return jnp.linalg.solve(F + DAMPING * jnp.eye(values.size), gradient)


def flat_gradient(program: Term[tuple[()], jax.Array], targets: frozenset[str], data: Env) -> jax.Array:
    parameters, state = started(program)
    _, gradient = value_and_gradient(program, parameters, state, data)
    return jax.flatten_util.ravel_pytree(restrict_keys(targets)(gradient))[0]


@pytest.mark.parametrize("name", CLIPS)
def test_natural_gradient_of_the_weights(name: str):
    usual = clipped(outputs, CLIPS[name]) >> loss
    natural = usual.gradient(
        natural_gradient(
            targets=WEIGHTS,
            states=frozenset(),
            damping=DAMPING,
            outputs=outputs,
            loss=loss,
        )
    )
    data = random_batches("", (), 1)
    parameters, state = started(outputs)
    expected = by_hand(outputs, WEIGHTS, parameters, state, data, flat_gradient(usual, WEIGHTS, data))
    assert jnp.allclose(flat_gradient(natural, WEIGHTS, data), expected, rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("name", CLIPS)
def test_natural_gradient_of_the_hyperparameters(name: str):
    usual = after_training(clipped(outputs, CLIPS[name]) >> loss)
    natural = usual.gradient(
        natural_gradient(
            targets=HYPERPARAMETERS,
            states=WEIGHTS,
            damping=DAMPING,
            outputs=held_out(outputs),
            loss=loss,
        )
    )
    data = recordwise().mappend(random_batches("train_", (STEPS,), 1), random_batches("val_", (), 2))
    program = after_training(outputs)
    parameters, state = started(program)
    expected = by_hand(program, HYPERPARAMETERS, parameters, state, data, flat_gradient(usual, HYPERPARAMETERS, data))
    assert jnp.allclose(flat_gradient(natural, HYPERPARAMETERS, data), expected, rtol=1e-6, atol=1e-10)
