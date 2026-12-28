import jax
import jax.numpy as jnp
import pytest
from pyrsistent import pmap

from meta_learn_lib.blocks.classifiers import classifier
from meta_learn_lib.blocks.labels import Integers
from meta_learn_lib.blocks.readouts import linear_readout
from meta_learn_lib.blocks.setups import pooled_pass
from meta_learn_lib.environment.env import Env
from meta_learn_lib.environment.record import names
from meta_learn_lib.environment.reset_schedule import Always, Flagged, ResetSchedule
from meta_learn_lib.language.term import Term
from meta_learn_lib.lib_types import DATA
from meta_learn_lib.library.learning_rules import rtrl
from meta_learn_lib.library.losses import masked_mean
from meta_learn_lib.library.wiring import fst, last, total

from .by_hand import Weights, rnn_loss, weights_of
from .small_programs import (
    BATCH,
    CARRIED,
    CELL_WEIGHTS,
    CLASSES,
    HIDDEN,
    INPUTS,
    PER_EXAMPLE,
    TIME,
    WEIGHTS,
    random_batches,
    rnn_cell,
    started,
    value_and_gradient,
)

INPUT = jax.random.normal(jax.random.key(1), (7, INPUTS))
STARTS = jnp.array([1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0])
CELLS = {
    "backpropagation": rnn_cell,
    "rtrl": rnn_cell.gradient(rtrl(targets=CELL_WEIGHTS, states=frozenset({"h"}), influence="influence")),
}


def sum_of_states(cell: Term[tuple[()], jax.Array], schedule: ResetSchedule) -> Term[tuple[()], jax.Array]:
    restarted = cell.reset(to_reset=CARRIED, prng="resets", schedule=schedule)
    return restarted.scan(to_scan=frozenset({"x", "starts"}), length=len(INPUT)) >> total()


def cell_weights(record: Env) -> Weights:
    return {"W": record.linears["W"].weight, "U": record.linears["U"].weight, "b": record.biases["b"]}


def sum_of_states_by_hand(weights: Weights, starts: jax.Array) -> jax.Array:
    h, summed = jnp.zeros(weights["b"].shape), jnp.zeros(())
    for x, start in zip(INPUT, starts):
        h = jnp.where(start > 0.5, 0.0, h)
        h = jnp.tanh(weights["W"] @ h + weights["U"] @ x + weights["b"])
        summed += jnp.sum(h)
    return summed


@pytest.mark.parametrize("cell", CELLS)
@pytest.mark.parametrize(
    ("schedule", "starts"),
    [(Flagged(name="starts"), STARTS), (Always(), jnp.ones(len(INPUT)))],
    ids=["flagged", "always"],
)
def test_state_and_gradient_start_again_at_every_reset_and_nowhere_else(
    cell: str,
    schedule: ResetSchedule,
    starts: jax.Array,
):
    program = sum_of_states(CELLS[cell], schedule)
    parameters, state = started(program)
    data = Env(data=pmap({"x": DATA(INPUT), "starts": DATA(STARTS)}))
    value, gradient = value_and_gradient(program, parameters, state, data)
    true_value, true_gradient = jax.value_and_grad(sum_of_states_by_hand)(cell_weights(parameters), starts)
    assert jnp.allclose(value, true_value, rtol=1e-12)
    assert jnp.max(jnp.abs(true_gradient["U"])) > 1e-3
    for weight, found in cell_weights(gradient).items():
        assert jnp.allclose(found, true_gradient[weight], rtol=0, atol=1e-12)


def test_leaving_the_influence_out_of_the_reset_gives_a_wrong_gradient_without_an_error():
    restarted = CELLS["rtrl"].reset(to_reset=frozenset({"h"}), prng="resets", schedule=Flagged(name="starts"))
    program = restarted.scan(to_scan=frozenset({"x", "starts"}), length=len(INPUT)) >> total()
    parameters, state = started(program)
    data = Env(data=pmap({"x": DATA(INPUT), "starts": DATA(STARTS)}))
    value, gradient = value_and_gradient(program, parameters, state, data)
    true_value, true_gradient = jax.value_and_grad(sum_of_states_by_hand)(cell_weights(parameters), STARTS)
    assert jnp.allclose(value, true_value, rtol=1e-12)
    assert not jnp.allclose(cell_weights(gradient)["U"], true_gradient["U"], rtol=1e-2)


def test_a_test_pass_over_many_batches_starts_every_batch_fresh_and_equals_one_big_batch():
    batches = 4
    example = classifier(
        features=rnn_cell.scan(to_scan=frozenset({"x"}), length=TIME) >> last(),
        readout=linear_readout(n_in=HIDDEN, classes=CLASSES),
        target="y",
        label_mask=-1.0,
        labels=Integers(),
    )
    one_batch = pooled_pass(
        example=example,
        mapped=PER_EXAMPLE,
        batch=BATCH,
        reduce=fst() >> masked_mean(),
        weights=WEIGHTS,
        to_reset=CARRIED,
        own=PER_EXAMPLE | {"resets", "loss"},
        prefix="test_",
    )
    program = one_batch.scan(to_scan=frozenset({"test_x", "test_y"}), length=batches) >> last()
    parameters, state = started(program)
    data = random_batches(name="test_", leading=(batches,), number=1)
    value, _ = value_and_gradient(program, parameters, state, data)
    x = data.data["test_x"].reshape(batches * BATCH, TIME, INPUTS)
    y = data.data["test_y"].reshape(batches * BATCH)
    assert jnp.allclose(value, rnn_loss(weights_of(state), x, y), rtol=1e-12)


def test_a_state_that_is_always_reset_is_not_kept_and_the_rest_is():
    kept = rnn_cell.reset(to_reset=frozenset(), prng="resets", schedule=Always())
    _, state_when_kept = started(kept)
    _, state_when_reset = started(sum_of_states(rnn_cell, Always()))
    assert names(state_when_kept) == {"h", "resets"}
    assert names(state_when_reset) == {"resets"}
