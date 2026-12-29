from collections.abc import Callable
from functools import partial
import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from pyrsistent import pmap

from meta_learn_lib.blocks.rnn import gru_layer, lstm_layer
from meta_learn_lib.choices.activations import Tanh
from meta_learn_lib.choices.initializers import Constant, Zeros
from meta_learn_lib.choices.norms import NoNorm
from meta_learn_lib.choices.products import Relative
from meta_learn_lib.choices.starters import Fresh, Stored
from meta_learn_lib.choices.step_changes import Damped, HeldUntil, Mixed
from meta_learn_lib.environment.env import Env
from meta_learn_lib.environment.learning_rule import LearningRule
from meta_learn_lib.environment.record import recordwise, restrict_keys
from meta_learn_lib.environment.shared_gradient import SharedGradient, SummedAfter, SummedInside
from meta_learn_lib.language.build import build
from meta_learn_lib.language.term import Term
from meta_learn_lib.lib_types import DATA, PRNG
from meta_learn_lib.library.layers import recall, rnn, source, tick
from meta_learn_lib.library.learning_rules import (
    changed,
    finite_difference,
    rflo,
    rtrl,
    smoothed,
    truncated,
    uoro,
)
from meta_learn_lib.library.optimizers import sgd
from meta_learn_lib.library.wiring import drop, seed, total
from meta_learn_lib.utility.distributions import SAMPLER, rademacher, uniform_unit
from meta_learn_lib.utility.util import Vector, to_vector

from .small_programs import (
    BATCH,
    CELL_WEIGHTS,
    HIDDEN,
    INPUTS,
    WEIGHTS,
    batched_rnn_loss,
    one_training_step,
    random_batches,
    rnn_cell,
    started,
    train_then_validate,
    value_and_gradient,
)

LEAK = 0.6
ALPHA = 0.4
STEPS = 6
DRAWS = 20_000
STATE = frozenset({"h"})
INPUT = jax.random.normal(jax.random.key(1), (BATCH, STEPS, INPUTS))

leaky_cell = source("x", (INPUTS,)) >> rnn(
    n_in=INPUTS,
    n=HIDDEN,
    act=Tanh(),
    w_rec="W",
    w_in="U",
    offset="b",
    normalization=("ln", NoNorm()),
    time_constant=("alpha", Constant(LEAK)),
    hidden=("h", Zeros(), Stored()),
)

read_h = recall(shape=(HIDDEN,), hidden=("h", Zeros(), Stored()))


def scanned(cell: Term[tuple[()], jax.Array], length: int) -> Term[tuple[()], jax.Array]:
    return cell.scan(to_scan=frozenset({"x"}), length=length)


def summed_over_batch(
    example: Term[tuple[()], jax.Array],
    shared_gradient: SharedGradient,
) -> Term[tuple[()], jax.Array]:
    mapped = frozenset({"x", "h", "influence", "aux", "noise", "tick", "memory"})
    return example.batch(to_map=mapped, size=BATCH, shared_gradient=shared_gradient) >> total()


def vector(record: Env) -> jax.Array:
    return to_vector(restrict_keys(CELL_WEIGHTS)(record)).vector


def kept(h: jax.Array) -> jax.Array:
    return h


def gradient_by_hand(
    parameters: Env,
    chunks: int,
    between_chunks: Callable[[jax.Array], jax.Array],
    into_tanh: Callable[[jax.Array], jax.Array],
) -> jax.Array:
    def one_example(weights: Env, xs: jax.Array) -> jax.Array:
        W, U, b = weights.linears["W"].weight, weights.linears["U"].weight, weights.biases["b"]
        h, summed = jnp.zeros(HIDDEN), jnp.zeros(())
        for chunk in jnp.split(xs, chunks):
            h = between_chunks(h)
            for x in chunk:
                h = (1 - LEAK) * h + LEAK * jnp.tanh(W @ into_tanh(h) + U @ x + b)
                summed += jnp.sum(h)
        return summed

    def whole_batch(weights: Env) -> jax.Array:
        return jnp.sum(jnp.stack([one_example(weights, xs) for xs in INPUT]))

    return vector(eqx.filter_grad(whole_batch)(parameters))


@pytest.mark.parametrize("shared_gradient", [SummedAfter(), SummedInside()], ids=["summed after", "summed inside"])
@pytest.mark.parametrize(("chunks", "length"), [(1, 6), (2, 3), (3, 2), (6, 1)])
def test_truncated_cuts_the_gradient_between_chunks_and_nowhere_else(
    chunks: int,
    length: int,
    shared_gradient: SharedGradient,
):
    chunk = scanned(leaky_cell, length).gradient(truncated(states=STATE))
    program = summed_over_batch(scanned(chunk, chunks), shared_gradient)
    parameters, state = started(program)
    data = Env(data=pmap({"x": DATA(INPUT.reshape(BATCH, chunks, length, INPUTS))}))
    _, gradient = value_and_gradient(program, parameters, state, data)
    cut = gradient_by_hand(parameters, chunks, jax.lax.stop_gradient, kept)
    uncut = gradient_by_hand(parameters, chunks, kept, kept)
    assert jnp.allclose(vector(gradient), cut, rtol=0, atol=1e-12)
    assert jnp.allclose(cut, uncut) == (chunks == 1)


@pytest.mark.parametrize("shared_gradient", [SummedAfter(), SummedInside()], ids=["summed after", "summed inside"])
def test_rflo_keeps_the_leak_and_drops_the_recurrent_weights_from_the_gradient(shared_gradient: SharedGradient):
    rule = rflo(targets=CELL_WEIGHTS, states=STATE, influence="influence", decay=("rflo_alpha", Constant(LEAK)))
    cell = (leaky_cell >> drop()).gradient(rule) >> read_h
    program = summed_over_batch(scanned(cell, STEPS), shared_gradient)
    parameters, state = started(program)
    _, gradient = value_and_gradient(program, parameters, state, Env(data=pmap({"x": DATA(INPUT)})))
    without_recurrence = gradient_by_hand(parameters, 1, kept, jax.lax.stop_gradient)
    assert jnp.allclose(vector(gradient), without_recurrence, rtol=0, atol=1e-12)
    assert not jnp.allclose(without_recurrence, gradient_by_hand(parameters, 1, kept, kept), rtol=1e-2)


@pytest.mark.parametrize("shared_gradient", [SummedAfter(), SummedInside()], ids=["summed after", "summed inside"])
def test_one_influence_per_example_equals_one_over_the_whole_batch(shared_gradient: SharedGradient):
    rule = rtrl(targets=CELL_WEIGHTS, states=STATE, influence="influence")
    per_example = summed_over_batch(scanned(leaky_cell.gradient(rule), STEPS), shared_gradient)
    batched_cell = leaky_cell.batch(to_map=frozenset({"x", "h"}), size=BATCH, shared_gradient=shared_gradient)
    whole_batch = scanned(batched_cell.gradient(rule), STEPS) >> total()
    for program, inputs, rows in (
        (per_example, INPUT, (BATCH, HIDDEN)),
        (whole_batch, INPUT.swapaxes(0, 1), (BATCH * HIDDEN,)),
    ):
        parameters, state = started(program)
        _, gradient = value_and_gradient(program, parameters, state, Env(data=pmap({"x": DATA(inputs)})))
        assert state.influences["influence"].shape == (*rows, vector(parameters).size)
        assert jnp.allclose(vector(gradient), gradient_by_hand(parameters, 1, kept, kept), rtol=0, atol=1e-12)


GATED = {
    "gru": (
        gru_layer(n_in=INPUTS, hidden=HIDDEN),
        frozenset({"h"}),
        eqx.nn.GRUCell(INPUTS, HIDDEN, use_bias=True, key=jax.random.key(3)),
    ),
    "lstm": (
        lstm_layer(n_in=INPUTS, hidden=HIDDEN),
        frozenset({"h", "cell"}),
        eqx.nn.LSTMCell(INPUTS, HIDDEN, use_bias=True, key=jax.random.key(3)),
    ),
}


def gated_gradient_by_hand(gates: eqx.nn.GRUCell | eqx.nn.LSTMCell) -> jax.Array:
    def summed_states(given: eqx.nn.GRUCell | eqx.nn.LSTMCell) -> jax.Array:
        summed = jnp.zeros(())
        for xs in INPUT:
            h, memory = jnp.zeros(HIDDEN), jnp.zeros(HIDDEN)
            for x in xs:
                match given:
                    case eqx.nn.GRUCell():
                        h = given(x, h)
                    case eqx.nn.LSTMCell():
                        h, memory = given(x, (h, memory))
                summed += jnp.sum(h)
        return summed

    return to_vector(eqx.filter_grad(summed_states)(gates)).vector


def gated_gradient(name: str, states: frozenset[str], shared_gradient: SharedGradient) -> jax.Array:
    layer, _, gates = GATED[name]
    rule = rtrl(targets=frozenset({name}), states=states, influence="influence")
    cell = source("x", (INPUTS,)) >> layer
    example = scanned(cell.gradient(rule) if states else cell, STEPS)
    program = example.batch(
        to_map=frozenset({"x", "h", "cell", "influence"}),
        size=BATCH,
        shared_gradient=shared_gradient,
    )
    parameters, state = started(program >> total())
    match gates:
        case eqx.nn.GRUCell():
            parameters = Env.grus[name].set(parameters, gates)
        case eqx.nn.LSTMCell():
            parameters = Env.lstms[name].set(parameters, gates)
    data = Env(data=pmap({"x": DATA(INPUT)}))
    _, gradient = value_and_gradient(program >> total(), parameters, state, data)
    return to_vector(restrict_keys(frozenset({name}))(gradient)).vector


@pytest.mark.parametrize("shared_gradient", [SummedAfter(), SummedInside()], ids=["summed after", "summed inside"])
@pytest.mark.parametrize("name", GATED)
def test_gru_and_lstm_gradients_equal_the_ones_through_a_plain_loop(name: str, shared_gradient: SharedGradient):
    _, states, gates = GATED[name]
    true = gated_gradient_by_hand(gates)
    assert jnp.max(jnp.abs(true)) > 1e-2
    assert jnp.allclose(gated_gradient(name, frozenset(), shared_gradient), true, rtol=0, atol=1e-12)
    assert jnp.allclose(gated_gradient(name, states, shared_gradient), true, rtol=0, atol=1e-12)


def test_rtrl_that_tracks_only_h_of_an_lstm_is_wrong_without_an_error():
    _, _, gates = GATED["lstm"]
    found = gated_gradient("lstm", frozenset({"h"}), SummedInside())
    assert not jnp.allclose(found, gated_gradient_by_hand(gates), rtol=1e-3)


def leaky_step(weights: Vector[Env], h: jax.Array, theta: jax.Array, x: jax.Array) -> jax.Array:
    record = weights.to_param(theta)
    W, U, b = record.linears["W"].weight, record.linears["U"].weight, record.biases["b"]
    return (1 - LEAK) * h + LEAK * jnp.tanh(W @ h + U @ x + b)


def gradient_through_changed_influence(
    parameters: Env,
    next_influence: Callable[[jax.Array, jax.Array, list[jax.Array]], jax.Array],
) -> jax.Array:
    weights = to_vector(restrict_keys(CELL_WEIGHTS)(parameters))
    step = partial(leaky_step, weights)

    def one_example(xs: jax.Array) -> jax.Array:
        h, gradient = jnp.zeros(HIDDEN), jnp.zeros(weights.vector.size)
        influence = jnp.zeros((HIDDEN, weights.vector.size))
        directs: list[jax.Array] = []
        for x in xs:
            from_state, direct = jax.jacfwd(step, argnums=(0, 1))(h, weights.vector, x)
            directs.append(direct)
            gradient += jnp.sum(from_state @ influence + direct, axis=0)
            influence = next_influence(influence, from_state, directs)
            h = step(h, weights.vector, x)
        return gradient

    return jnp.sum(jnp.stack([one_example(xs) for xs in INPUT]), axis=0)


plain_rtrl = rtrl(targets=CELL_WEIGHTS, states=STATE, influence="influence")
CHANGED_RULES = {
    "damped": changed(rule=plain_rtrl, changes=(Damped(mu=0.05),)),
    "mixed": changed(rule=plain_rtrl, changes=(Mixed(beta=0.3),)),
    "damped, then mixed": changed(rule=plain_rtrl, changes=(Damped(mu=0.05), Mixed(beta=0.3))),
    "held until step 3": changed(rule=plain_rtrl, changes=(HeldUntil(step=3, tick="tick"),)),
    "smoothed": smoothed(rule=plain_rtrl, decay=0.7, memory="memory"),
}


def influence_by_hand(name: str, M: jax.Array, J: jax.Array, directs: list[jax.Array]) -> jax.Array:
    exact = J @ M + directs[-1]
    match name:
        case "damped":
            return exact - 0.05 * M
        case "mixed":
            return 0.3 * exact + 0.7 * M
        case "damped, then mixed":
            return 0.3 * (exact - 0.05 * M) + 0.7 * M
        case "held until step 3":
            return exact if len(directs) > 3 else M
        case "smoothed":
            return J @ M + sum(0.3 * 0.7**age * direct for age, direct in enumerate(reversed(directs)))
        case _:
            return exact


@pytest.mark.parametrize("name", CHANGED_RULES)
def test_a_changed_rule_carries_the_influence_its_formula_says(name: str):
    def found(rule: LearningRule[tuple[()], jax.Array]) -> tuple[Env, jax.Array]:
        cell = (leaky_cell >> tick(name="tick")).gradient(rule)
        program = summed_over_batch(scanned(cell, STEPS), SummedInside())
        parameters, state = started(program)
        _, gradient = value_and_gradient(program, parameters, state, Env(data=pmap({"x": DATA(INPUT)})))
        return parameters, vector(gradient)

    parameters, exact_product = found(CHANGED_RULES[name])
    _, measured_product = found(finite_difference(rule=CHANGED_RULES[name], epsilon=1e-4, step=Relative()))
    true = gradient_through_changed_influence(parameters, partial(influence_by_hand, name))
    unchanged = gradient_through_changed_influence(parameters, partial(influence_by_hand, "unchanged"))
    assert jnp.allclose(exact_product, true, rtol=0, atol=1e-12)
    assert jnp.allclose(measured_product, true, rtol=0, atol=1e-6)
    assert jnp.allclose(unchanged, gradient_by_hand(parameters, 1, kept, kept), rtol=0, atol=1e-12)
    assert jnp.max(jnp.abs(true - unchanged)) > 1e-2


@pytest.mark.parametrize(("mu", "beta"), [(0.0, 1.0), (0.05, 1.0), (0.0, 0.3), (0.05, 0.3)])
def test_damping_and_mixing_reach_the_influence_that_rflo_keeps(mu: float, beta: float):
    plain_rflo = rflo(targets=CELL_WEIGHTS, states=STATE, influence="influence", decay=("rflo_alpha", Constant(ALPHA)))
    rule = changed(rule=plain_rflo, changes=(Damped(mu=mu), Mixed(beta=beta)))
    program = summed_over_batch(scanned((leaky_cell >> drop()).gradient(rule) >> read_h, STEPS), SummedInside())
    parameters, state = started(program)
    _, gradient = value_and_gradient(program, parameters, state, Env(data=pmap({"x": DATA(INPUT)})))
    weights = to_vector(restrict_keys(CELL_WEIGHTS)(parameters))

    def one_example(xs: jax.Array) -> jax.Array:
        h, summed = jnp.zeros(HIDDEN), jnp.zeros(weights.vector.size)
        influence = jnp.zeros((HIDDEN, weights.vector.size))
        for x in xs:
            direct = jax.jacfwd(leaky_step, argnums=2)(weights, h, weights.vector, x)
            decayed = (1 - ALPHA) * influence + direct - mu * influence
            influence = beta * decayed + (1 - beta) * influence
            summed += jnp.sum(influence, axis=0)
            h = leaky_step(weights, h, weights.vector, x)
        return summed

    true = jnp.sum(jnp.stack([one_example(xs) for xs in INPUT]), axis=0)
    assert jnp.allclose(vector(gradient), true, rtol=0, atol=1e-12)


def test_training_at_every_time_step_with_a_tiny_learning_rate_sums_to_the_whole_gradient():
    def moved_per_learning_rate(rule: LearningRule[tuple[()], jax.Array]) -> tuple[Env, jax.Array]:
        learner = sgd(
            trained=(CELL_WEIGHTS, Fresh()),
            learning_rate=("lr", Constant(1e-7)),
            weight_decay=("wd", Constant(0.0)),
            momentum=("mom", Constant(0.0)),
            optstate="opt",
        )
        one_time_step = summed_over_batch(leaky_cell.gradient(rule), SummedInside()) >> seed()
        program = one_time_step.learn(learner).scan(to_scan=frozenset({"x"}), length=STEPS)
        parameters, state = started(program)
        everything = recordwise().mappend(parameters, Env(data=pmap({"x": DATA(INPUT.swapaxes(0, 1))})))
        (after, _), _ = eqx.filter_jit(build(program).step.arrow.run)((everything, (state, ()))).value
        return state, (vector(state) - vector(after)) / 1e-7

    start, moved = moved_per_learning_rate(plain_rtrl)
    _, moved_without_influence = moved_per_learning_rate(truncated(states=STATE))
    whole = gradient_by_hand(start, 1, kept, kept)
    assert jnp.allclose(moved, whole, rtol=1e-4, atol=1e-6)
    assert not jnp.allclose(moved_without_influence, whole, rtol=1e-2)


def average_and_error(draws: jax.Array) -> tuple[jax.Array, jax.Array]:
    return jnp.mean(draws, axis=0), jnp.std(draws, axis=0) / jnp.sqrt(len(draws))


@pytest.mark.parametrize("distribution", [rademacher, uniform_unit])
def test_uoro_over_an_rnn_is_right_on_average(distribution: SAMPLER):
    rule = uoro(targets=CELL_WEIGHTS, states=STATE, distribution=distribution, aux="aux", prng="noise")
    program = summed_over_batch(scanned(leaky_cell.gradient(rule), STEPS), SummedInside())
    parameters, state = started(program)
    data = Env(data=pmap({"x": DATA(INPUT)}))

    def gradient_of_draw(noise: jax.Array) -> jax.Array:
        _, gradient = value_and_gradient(program, parameters, Env.prngs["noise"].set(state, PRNG(noise)), data)
        return vector(gradient)

    draws = jax.vmap(gradient_of_draw)(jax.random.split(jax.random.key(2), (DRAWS, BATCH)))
    average, error = average_and_error(draws)
    true = gradient_by_hand(parameters, 1, kept, kept)
    without_influence = gradient_by_hand(parameters, STEPS, jax.lax.stop_gradient, kept)
    assert jnp.all(jnp.abs(average - true) < 5 * error)
    assert jnp.any(jnp.abs(average - without_influence) > 50 * error)


def test_uoro_over_training_is_right_on_average():
    hyperparameters = frozenset({"lr", "wd"})
    learner = sgd(
        trained=(WEIGHTS, Fresh()),
        learning_rate=("lr", Constant(0.3)),
        weight_decay=("wd", Constant(0.01)),
        momentum=("mom", Constant(0.0)),
        optstate="opt",
    )
    loss = batched_rnn_loss(rnn_cell, SummedInside())
    step = one_training_step(loss, learner)
    rule = uoro(targets=hyperparameters, states=WEIGHTS, distribution=rademacher, aux="aux", prng="noise")
    data = recordwise().mappend(
        random_batches(name="train_", leading=(4,), number=1),
        random_batches(name="val_", leading=(), number=2),
    )

    def over_training(one_step: Term[tuple[()], tuple[()]]) -> tuple[Term[tuple[()], jax.Array], Env, Env]:
        program = train_then_validate(step=one_step, steps=4, validation=loss)
        parameters, state = started(program)
        return program, parameters, state

    def hypergradient(program: Term[tuple[()], jax.Array], parameters: Env, state: Env) -> jax.Array:
        _, gradient = value_and_gradient(program, parameters, state, data)
        return jnp.array([gradient.scalars["lr"], gradient.scalars["wd"]])

    noisy, parameters, state = over_training(step.gradient(rule))

    def hypergradient_of_draw(noise: jax.Array) -> jax.Array:
        return hypergradient(noisy, parameters, Env.prngs["noise"].set(state, PRNG(noise)))

    draws = jax.vmap(hypergradient_of_draw)(jax.random.split(jax.random.key(2), DRAWS))
    average, error = average_and_error(draws)
    exact, exact_parameters, exact_state = over_training(step)
    last_step, last_parameters, last_state = over_training(step.gradient(truncated(states=WEIGHTS)))
    true = hypergradient(exact, exact_parameters, exact_state)
    without_influence = hypergradient(last_step, last_parameters, last_state)
    assert jnp.all(jnp.abs(average - true) < 5 * error)
    assert jnp.any(jnp.abs(average - without_influence) > 10 * error)
