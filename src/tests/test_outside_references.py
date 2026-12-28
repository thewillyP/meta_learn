import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import entr

from meta_learn_lib.blocks.classifiers import classifier
from meta_learn_lib.blocks.labels import Integers, Probabilities
from meta_learn_lib.blocks.readouts import linear_readout
from meta_learn_lib.blocks.rnn import lstm_layer, rnn_layer
from meta_learn_lib.choices.clips import HardClipElementwise
from meta_learn_lib.choices.initializers import Constant
from meta_learn_lib.choices.starters import Fresh
from meta_learn_lib.data.datasets import DelayAdd, load
from meta_learn_lib.environment.reset_schedule import Always
from meta_learn_lib.environment.shared_gradient import SummedInside
from meta_learn_lib.language.init import init_and_start
from meta_learn_lib.language.run import run_once
from meta_learn_lib.language.term import Term
from meta_learn_lib.lib_types import PRNG
from meta_learn_lib.library.layers import source
from meta_learn_lib.library.learning_rules import rtrl
from meta_learn_lib.library.losses import masked_mean
from meta_learn_lib.library.optimizers import adam, sgd
from meta_learn_lib.library.reparametrizations import gradient_clip
from meta_learn_lib.library.wiring import fst, log, total

from .by_hand import weights_of
from .small_programs import CELL_WEIGHTS, PER_EXAMPLE, WEIGHTS, one_training_step, started

EVERY_STEP = frozenset({"x", "y"})
RTRL = rtrl(targets=CELL_WEIGHTS, states=frozenset({"h"}), influence="influence")

TEXT = "hello world, this is a small text for a small network to learn. "
LETTERS, NUMBERS = np.unique(list(TEXT), return_inverse=True)
LETTER_UNITS, LETTER_WINDOW, LETTER_WINDOWS = 10, 25, 100
LETTER_RATE, LETTER_CLIP = 0.01, 5.0

BIT_UNITS, BITS, STREAMS, STARTS = 12, 4000, 8, 8

letter_cell = source("x", (len(LETTERS),)) >> rnn_layer(n_in=len(LETTERS), hidden=LETTER_UNITS)
bit_cell = source("x", (2,)) >> rnn_layer(n_in=2, hidden=BIT_UNITS)


# Written by Andrej Karpathy (@karpathy), BSD License: the loss function of min-char-rnn.py,
# https://gist.github.com/karpathy/d4dee566867f8291f086, with its global variables turned into arguments.
def karpathys_loss(Wxh, Whh, Why, bh, by, inputs, targets, hprev):
    xs, hs, ys, ps = {}, {}, {}, {}
    hs[-1] = np.copy(hprev)
    loss = 0
    for t in range(len(inputs)):
        xs[t] = np.zeros((len(by), 1))
        xs[t][inputs[t]] = 1
        hs[t] = np.tanh(np.dot(Wxh, xs[t]) + np.dot(Whh, hs[t - 1]) + bh)
        ys[t] = np.dot(Why, hs[t]) + by
        ps[t] = np.exp(ys[t]) / np.sum(np.exp(ys[t]))
        loss += -np.log(ps[t][targets[t], 0])
    dWxh, dWhh, dWhy = np.zeros_like(Wxh), np.zeros_like(Whh), np.zeros_like(Why)
    dbh, dby = np.zeros_like(bh), np.zeros_like(by)
    dhnext = np.zeros_like(hs[0])
    for t in reversed(range(len(inputs))):
        dy = np.copy(ps[t])
        dy[targets[t]] -= 1
        dWhy += np.dot(dy, hs[t].T)
        dby += dy
        dh = np.dot(Why.T, dy) + dhnext
        dhraw = (1 - hs[t] * hs[t]) * dh
        dbh += dhraw
        dWxh += np.dot(dhraw, xs[t].T)
        dWhh += np.dot(dhraw, hs[t - 1].T)
        dhnext = np.dot(Whh.T, dhraw)
    for dparam in [dWxh, dWhh, dWhy, dbh, dby]:
        np.clip(dparam, -5, 5, out=dparam)
    return loss, dWxh, dWhh, dWhy, dbh, dby, hs[len(inputs) - 1]


@pytest.mark.parametrize("cell", [letter_cell, letter_cell.gradient(RTRL)], ids=["backpropagation", "rtrl"])
def test_training_on_text_equals_training_with_the_loss_function_of_min_char_rnn(cell: Term[tuple[()], jax.Array]):
    text = np.resize(NUMBERS, LETTER_WINDOWS * LETTER_WINDOW + 1)
    letters = text[:-1].reshape(LETTER_WINDOWS, LETTER_WINDOW)
    next_letters = text[1:].reshape(LETTER_WINDOWS, LETTER_WINDOW)
    loss = (
        classifier(
            features=cell,
            readout=linear_readout(n_in=LETTER_UNITS, classes=len(LETTERS)),
            target="y",
            label_mask=-1.0,
            labels=Integers(),
        ).scan(to_scan=EVERY_STEP, length=LETTER_WINDOW)
        >> fst()
        >> fst()
        >> total()
        >> log("loss")
    )
    clip = gradient_clip(names=WEIGHTS, kind=HardClipElementwise(threshold=LETTER_CLIP), memory="clip")
    learner = sgd(
        trained=(WEIGHTS, Fresh()),
        learning_rate=("lr", Constant(LETTER_RATE)),
        weight_decay=("wd", Constant(0.0)),
        momentum=("mom", Constant(0.0)),
        optstate="opt",
    )
    program = (
        one_training_step(loss.reparam(clip), learner)
        .reset(to_reset=frozenset({"influence"}), prng="resets", schedule=Always())
        .scan(to_scan=EVERY_STEP, length=LETTER_WINDOWS)
    )
    parameters, state = started(program)
    data = {"x": jnp.eye(len(LETTERS))[letters], "y": jnp.asarray(next_letters)}
    after, _, logs = eqx.filter_jit(run_once)(program, parameters, state, data)

    start = {name: np.asarray(weight) for name, weight in weights_of(state).items()}
    Wxh, Whh, Why = start["U"], start["W"], start["V"]
    bh, by = start["b"].reshape(-1, 1), start["c"].reshape(-1, 1)
    h = np.zeros((LETTER_UNITS, 1))
    true_losses, clipped = [], []
    for inputs, targets in zip(letters, next_letters):
        true_loss, dWxh, dWhh, dWhy, dbh, dby, h = karpathys_loss(Wxh, Whh, Why, bh, by, inputs, targets, h)
        Wxh, Whh, Why = Wxh - LETTER_RATE * dWxh, Whh - LETTER_RATE * dWhh, Why - LETTER_RATE * dWhy
        bh, by = bh - LETTER_RATE * dbh, by - LETTER_RATE * dby
        true_losses.append(true_loss)
        clipped.append(np.max(np.abs(dbh)) == LETTER_CLIP)

    assert any(clipped) and not all(clipped)
    assert true_losses[-1] < 0.6 * true_losses[0]
    assert np.allclose(logs["loss"], true_losses, rtol=1e-10, atol=0)
    assert np.allclose(after.activations["h"], h.ravel(), rtol=0, atol=1e-10)
    true = {"U": Wxh, "W": Whh, "V": Why, "b": bh.ravel(), "c": by.ravel()}
    for name, found in weights_of(after).items():
        assert np.allclose(found, true[name], rtol=0, atol=1e-10)


def evenly(low: float, high: float, shape: tuple[int, ...]) -> jax.Array:
    return jnp.linspace(low, high, math.prod(shape)).reshape(shape)


def read_step_by_step(layer: Term[jax.Array, jax.Array], xs: jax.Array) -> Term[tuple[()], jax.Array]:
    examples, time, inputs = xs.shape
    return (
        (source("x", (inputs,)) >> layer)
        .scan(to_scan=frozenset({"x"}), length=time)
        .batch(to_map=frozenset({"x", "h", "cell"}), size=examples, shared_gradient=SummedInside())
    )


def test_the_rnn_gives_the_states_printed_in_the_stanford_course_cs231n():
    examples, time, inputs, units = 2, 3, 4, 5
    xs = evenly(-0.1, 0.3, (examples, time, inputs))
    program = read_step_by_step(rnn_layer(n_in=inputs, hidden=units), xs)
    parameters, state = started(program)
    weights = eqx.tree_at(
        lambda record: (record.linears["U"].weight, record.linears["W"].weight, record.biases["b"]),
        parameters,
        (evenly(-0.2, 0.4, (inputs, units)).T, evenly(-0.4, 0.1, (units, units)).T, evenly(-0.7, 0.1, (units,))),
    )
    start = eqx.tree_at(lambda record: record.activations["h"], state, evenly(-0.3, 0.1, (examples, units)))
    _, states, _ = run_once(program, weights, start, {"x": xs})
    printed = [
        [
            [-0.42070749, -0.27279261, -0.11074945, 0.05740409, 0.22236251],
            [-0.39525808, -0.22554661, -0.0409454, 0.14649412, 0.32397316],
            [-0.42305111, -0.24223728, -0.04287027, 0.15997045, 0.35014525],
        ],
        [
            [-0.55857474, -0.39065825, -0.19198182, 0.02378408, 0.23735671],
            [-0.27150199, -0.07088804, 0.13562939, 0.33099728, 0.50158768],
            [-0.51014825, -0.30524429, -0.06755202, 0.17806392, 0.40333043],
        ],
    ]
    assert np.allclose(states, printed, rtol=0, atol=1e-8)


def test_the_lstm_gives_the_states_printed_in_the_stanford_course_cs231n():
    def in_equinox_order(gates: jax.Array) -> jax.Array:
        into, forget, out, new = jnp.split(gates, 4, axis=-1)
        return jnp.concatenate([into, forget, new, out], axis=-1)

    examples, time, inputs, units = 2, 3, 5, 4
    xs = evenly(-0.4, 0.6, (examples, time, inputs))
    program = read_step_by_step(lstm_layer(n_in=inputs, hidden=units), xs)
    parameters, state = started(program)
    weights = eqx.tree_at(
        lambda record: (record.lstms["lstm"].weight_ih, record.lstms["lstm"].weight_hh, record.lstms["lstm"].bias),
        parameters,
        (
            in_equinox_order(evenly(-0.2, 0.9, (inputs, 4 * units))).T,
            in_equinox_order(evenly(-0.3, 0.6, (units, 4 * units))).T,
            in_equinox_order(evenly(0.2, 0.7, (4 * units,))),
        ),
    )
    start = eqx.tree_at(lambda record: record.activations["h"], state, evenly(-0.4, 0.8, (examples, units)))
    _, states, _ = run_once(program, weights, start, {"x": xs})
    printed = [
        [
            [0.01764008, 0.01823233, 0.01882671, 0.0194232],
            [0.11287491, 0.12146228, 0.13018446, 0.13902939],
            [0.31358768, 0.33338627, 0.35304453, 0.37250975],
        ],
        [
            [0.45767879, 0.4761092, 0.4936887, 0.51041945],
            [0.6704845, 0.69350089, 0.71486014, 0.7346449],
            [0.81733511, 0.83677871, 0.85403753, 0.86935314],
        ],
    ]
    assert np.allclose(states, printed, rtol=0, atol=1e-8)


def test_rtrl_learns_both_delays_one_step_at_a_time_and_backpropagation_cut_at_every_step_does_not():
    streams = DelayAdd(
        first_delay=3,
        second_delay=8,
        stretch=1,
        bits=BITS,
        count=STREAMS,
        mask_value=-1.0,
        seed=0,
    )
    x, y = (jnp.asarray(column.examples(np.arange(STREAMS))).swapaxes(0, 1) for column in load(streams, ".", 0))
    learner = adam(
        trained=(WEIGHTS, Fresh()),
        learning_rate=("lr", Constant(0.005)),
        weight_decay=("wd", Constant(0.0)),
        momentum=("mom", Constant(0.9)),
        optstate="opt",
        b2=0.999,
        eps=1e-8,
        eps_root=0.0,
    )

    def loss_at_the_end(cell: Term[tuple[()], jax.Array]) -> jax.Array:
        loss = (
            classifier(
                features=cell,
                readout=linear_readout(n_in=BIT_UNITS, classes=2),
                target="y",
                label_mask=-1.0,
                labels=Probabilities(classes=2),
            ).batch(to_map=PER_EXAMPLE, size=STREAMS, shared_gradient=SummedInside())
            >> fst()
            >> masked_mean()
            >> log("loss")
        )
        program = one_training_step(loss, learner).scan(to_scan=EVERY_STEP, length=BITS)

        def from_one_start(key: jax.Array) -> jax.Array:
            parameters, state = init_and_start(program, PRNG(key))
            _, _, logs = run_once(program, parameters, state, {"x": x, "y": y})
            return jnp.mean(logs["loss"][-200:])

        return jnp.mean(jax.jit(jax.vmap(from_one_start))(jax.random.split(jax.random.key(0), STARTS)))

    def best_loss(chances: jax.Array) -> jax.Array:
        return jnp.mean(entr(chances) + entr(1 - chances))

    chance_of_one = jnp.array([[0.5, 0.25], [1.0, 0.75]])
    knows_both_delays = best_loss(chance_of_one)
    knows_the_first_delay = best_loss(jnp.mean(chance_of_one, axis=1))
    assert loss_at_the_end(bit_cell.gradient(RTRL)) < knows_both_delays + 0.02
    assert loss_at_the_end(bit_cell) > knows_the_first_delay
