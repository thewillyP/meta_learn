import math
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from jax.scipy.special import entr

from meta_learn_lib.blocks.classifiers import classifier
from meta_learn_lib.blocks.labels import Integers, Probabilities
from meta_learn_lib.blocks.readouts import linear_readout
from meta_learn_lib.blocks.rnn import (
    GRU_LAYER_CARRIED,
    GRU_LAYER_WEIGHTS,
    LSTM_LAYER_CARRIED,
    LSTM_LAYER_WEIGHTS,
    gru_layer,
    lstm_layer,
    rnn_layer,
)
from meta_learn_lib.choices.activations import Relu, activation
from meta_learn_lib.choices.clips import HardClip, HardClipElementwise
from meta_learn_lib.choices.initializers import Constant, LecunNormal, Zeros
from meta_learn_lib.choices.priors import GaussianPrior
from meta_learn_lib.choices.reductions import PerExample
from meta_learn_lib.choices.starters import Fresh
from meta_learn_lib.data.datasets import DelayAdd, Everywhere, Sos, load
from meta_learn_lib.environment.env import Env
from meta_learn_lib.environment.reset_schedule import Always
from meta_learn_lib.environment.shared_gradient import SummedInside
from meta_learn_lib.language.init import init_and_start
from meta_learn_lib.language.run import run_once
from meta_learn_lib.language.term import Term
from meta_learn_lib.lib_types import PRNG
from meta_learn_lib.library.layers import bias, gaussian_sample, linear, source
from meta_learn_lib.library.learning_rules import rtrl
from meta_learn_lib.library.losses import bernoulli, kl_gaussian, masked_mean
from meta_learn_lib.library.optimizers import adam, sgd
from meta_learn_lib.library.reparametrizations import gradient_clip
from meta_learn_lib.library.wiring import add, copy, fst, halves, identity, log, paired, total

from .by_hand import weights_of
from .small_programs import CELL_WEIGHTS, PER_EXAMPLE, WEIGHTS, one_training_step, started

EVERY_STEP = frozenset({"x", "y"})
RTRL = rtrl(targets=CELL_WEIGHTS, states=frozenset({"h"}), influence="influence")

TEXT = "hello world, this is a small text for a small network to learn. "
LETTERS, NUMBERS = np.unique(list(TEXT), return_inverse=True)
LETTER_UNITS, LETTER_WINDOW, LETTER_WINDOWS = 10, 25, 100
LETTER_RATE, LETTER_CLIP = 0.01, 5.0

BIT_UNITS, BITS, STREAMS, STARTS = 12, 4000, 8, 8

EMBEDDING, GATED_UNITS, GATED_STREAMS, GATED_WINDOW, GATED_WINDOWS = 8, 10, 4, 12, 60
GATED_RATE, GATED_CLIP = 2.0, 0.25

PIXELS, VAE_UNITS, VAE_LATENT, VAE_BATCH, VAE_STEPS = 784, 400, 20, 32, 40
VAE_RATE = 1e-3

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


# From the PyTorch examples, Copyright (c) 2017, Pytorch contributors, BSD 3-Clause License: the model and the
# training loop of the word language model, without dropout,
# https://github.com/pytorch/examples/blob/28d16ffaa50702f18cae7eba7c67bf03794770cd/word_language_model/model.py
# https://github.com/pytorch/examples/blob/28d16ffaa50702f18cae7eba7c67bf03794770cd/word_language_model/main.py
class RNNModel(nn.Module):
    def __init__(self, rnn_type, ntoken, ninp, nhid, nlayers):
        super().__init__()
        self.ntoken = ntoken
        self.encoder = nn.Embedding(ntoken, ninp)
        self.rnn = getattr(nn, rnn_type)(ninp, nhid, nlayers)
        self.decoder = nn.Linear(nhid, ntoken)
        self.rnn_type = rnn_type
        self.nhid = nhid
        self.nlayers = nlayers

    def forward(self, input, hidden):
        emb = self.encoder(input)
        output, hidden = self.rnn(emb, hidden)
        decoded = self.decoder(output)
        decoded = decoded.view(-1, self.ntoken)
        return F.log_softmax(decoded, dim=1), hidden

    def init_hidden(self, bsz):
        weight = next(self.parameters())
        if self.rnn_type == "LSTM":
            return (
                weight.new_zeros(self.nlayers, bsz, self.nhid),
                weight.new_zeros(self.nlayers, bsz, self.nhid),
            )
        else:
            return weight.new_zeros(self.nlayers, bsz, self.nhid)


def repackage_hidden(h):
    if isinstance(h, torch.Tensor):
        return h.detach()
    else:
        return tuple(repackage_hidden(v) for v in h)


def pytorchs_language_model_step(model, hidden, data, targets, clip, lr):
    model.zero_grad()
    hidden = repackage_hidden(hidden)
    output, hidden = model(data, hidden)
    loss = nn.NLLLoss()(output, targets)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    for p in model.parameters():
        p.data.add_(p.grad, alpha=-lr)
    return loss.item(), norm.item(), hidden


def as_torch(array: jax.Array) -> torch.Tensor:
    return torch.tensor(np.asarray(array))


def gru_in_pytorchs_order(record: Env) -> dict[str, torch.Tensor]:
    cell = record.grus["gru"]
    assert cell.bias is not None and cell.bias_n is not None
    return {
        "rnn.weight_ih_l0": as_torch(cell.weight_ih),
        "rnn.weight_hh_l0": as_torch(cell.weight_hh),
        "rnn.bias_ih_l0": as_torch(cell.bias),
        "rnn.bias_hh_l0": as_torch(jnp.concatenate([jnp.zeros(2 * GATED_UNITS), cell.bias_n])),
    }


def lstm_in_pytorchs_order(record: Env) -> dict[str, torch.Tensor]:
    cell = record.lstms["lstm"]
    assert cell.bias is not None
    return {
        "rnn.weight_ih_l0": as_torch(cell.weight_ih),
        "rnn.weight_hh_l0": as_torch(cell.weight_hh),
        "rnn.bias_ih_l0": as_torch(cell.bias),
        "rnn.bias_hh_l0": torch.zeros(4 * GATED_UNITS),
    }


@pytest.mark.parametrize(
    ("kind", "layer", "cell_weights", "carried", "cell_in_pytorchs_order"),
    [
        ("GRU", gru_layer, GRU_LAYER_WEIGHTS, GRU_LAYER_CARRIED, gru_in_pytorchs_order),
        ("LSTM", lstm_layer, LSTM_LAYER_WEIGHTS, LSTM_LAYER_CARRIED, lstm_in_pytorchs_order),
    ],
    ids=["gru", "lstm"],
)
def test_training_on_text_equals_the_word_language_model_of_the_pytorch_examples(
    kind: str,
    layer: Callable[[int, int], Term[jax.Array, jax.Array]],
    cell_weights: frozenset[str],
    carried: frozenset[str],
    cell_in_pytorchs_order: Callable[[Env], dict[str, torch.Tensor]],
):
    trained = cell_weights | {"embedding", "V", "c"}
    text = np.resize(NUMBERS, (GATED_STREAMS, GATED_WINDOWS * GATED_WINDOW + 1))
    text = np.stack([np.roll(stream, 7 * place) for place, stream in enumerate(text)])
    letters = text[:, :-1].reshape(GATED_STREAMS, GATED_WINDOWS, GATED_WINDOW).swapaxes(0, 1)
    next_letters = text[:, 1:].reshape(GATED_STREAMS, GATED_WINDOWS, GATED_WINDOW).swapaxes(0, 1)
    loss = (
        classifier(
            features=source("x", (len(LETTERS),))
            >> linear(n_in=len(LETTERS), n=EMBEDDING, weights=("embedding", LecunNormal()))
            >> layer(EMBEDDING, GATED_UNITS),
            readout=linear_readout(n_in=GATED_UNITS, classes=len(LETTERS)),
            target="y",
            label_mask=-1.0,
            labels=Integers(),
        )
        .scan(to_scan=EVERY_STEP, length=GATED_WINDOW)
        .batch(to_map=EVERY_STEP | carried, size=GATED_STREAMS, shared_gradient=SummedInside())
        >> fst()
        >> masked_mean()
        >> log("loss")
    )
    learner = sgd(
        trained=(trained, Fresh()),
        learning_rate=("lr", Constant(GATED_RATE)),
        weight_decay=("wd", Constant(0.0)),
        momentum=("mom", Constant(0.0)),
        optstate="opt",
    )
    clip = gradient_clip(names=trained, kind=HardClip(threshold=GATED_CLIP), memory="clip")
    program = one_training_step(loss.reparam(clip), learner).scan(to_scan=EVERY_STEP, length=GATED_WINDOWS)
    parameters, state = started(program)
    data = {"x": jnp.eye(len(LETTERS))[letters], "y": jnp.asarray(next_letters)}
    after, _, logs = eqx.filter_jit(run_once)(program, parameters, state, data)

    def in_pytorchs_order(record: Env) -> dict[str, torch.Tensor]:
        return cell_in_pytorchs_order(record) | {
            "encoder.weight": as_torch(record.linears["embedding"].weight.T),
            "decoder.weight": as_torch(record.linears["V"].weight),
            "decoder.bias": as_torch(record.biases["c"]),
        }

    model = RNNModel(kind, len(LETTERS), EMBEDDING, GATED_UNITS, 1).double()
    model.load_state_dict(in_pytorchs_order(state))
    # PyTorch adds two biases where one is enough: what is zero in the second one stays zero.
    second_bias = model.rnn.bias_hh_l0
    needed = second_bias.detach() != 0
    second_bias.register_hook(lambda grad: grad * needed)
    hidden = model.init_hidden(GATED_STREAMS)
    true_losses, norms = [], []
    for inputs, targets in zip(letters, next_letters):
        true_loss, norm, hidden = pytorchs_language_model_step(
            model, hidden, torch.tensor(inputs.T), torch.tensor(targets.T).reshape(-1), GATED_CLIP, GATED_RATE
        )
        true_losses.append(true_loss)
        norms.append(norm)

    # The clip of PyTorch adds 1e-6 to the norm it divides by, so the two are not equal to the last digit.
    clipped = [norm > GATED_CLIP for norm in norms]
    assert any(clipped) and not all(clipped)
    assert true_losses[-1] < 0.6 * true_losses[0]
    assert np.allclose(logs["loss"], true_losses, rtol=1e-5, atol=0)
    true = model.state_dict()
    for name, found in in_pytorchs_order(after).items():
        assert np.allclose(found, true[name], rtol=0, atol=1e-4)


# From the PyTorch examples, Copyright (c) 2017, Pytorch contributors, BSD 3-Clause License: the VAE, its loss and
# its training step, with the noise handed in instead of drawn,
# https://github.com/pytorch/examples/blob/fcce71c1f0ae34bef104aeea8e0e008ea58058a8/vae/main.py
class VAE(nn.Module):
    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(784, 400)
        self.fc21 = nn.Linear(400, 20)
        self.fc22 = nn.Linear(400, 20)
        self.fc3 = nn.Linear(20, 400)
        self.fc4 = nn.Linear(400, 784)

    def encode(self, x):
        h1 = F.relu(self.fc1(x))
        return self.fc21(h1), self.fc22(h1)

    def reparameterize(self, mu, logvar, eps):
        std = torch.exp(0.5 * logvar)
        return mu + eps * std

    def decode(self, z):
        h3 = F.relu(self.fc3(z))
        return torch.sigmoid(self.fc4(h3))

    def forward(self, x, eps):
        mu, logvar = self.encode(x.view(-1, 784))
        z = self.reparameterize(mu, logvar, eps)
        return self.decode(z), mu, logvar


def pytorchs_vae_loss(recon_x, x, mu, logvar):
    BCE = F.binary_cross_entropy(recon_x, x.view(-1, 784), reduction="sum")
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD


def test_training_a_vae_equals_the_vae_of_the_pytorch_examples():
    crosses = Sos(
        grid_size=28,
        sigma_x=1.0,
        sigma_y=1.0,
        centers=Everywhere(count=VAE_BATCH * VAE_STEPS),
        seed=0,
    )
    pictures, _ = load(crosses, ".", 0)
    images = np.asarray(pictures.examples(np.arange(VAE_BATCH * VAE_STEPS)), dtype=np.float64)
    images = images.reshape(VAE_STEPS, VAE_BATCH, PIXELS)

    def dense(n_in: int, n: int, name: str) -> Term[jax.Array, jax.Array]:
        return linear(n_in=n_in, n=n, weights=(name, LecunNormal())) >> bias(
            shape=(n,), offset=(f"{name}_bias", Zeros())
        )

    image = source("image", (PIXELS,))
    encoder = dense(PIXELS, VAE_UNITS, "fc1") >> activation(Relu()) >> dense(VAE_UNITS, 2 * VAE_LATENT, "fc2")
    decoder = dense(VAE_LATENT, VAE_UNITS, "fc3") >> activation(Relu()) >> dense(VAE_UNITS, PIXELS, "fc4")
    reconstruction = paired(main=gaussian_sample("noise") >> decoder, other=image) >> bernoulli(
        mask_value=-1.0,
        reduction=PerExample(),
    )
    divergence = paired(main=identity(), other=image) >> kl_gaussian(
        prior=GaussianPrior(mu=0.0, log_var=0.0),
        mask_value=-1.0,
        reduction=PerExample(),
    )
    loss = (
        (image >> encoder >> halves() >> copy() >> (reconstruction @ divergence)).batch(
            to_map=frozenset({"image", "noise"}),
            size=VAE_BATCH,
            shared_gradient=SummedInside(),
        )
        >> ((fst() >> total()) @ (fst() >> total()))
        >> add()
        >> log("loss")
    )
    layers = ("fc1", "fc2", "fc3", "fc4")
    learner = adam(
        trained=(frozenset(layers) | {f"{name}_bias" for name in layers}, Fresh()),
        learning_rate=("lr", Constant(VAE_RATE)),
        weight_decay=("wd", Constant(0.0)),
        momentum=("mom", Constant(0.9)),
        optstate="opt",
        b2=0.999,
        eps=1e-8,
        eps_root=0.0,
    )
    program = one_training_step(loss, learner).scan(to_scan=frozenset({"image"}), length=VAE_STEPS)
    parameters, state = started(program)
    after, _, logs = eqx.filter_jit(run_once)(program, parameters, state, {"image": jnp.asarray(images)})

    def in_pytorchs_order(record: Env) -> dict[str, torch.Tensor]:
        weight = {name: as_torch(record.linears[name].weight) for name in layers}
        offset = {name: as_torch(record.biases[f"{name}_bias"]) for name in layers}
        weight["fc21"], weight["fc22"] = weight.pop("fc2").chunk(2)
        offset["fc21"], offset["fc22"] = offset.pop("fc2").chunk(2)
        return {f"{name}.weight": w for name, w in weight.items()} | {f"{name}.bias": b for name, b in offset.items()}

    def drawn(keys: jax.Array, _: None) -> tuple[jax.Array, jax.Array]:
        now, later = jax.vmap(jax.random.split, out_axes=1)(keys)
        return later, jax.vmap(lambda key: jax.random.normal(key, (VAE_LATENT,)))(now)

    _, noise = jax.lax.scan(drawn, state.prngs["noise"], None, length=VAE_STEPS)
    model = VAE().double()
    model.load_state_dict(in_pytorchs_order(state))
    optimizer = torch.optim.Adam(model.parameters(), lr=VAE_RATE)
    true_losses = []
    for data, eps in zip(torch.tensor(images), as_torch(noise)):
        optimizer.zero_grad()
        recon_batch, mu, logvar = model(data, eps)
        true_loss = pytorchs_vae_loss(recon_batch, data, mu, logvar)
        true_loss.backward()
        true_losses.append(true_loss.item())
        optimizer.step()

    assert true_losses[-1] < 0.6 * true_losses[0]
    assert np.allclose(logs["loss"], true_losses, rtol=1e-10, atol=0)
    true = model.state_dict()
    for name, found in in_pytorchs_order(after).items():
        assert np.allclose(found, true[name], rtol=0, atol=1e-10)
