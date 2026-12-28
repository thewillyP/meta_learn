import equinox as eqx
import jax
import jax.numpy as jnp
from pyrsistent import pmap

from meta_learn_lib.blocks.classifiers import classifier
from meta_learn_lib.blocks.labels import Integers
from meta_learn_lib.blocks.readouts import linear_readout
from meta_learn_lib.blocks.rnn import rnn_layer
from meta_learn_lib.blocks.setups import held_out_pass
from meta_learn_lib.choices.starters import Fresh
from meta_learn_lib.environment.env import Env
from meta_learn_lib.environment.optimizer import Optimizer
from meta_learn_lib.environment.record import recordwise
from meta_learn_lib.environment.reset_schedule import Always
from meta_learn_lib.environment.shared_gradient import SharedGradient
from meta_learn_lib.language.build import build
from meta_learn_lib.language.init import init_and_start
from meta_learn_lib.language.layout import layout
from meta_learn_lib.language.term import Term
from meta_learn_lib.lib_types import DATA, PRNG
from meta_learn_lib.library.layers import source
from meta_learn_lib.library.losses import masked_mean
from meta_learn_lib.library.wiring import drop, fst, last, seed
from meta_learn_lib.utility.util import prefixed, zero_cotangent_like

INPUTS, HIDDEN, CLASSES, TIME, BATCH = 2, 4, 3, 5, 3
CELL_WEIGHTS = frozenset({"W", "U", "b"})
WEIGHTS = CELL_WEIGHTS | {"V", "c"}
CARRIED = frozenset({"h", "influence"})
PER_EXAMPLE = CARRIED | {"x", "y"}

rnn_cell = source("x", (INPUTS,)) >> rnn_layer(n_in=INPUTS, hidden=HIDDEN)


def batched_rnn_loss(
    cell: Term[tuple[()], jax.Array],
    shared_gradient: SharedGradient,
) -> Term[tuple[()], jax.Array]:
    return (
        classifier(
            features=cell.scan(to_scan=frozenset({"x"}), length=TIME) >> last(),
            readout=linear_readout(n_in=HIDDEN, classes=CLASSES),
            target="y",
            label_mask=-1.0,
            labels=Integers(),
        ).batch(to_map=PER_EXAMPLE, size=BATCH, shared_gradient=shared_gradient)
        >> fst()
        >> masked_mean()
    )


def one_training_step(loss: Term[tuple[()], jax.Array], learner: Optimizer) -> Term[tuple[()], tuple[()]]:
    return (loss >> seed()).learn(learner)


def train_then_validate(
    step: Term[tuple[()], tuple[()]],
    steps: int,
    validation: Term[tuple[()], jax.Array],
) -> Term[tuple[()], jax.Array]:
    every_step = step.reset(to_reset=CARRIED, prng="resets", schedule=Always()).rename(
        prefixed(names=PER_EXAMPLE | {"resets"}, prefix="train_")
    )
    return (
        every_step.scan(to_scan=frozenset(layout(every_step)), length=steps)
        >> drop()
        >> held_out_pass(
            body=validation,
            trained=(WEIGHTS, Fresh()),
            to_reset=CARRIED,
            prng="resets",
            own=PER_EXAMPLE | {"resets"},
            prefix="val_",
        )
    )


def random_batches(name: str, leading: tuple[int, ...], number: int) -> Env:
    x_key, y_key = jax.random.split(jax.random.key(number))
    x = jax.random.normal(x_key, (*leading, BATCH, TIME, INPUTS))
    y = jax.random.randint(y_key, (*leading, BATCH), 0, CLASSES)
    return Env(data=pmap({f"{name}x": DATA(x), f"{name}y": DATA(y)}))


def started[X, Y](program: Term[X, Y]) -> tuple[Env, Env]:
    return init_and_start(program, PRNG(jax.random.key(0)))


@eqx.filter_jit
def value_and_gradient(
    program: Term[tuple[()], jax.Array],
    parameters: Env,
    state: Env,
    data: Env,
) -> tuple[jax.Array, Env]:
    everything = recordwise().mappend(parameters, data)
    (after, value), back = build(program).step.arrow.run((everything, (state, ()))).value
    gradient, _ = back((zero_cotangent_like(after), jnp.ones_like(value))).value
    return value, gradient
