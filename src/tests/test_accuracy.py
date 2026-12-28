import jax
import jax.numpy as jnp
from pyrsistent import pmap

from meta_learn_lib.blocks.classifiers import classifier, log_accuracy
from meta_learn_lib.blocks.labels import Integers, Probabilities
from meta_learn_lib.environment.env import Env
from meta_learn_lib.environment.record import fold, recordwise
from meta_learn_lib.environment.shared_gradient import SummedInside
from meta_learn_lib.language.build import build
from meta_learn_lib.language.term import Term
from meta_learn_lib.lib_types import DATA
from meta_learn_lib.library.layers import source
from meta_learn_lib.library.losses import masked_mean
from meta_learn_lib.library.wiring import identity

from .small_programs import started

MASK = -1.0


def logged_accuracy(
    example: Term[tuple[()], tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]],
    x: jax.Array,
    y: jax.Array,
) -> jax.Array:
    program = (
        example.batch(to_map=frozenset({"x", "y"}), size=len(x), shared_gradient=SummedInside())
        >> log_accuracy()
        >> masked_mean()
    )
    parameters, state = started(program)
    data = Env(data=pmap({"x": DATA(x), "y": DATA(y)}))
    result = build(program).step.arrow.run((recordwise().mappend(parameters, data), (state, ())))
    return fold(result.log).arrays["accuracy"]


def test_accuracy_is_the_share_of_labeled_examples_whose_largest_output_is_the_label():
    example = classifier(
        features=source("x", (3,)),
        readout=identity(),
        target="y",
        label_mask=MASK,
        labels=Integers(),
    )
    right, wrong, unlabeled, also_right = [2.0, 1.0, 0.0], [2.0, 1.0, 0.0], [9.0, 0.0, 0.0], [0.0, 1.0, 5.0]
    x = jnp.array([right, wrong, unlabeled, also_right])
    assert jnp.allclose(logged_accuracy(example, x, jnp.array([0.0, 1.0, MASK, 2.0])), 2 / 3)


def test_accuracy_with_probabilities_as_target_compares_the_largest_of_both():
    example = classifier(
        features=source("x", (2,)),
        readout=identity(),
        target="y",
        label_mask=MASK,
        labels=Probabilities(classes=2),
    )
    x = jnp.array([[3.0, 1.0], [3.0, 1.0], [3.0, 1.0], [0.0, 1.0]])
    y = jnp.array([[0.75, 0.25], [0.25, 0.75], [MASK, MASK], [0.25, 0.75]])
    assert jnp.allclose(logged_accuracy(example, x, y), 2 / 3)
