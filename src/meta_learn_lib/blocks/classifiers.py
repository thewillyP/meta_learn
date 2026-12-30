import jax

from ..choices.reductions import PerExample
from ..language.term import Term
from ..library.layers import source
from ..library.losses import (
    accuracy,
    accuracy_with_integer_labels,
    cross_entropy,
    cross_entropy_with_integer_labels,
    log_labeled_mean,
)
from ..library.wiring import copy, fst, identity, paired
from .labels import Integers, Labels, Probabilities
from .names import ACCURACY


def classifier_outputs(
    features: Term[tuple[()], jax.Array],
    readout: Term[jax.Array, jax.Array],
    target: str,
    labels: Labels,
) -> Term[tuple[()], tuple[jax.Array, jax.Array]]:
    match labels:
        case Integers():
            shape = ()
        case Probabilities(classes):
            shape = (classes,)
    return paired(
        main=features >> readout,
        other=source(name=target, shape=shape),
    )


def classifier_scores(
    label_mask: float,
    labels: Labels,
) -> Term[tuple[jax.Array, jax.Array], tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]]:
    match labels:
        case Integers():
            loss = cross_entropy_with_integer_labels(
                mask_value=label_mask,
                reduction=PerExample(),
            )
            correct = accuracy_with_integer_labels(
                mask_value=label_mask,
                reduction=PerExample(),
            )
        case Probabilities():
            loss = cross_entropy(
                mask_value=label_mask,
                reduction=PerExample(),
            )
            correct = accuracy(
                mask_value=label_mask,
                reduction=PerExample(),
            )
    return copy() >> (loss @ correct)


def classifier(
    features: Term[tuple[()], jax.Array],
    readout: Term[jax.Array, jax.Array],
    target: str,
    label_mask: float,
    labels: Labels,
) -> Term[tuple[()], tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]]:
    return classifier_outputs(
        features=features,
        readout=readout,
        target=target,
        labels=labels,
    ) >> classifier_scores(
        label_mask=label_mask,
        labels=labels,
    )


def log_accuracy() -> Term[
    tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]],
    tuple[jax.Array, jax.Array],
]:
    return (identity() @ log_labeled_mean(ACCURACY)) >> fst()
