from typing import Callable
import jax
import jax.numpy as jnp
import optax
from donotation import do
from pyrsistent import pmap

from ..backend.autodiff import R, autodiff
from ..category.lib_types import Proxy
from ..category.writer import Writer, pure, tell
from ..choices.priors import GaussianPrior, Prior, log_density
from ..choices.reductions import Reduction, counter
from ..environment.env import Env, Log, Par, St
from ..environment.origin import Origin
from ..language.term import Cell, Lift
from ..lib_types import PRNG, SCALAR


def masked_sum(
    error: Callable[[jax.Array, jax.Array], jax.Array],
    labeled: Callable[[jax.Array], jax.Array],
    mask_value: float,
    reduction: Reduction,
) -> Lift[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    count = counter(reduction)

    def summed(prediction_and_target: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        prediction, y = prediction_and_target
        unmasked = y != mask_value
        safe_y = jnp.where(unmasked, y, 0.0)
        mask = labeled(unmasked)
        errors = jnp.where(mask, error(prediction, safe_y), 0.0)
        return jnp.sum(errors), count(mask)

    return Lift(R(summed))


def squared_error(
    mask_value: float,
    reduction: Reduction,
) -> Lift[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    return masked_sum(optax.losses.squared_error, lambda unmasked: unmasked, mask_value, reduction)


def bernoulli(
    mask_value: float,
    reduction: Reduction,
) -> Lift[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    return masked_sum(
        optax.losses.sigmoid_binary_cross_entropy,
        lambda unmasked: unmasked,
        mask_value,
        reduction,
    )


def cross_entropy(
    mask_value: float,
    reduction: Reduction,
) -> Lift[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    return masked_sum(optax.safe_softmax_cross_entropy, jnp.any, mask_value, reduction)


def cross_entropy_with_integer_labels(
    mask_value: float,
    reduction: Reduction,
) -> Lift[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    def error(logits: jax.Array, y: jax.Array) -> jax.Array:
        return optax.losses.softmax_cross_entropy_with_integer_labels(logits, jnp.asarray(y, dtype=int))

    return masked_sum(error, lambda unmasked: unmasked, mask_value, reduction)


def accuracy(
    mask_value: float,
    reduction: Reduction,
) -> Lift[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    def correct(logits: jax.Array, y: jax.Array) -> jax.Array:
        return jnp.asarray(jnp.argmax(logits) == jnp.argmax(y), dtype=float)

    return masked_sum(correct, jnp.any, mask_value, reduction)


def accuracy_with_integer_labels(
    mask_value: float,
    reduction: Reduction,
) -> Lift[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    def correct(logits: jax.Array, y: jax.Array) -> jax.Array:
        return jnp.asarray(jnp.argmax(logits) == jnp.asarray(y, dtype=int), dtype=float)

    return masked_sum(correct, lambda unmasked: unmasked, mask_value, reduction)


def masked_divergence[X](
    divergence: Callable[[X], jax.Array],
    mask_value: float,
    reduction: Reduction,
) -> Lift[tuple[X, jax.Array], tuple[jax.Array, jax.Array]]:
    count = counter(reduction)

    def measured(x_and_target: tuple[X, jax.Array]) -> tuple[jax.Array, jax.Array]:
        x, y = x_and_target
        mask = jnp.any(y != mask_value)
        safe_x = jax.tree.map(lambda leaf: jnp.where(mask, leaf, 0.0), x)
        return jnp.where(mask, divergence(safe_x), 0.0), count(mask)

    return Lift(R(measured))


def kl_gaussian(
    prior: GaussianPrior,
    mask_value: float,
    reduction: Reduction,
) -> Lift[tuple[tuple[jax.Array, jax.Array], jax.Array], tuple[jax.Array, jax.Array]]:
    def divergence(posterior: tuple[jax.Array, jax.Array]) -> jax.Array:
        mu, log_var = posterior
        spread = (jnp.exp(log_var) + (mu - prior.mu) ** 2) / jnp.exp(prior.log_var)
        return -0.5 * jnp.sum(1 + log_var - prior.log_var - spread)

    return masked_divergence(divergence, mask_value, reduction)


def kl_sampled(
    prior: Prior,
    mask_value: float,
    reduction: Reduction,
) -> Lift[tuple[tuple[jax.Array, jax.Array], jax.Array], tuple[jax.Array, jax.Array]]:
    log_p = log_density(prior)

    def divergence(sample: tuple[jax.Array, jax.Array]) -> jax.Array:
        z, log_q_z = sample
        return log_q_z - log_p(z)

    return masked_divergence(divergence, mask_value, reduction)


def mean_of_labeled(sums_and_counts: tuple[jax.Array, jax.Array]) -> jax.Array:
    sums, counts = sums_and_counts
    return jnp.sum(sums) / jnp.maximum(jnp.sum(counts), 1.0)


def masked_mean() -> Lift[tuple[jax.Array, jax.Array], jax.Array]:
    return Lift(R(mean_of_labeled))


def log_labeled_mean(name: str) -> Lift[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    @do()
    def mean_and_label_count(sums_and_counts: tuple[jax.Array, jax.Array]):
        _, counts = sums_and_counts
        mean = pmap({name: mean_of_labeled(sums_and_counts)})
        label_count = pmap({name: SCALAR(jnp.sum(counts))})
        _ = yield from tell(Env(arrays=mean, scalars=label_count))
        return pure(Proxy[Env](), sums_and_counts)

    return Lift(autodiff(mean_and_label_count))


def running_total(name: str) -> Cell[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    def step(
        p: Par,
        s: St,
        sums_and_counts: tuple[jax.Array, jax.Array],
    ) -> Writer[Log, tuple[St, tuple[jax.Array, jax.Array]]]:
        sums, counts = sums_and_counts
        so_far = s.arrays[name] + jnp.stack([jnp.sum(sums), jnp.sum(counts)])
        total, seen = so_far
        return pure(Proxy[Log](), (Env.arrays[name].set(s, so_far), (total, seen)))

    def start(p: Par, key: Callable[[str], PRNG]) -> St:
        return Env(arrays=pmap({name: jnp.zeros(2)}))

    return Cell(step, Origin(lambda key: Env(), start))
