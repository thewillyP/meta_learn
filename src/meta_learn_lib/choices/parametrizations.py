from dataclasses import dataclass
from typing import Callable, overload
import jax
import jax.numpy as jnp
from plum import dispatch


@dataclass(frozen=True)
class Parametrization: ...


@dataclass(frozen=True)
class Unchanged(Parametrization): ...


@dataclass(frozen=True)
class Exp(Parametrization): ...


@dataclass(frozen=True)
class Softplus(Parametrization): ...


@dataclass(frozen=True)
class HardRelu(Parametrization): ...


@dataclass(frozen=True)
class SoftRelu(Parametrization):
    clip: float


@dataclass(frozen=True)
class SiluPositive(Parametrization):
    scale: float


@dataclass(frozen=True)
class Squared(Parametrization):
    scale: float


@dataclass(frozen=True)
class SoftClamp(Parametrization):
    a: float | None
    b: float | None
    clip: float


def softminus(x: jax.Array) -> jax.Array:
    return -jax.nn.softplus(-x)


def softclip(x: jax.Array, a: float | None, b: float | None, sharpness: float) -> jax.Array:
    c = sharpness / ((b - a) / 2) if a is not None and b is not None else sharpness
    below = softminus(c * (x - a)) / c if a is not None else 0.0
    above = jax.nn.softplus(c * (x - b)) / c if b is not None else 0.0
    return x - below - above


def lambert_w(x: jax.Array, iterations: int) -> jax.Array:
    w = jnp.log1p(x)
    for _ in range(iterations):
        ew = jnp.exp(w)
        wew = w * ew
        w = w - (wew - x) / (ew * (w + 1) - (w + 2) * (wew - x) / (2 * w + 2))
    return w


@overload
def parametrization(t: Unchanged) -> tuple[Callable[[jax.Array], jax.Array], Callable[[jax.Array], jax.Array]]:
    return lambda x: x, lambda y: y


@overload
def parametrization(t: Exp) -> tuple[Callable[[jax.Array], jax.Array], Callable[[jax.Array], jax.Array]]:
    return jnp.exp, jnp.log


@overload
def parametrization(t: Softplus) -> tuple[Callable[[jax.Array], jax.Array], Callable[[jax.Array], jax.Array]]:
    return jax.nn.softplus, lambda y: jnp.log(jnp.expm1(y))


@overload
def parametrization(t: HardRelu) -> tuple[Callable[[jax.Array], jax.Array], Callable[[jax.Array], jax.Array]]:
    return lambda x: jnp.maximum(x, 0.0), lambda y: y


@overload
def parametrization(t: SoftRelu) -> tuple[Callable[[jax.Array], jax.Array], Callable[[jax.Array], jax.Array]]:
    return lambda x: x - softminus(t.clip * x) / t.clip, lambda y: y


@overload
def parametrization(t: SiluPositive) -> tuple[Callable[[jax.Array], jax.Array], Callable[[jax.Array], jax.Array]]:
    offset = lambert_w(jnp.asarray(1 / jnp.e), 20)

    def forward(x: jax.Array) -> jax.Array:
        return x * jax.nn.sigmoid(t.scale * x) + offset

    def inverse(y: jax.Array) -> jax.Array:
        z = t.scale * (y - offset)
        return (z + lambert_w(z * jnp.exp(-z), 20)) / t.scale

    return forward, inverse


@overload
def parametrization(t: Squared) -> tuple[Callable[[jax.Array], jax.Array], Callable[[jax.Array], jax.Array]]:
    return lambda x: (t.scale * x) ** 2, lambda y: jnp.sqrt(y) / t.scale


@overload
def parametrization(t: SoftClamp) -> tuple[Callable[[jax.Array], jax.Array], Callable[[jax.Array], jax.Array]]:
    return lambda x: softclip(x, t.a, t.b, t.clip), lambda y: y


@overload
def parametrization(t: Parametrization) -> tuple[Callable[[jax.Array], jax.Array], Callable[[jax.Array], jax.Array]]:
    raise TypeError(f"no parametrization for {type(t).__name__}")


@dispatch
def parametrization(t: Parametrization) -> tuple[Callable[[jax.Array], jax.Array], Callable[[jax.Array], jax.Array]]:
    raise TypeError(f"no parametrization for {type(t).__name__}")
