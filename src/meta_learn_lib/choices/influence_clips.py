from dataclasses import dataclass
from typing import Callable, overload
import jax
import jax.numpy as jnp
from donotation import do
from matfree import decomp, funm
from plum import dispatch
from pyrsistent import pmap

from ..category.lib_types import Proxy
from ..category.writer import Writer, pure, tell
from ..environment.env import Env, Log, St
from ..lib_types import PRNG


@dataclass(frozen=True)
class Lowest: ...


@dataclass(frozen=True)
class Highest: ...


@dataclass(frozen=True)
class HowManyClipped: ...


type EigenvalueLog = Lowest | Highest | HowManyClipped


@dataclass(frozen=True)
class ClipInput:
    times_J: Callable[[jax.Array], jax.Array]
    columns: jax.Array
    memory: St


@dataclass(frozen=True)
class Clipping:
    excess: jax.Array
    next_memory: St


@dataclass(frozen=True)
class InfluenceClip: ...


@dataclass(frozen=True)
class NotClipped(InfluenceClip): ...


@dataclass(frozen=True)
class LanczosClip(InfluenceClip):
    limit: float
    vectors: int
    tolerance: float
    prng: str
    logs: tuple[tuple[str, EigenvalueLog], ...]


@dataclass(frozen=True)
class ColumnClip(InfluenceClip):
    limit: float
    vectors: int


def over_limit(eigenvalues: jax.Array, limit: float) -> jax.Array:
    return eigenvalues - jnp.clip(eigenvalues, -limit, limit)


def stopping_lanczos(vectors: int):
    """Lanczos that stops when no new direction is left, for example when J is the identity because lr is 0.

    `matfree` divides by the length of the next direction. A length of 0 turns that direction and all later ones into
    NaN, so they are dropped here. A tiny length gives a direction made of rounding errors, so the small matrix is built
    from the lengths, which keeps it apart from the real ones.
    """
    decompose = decomp.hessenberg(vectors, reortho="full", custom_vjp=False)

    def run(times_J: Callable[[jax.Array], jax.Array], start: jax.Array):
        Q, H, residual, inverse_length = decompose(times_J, start)
        lengths = jnp.diag(H, -1)  # pyright: ignore[reportArgumentType]
        T = jnp.diag(jnp.diag(H)) + jnp.diag(lengths, 1) + jnp.diag(lengths, -1)  # pyright: ignore[reportArgumentType]
        return jax.tree.map(
            lambda part: jnp.where(jnp.isfinite(part), part, 0.0),
            (Q, T, residual, inverse_length),
        )

    return run


@overload
def influence_clip(t: NotClipped) -> Callable[[ClipInput], Writer[Log, Clipping]]:
    return lambda given: pure(Proxy[Log](), Clipping(excess=jnp.zeros_like(given.columns), next_memory=given.memory))


@overload
def influence_clip(t: LanczosClip) -> Callable[[ClipInput], Writer[Log, Clipping]]:
    @do()
    def clip(given: ClipInput):
        mix_key, random_key, next_key = jax.random.split(given.memory.prngs[t.prng], 3)
        n, p = given.columns.shape
        mixed = given.columns @ jax.random.normal(mix_key, (p,), given.columns.dtype)
        start = jnp.where(
            jnp.linalg.norm(mixed) > 0,
            mixed,
            jax.random.normal(random_key, (n,), given.columns.dtype),
        )
        Q, T, residual, _ = stopping_lanczos(min(t.vectors, n))(given.times_J, start)
        eigenvalues, small_directions = jnp.linalg.eigh(T)
        directions = Q.T @ small_directions
        error = jnp.linalg.norm(residual) * jnp.abs(small_directions[-1])
        converged = error < t.tolerance * jnp.abs(eigenvalues)
        over = jnp.where(converged, over_limit(eigenvalues, t.limit), 0.0)

        def seen(kind: EigenvalueLog) -> jax.Array:
            match kind:
                case Lowest():
                    return jnp.min(eigenvalues)
                case Highest():
                    return jnp.max(eigenvalues)
                case HowManyClipped():
                    return jnp.count_nonzero(over)

        _ = yield from tell(Env(arrays=pmap({label: seen(log) for label, log in t.logs})))
        return pure(
            Proxy[Log](),
            Clipping(
                excess=(directions * over) @ (directions.T @ given.columns),
                next_memory=Env(prngs=pmap({t.prng: PRNG(next_key)})),
            ),
        )

    return clip


@overload
def influence_clip(t: ColumnClip) -> Callable[[ClipInput], Writer[Log, Clipping]]:
    """Lanczos for a function of a matrix times a vector, started from that vector.

    T. Chen, "The Lanczos algorithm for matrix functions: a handbook for scientists", https://arxiv.org/abs/2410.11090
    """

    def clip(given: ClipInput) -> Writer[Log, Clipping]:
        def excess(column: jax.Array) -> jax.Array:
            over_limit_of = funm.funm_lanczos_sym(
                funm.dense_funm_sym_eigh(lambda eigenvalue: over_limit(eigenvalue, t.limit)),
                stopping_lanczos(min(t.vectors, column.size)),
            )
            is_zero = jnp.all(column == 0)
            start = jnp.where(is_zero, jnp.ones_like(column), column)
            return jnp.where(is_zero, 0.0, over_limit_of(given.times_J, start))

        return pure(
            Proxy[Log](),
            Clipping(
                excess=jax.vmap(excess, in_axes=1, out_axes=1)(given.columns),
                next_memory=given.memory,
            ),
        )

    return clip


@overload
def influence_clip(t: InfluenceClip) -> Callable[[ClipInput], Writer[Log, Clipping]]:
    raise TypeError(f"no influence clip for {type(t).__name__}")


@dispatch
def influence_clip(t: InfluenceClip) -> Callable[[ClipInput], Writer[Log, Clipping]]:
    raise TypeError(f"no influence clip for {type(t).__name__}")
