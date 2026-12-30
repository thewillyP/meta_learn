from dataclasses import dataclass
from typing import overload
import jax
import jax.numpy as jnp
import optax
from plum import dispatch

from .parametrizations import softclip


@dataclass(frozen=True)
class Clip: ...


@dataclass(frozen=True)
class NoClip(Clip): ...


@dataclass(frozen=True)
class HardClip(Clip):
    threshold: float


@dataclass(frozen=True)
class HardClipElementwise(Clip):
    threshold: float


@dataclass(frozen=True)
class SoftClip(Clip):
    threshold: float
    sharpness: float


@dataclass(frozen=True)
class SoftNormClip(Clip):
    bound: float
    ema_decay: float
    headroom: float
    init_ema: float
    eps_root: float


@overload
def clip_transform(t: NoClip) -> optax.GradientTransformation:
    return optax.identity()


@overload
def clip_transform(t: HardClip) -> optax.GradientTransformation:
    return optax.clip_by_global_norm(t.threshold)


@overload
def clip_transform(t: HardClipElementwise) -> optax.GradientTransformation:
    return optax.clip(t.threshold)


@overload
def clip_transform(t: SoftClip) -> optax.GradientTransformation:
    def update(updates: optax.Updates, params: optax.Params | None) -> optax.Updates:
        return jax.tree.map(lambda u: softclip(u, None, t.threshold, t.sharpness), updates)

    return optax.stateless(update)


@overload
def clip_transform(t: SoftNormClip) -> optax.GradientTransformation:
    def init(params: optax.Params) -> jax.Array:
        return jnp.asarray(t.init_ema)

    def update(
        updates: optax.Updates, state: optax.OptState, params: optax.Params | None = None
    ) -> tuple[optax.Updates, optax.OptState]:
        ema = jnp.asarray(state)
        sum_of_squares = sum(jnp.sum(jnp.square(u)) for u in jax.tree.leaves(updates))
        knee = t.headroom * ema
        clipped = jax.tree.map(lambda u: t.bound * u / jnp.sqrt(knee**2 + sum_of_squares + t.eps_root), updates)
        next_ema = t.ema_decay * ema + (1.0 - t.ema_decay) * jnp.sqrt(sum_of_squares + t.eps_root)
        return clipped, next_ema

    return optax.GradientTransformation(init, update)


@overload
def clip_transform(t: Clip) -> optax.GradientTransformation:
    raise TypeError(f"no clip for {type(t).__name__}")


@dispatch
def clip_transform(t: Clip) -> optax.GradientTransformation:
    raise TypeError(f"no clip for {type(t).__name__}")
