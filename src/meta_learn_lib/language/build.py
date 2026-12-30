from typing import overload
import jax
from plum import dispatch

from ..backend.autodiff import mealy_autodiff
from ..backend.combinators import batch, borrow, learn, reset, scan
from ..category.lib_types import Proxy
from ..category.mealy import Mealy, lift
from ..category.writer import Writer, pure
from ..choices.influence_clips import NotClipped
from ..choices.products import Exact
from ..environment.env import Env
from ..environment.learning_rule import RuleInput
from ..environment.record import recordwise, rename
from ..utility.util import by_name
from .init import start
from .term import (
    Batch,
    Borrow,
    Cell,
    Gradient,
    Learn,
    Lift,
    PerTask,
    Rename,
    Reparam,
    Reset,
    Scan,
    Source,
    Tensor,
    Term,
    Then,
)


@overload
def build[X, Y](t: Cell[X, Y]) -> Mealy[Env, Env, Env, Env, Env, X, X, Y, Y]:
    return mealy_autodiff(t.step, recordwise())


@overload
def build[X, Y](t: Lift[X, Y]) -> Mealy[Env, Env, Env, Env, Env, X, X, Y, Y]:
    return lift(Proxy[tuple[Env, Env]](), t.lens, recordwise())


@overload
def build(t: Source) -> Mealy[Env, Env, Env, Env, Env, tuple[()], tuple[()], jax.Array, jax.Array]:
    def step(p: Env, s: Env, x: tuple[()]) -> Writer[Env, tuple[Env, jax.Array]]:
        return pure(Proxy[Env](), (s, p.data[t.name]))

    return mealy_autodiff(step, recordwise())


@overload
def build[X, Y, Z](t: Then[X, Y, Z]) -> Mealy[Env, Env, Env, Env, Env, X, X, Z, Z]:
    return build(t.f) >> build(t.g)


@overload
def build[X, Y, U, V](
    t: Tensor[X, Y, U, V],
) -> Mealy[Env, Env, Env, Env, Env, tuple[X, U], tuple[X, U], tuple[Y, V], tuple[Y, V]]:
    return build(t.f) @ build(t.g)


@overload
def build[X, Y](t: Rename[X, Y]) -> Mealy[Env, Env, Env, Env, Env, X, X, Y, Y]:
    return rename(build(t.cell), t.transpositions)


@overload
def build[X, Y](t: Reparam[X, Y]) -> Mealy[Env, Env, Env, Env, Env, X, X, Y, Y]:
    return build(t.cell).reparam(t.reparametrization.lens, t.reparametrization.monoid)


@overload
def build[X, Y](t: Reset[X, Y]) -> Mealy[Env, Env, Env, Env, Env, X, X, Y, Y]:
    return reset(build(t.cell), lambda p, key: start(t.cell, p, by_name(key)), t.to_reset, t.prng, t.schedule)


@overload
def build[X, Y](t: Scan[X, Y]) -> Mealy[Env, Env, Env, Env, Env, X, X, Y, Y]:
    return scan(build(t.cell), t.to_scan, t.length)


@overload
def build[X, Y](t: Batch[X, Y]) -> Mealy[Env, Env, Env, Env, Env, X, X, Y, Y]:
    return batch(build(t.cell), t.to_map, t.size, t.shared_gradient)


@overload
def build[X, Y](t: Learn[X, Y]) -> Mealy[Env, Env, Env, Env, Env, X, X, Y, Y]:
    return learn(t.opt, build(t.body))


@overload
def build[X, Y](t: Borrow[X, Y]) -> Mealy[Env, Env, Env, Env, Env, X, X, Y, Y]:
    return borrow(build(t.body), t.borrowed.names)


@overload
def build[X, Y](t: Gradient[X, Y]) -> Mealy[Env, Env, Env, Env, Env, X, X, Y, Y]:
    return t.learning_rule.on_cell(
        RuleInput(
            cell=build(t.cell),
            changes=(),
            product=Exact(),
            clip=NotClipped(),
            clip_memory=frozenset(),
        )
    )


@overload
def build[X, Y](t: PerTask[X, Y]) -> Mealy[Env, Env, Env, Env, Env, X, X, Y, Y]:
    return build(t.cell)


@overload
def build[X, Y](t: Term[X, Y]) -> Mealy[Env, Env, Env, Env, Env, X, X, Y, Y]:
    raise NotImplementedError(type(t).__name__)


@dispatch
def build[X, Y](t: Term[X, Y]) -> Mealy[Env, Env, Env, Env, Env, X, X, Y, Y]:
    raise NotImplementedError
