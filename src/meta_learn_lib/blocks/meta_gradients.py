from dataclasses import dataclass
import jax

from ..language.term import Term


@dataclass(frozen=True)
class PlainGradient: ...


@dataclass(frozen=True)
class NaturalGradient[Y]:
    damping: float
    outputs: Term[tuple[()], Y]
    loss: Term[Y, jax.Array]


type MetaGradient = PlainGradient | NaturalGradient
