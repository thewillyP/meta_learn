from dataclasses import dataclass
from typing import Callable

from ..category.mealy import Mealy
from ..choices.influence_clips import InfluenceClip
from ..choices.products import Product
from ..choices.step_changes import StepChange
from ..lib_types import PRNG
from .env import Log, Par, St
from .origin import Origin


@dataclass(frozen=True)
class RuleInput[X, Y]:
    cell: Mealy[Log, Par, Par, St, St, X, X, Y, Y]
    changes: tuple[StepChange, ...]
    product: Product
    clip: InfluenceClip
    clip_memory: frozenset[str]


@dataclass(frozen=True)
class LearningRule[X, Y]:
    targets: frozenset[str]
    states: frozenset[str]
    on_cell: Callable[[RuleInput[X, Y]], Mealy[Log, Par, Par, St, St, X, X, Y, Y]]
    gradient_memory_origin: Callable[[Callable[[Par, Callable[[str], PRNG]], St]], Origin]
