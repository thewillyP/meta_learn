from collections.abc import Callable, Mapping
from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class Scalars:
    iterations: np.ndarray
    values: Mapping[str, np.ndarray]


@dataclass(frozen=True)
class Picture:
    title: str
    series: str
    iteration: int
    pixels: NDArray[np.uint8]


@dataclass(frozen=True)
class Logging:
    scalars: Callable[[Scalars], None]
    picture: Callable[[Picture], None]
    flush: Callable[[], None]
