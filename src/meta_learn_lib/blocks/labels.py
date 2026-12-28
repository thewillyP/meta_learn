from dataclasses import dataclass


@dataclass(frozen=True)
class Integers: ...


@dataclass(frozen=True)
class Probabilities:
    classes: int


type Labels = Integers | Probabilities
