from dataclasses import dataclass


@dataclass(frozen=True)
class Lowest: ...


@dataclass(frozen=True)
class Highest: ...


@dataclass(frozen=True)
class HowManyClipped: ...


type EigenvalueLog = Lowest | Highest | HowManyClipped


@dataclass(frozen=True)
class NotClipped: ...


@dataclass(frozen=True)
class LanczosClip:
    limit: float
    vectors: int
    tolerance: float
    prng: str
    logs: tuple[tuple[str, EigenvalueLog], ...]


type InfluenceClip = NotClipped | LanczosClip
