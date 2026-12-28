import math
from dataclasses import dataclass, replace
import jax

from ..data.streams import DataStream
from ..language.term import Term
from ..runner.run import Evaluation, Experiment
from .setups import pooled_pass


@dataclass(frozen=True)
class WholeSet:
    stream: DataStream
    size: int


def evaluated_once[Y](
    training: Experiment[Y],
    example: Term[tuple[()], tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]],
    mapped: frozenset[str],
    batch: int,
    reduce: Term[tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]], jax.Array],
    weights: frozenset[str],
    to_reset: frozenset[str],
    own: frozenset[str],
    sets: tuple[WholeSet, ...],
) -> tuple[Evaluation[jax.Array], ...]:
    def over(whole: WholeSet) -> Evaluation[jax.Array]:
        experiment = replace(
            training,
            program=pooled_pass(
                example=example,
                mapped=mapped,
                batch=batch,
                reduce=reduce,
                weights=weights,
                to_reset=to_reset,
                own=own,
                prefix=whole.stream.prefix,
            ),
            streams=(whole.stream,),
            steps_per_call=1,
            calls=math.ceil(whole.size / batch),
            must_stay_finite=frozenset(),
            checkpoints_per_run=0,
            samplers=(),
        )
        return Evaluation(experiment=experiment, weights=weights)

    return tuple(over(whole) for whole in sets)
