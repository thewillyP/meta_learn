import math
from dataclasses import dataclass
import jax

from ..data.streams import DataStream
from ..language.term import Term
from ..runner.run import Evaluation, Experiment
from .names import FIRST_TOTAL, SECOND_TOTAL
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
    to_reset: frozenset[str],
    own: frozenset[str],
    sets: tuple[WholeSet, ...],
) -> tuple[Evaluation[jax.Array], ...]:
    own_with_totals = own | {FIRST_TOTAL, SECOND_TOTAL}

    def over(whole: WholeSet) -> Evaluation[jax.Array]:
        experiment = Experiment(
            program=pooled_pass(
                example=example,
                mapped=mapped,
                batch=batch,
                reduce=reduce,
                to_reset=to_reset,
                own=own_with_totals,
                prefix=whole.stream.prefix,
            ),
            streams=(whole.stream,),
            steps_per_call=1,
            calls=math.ceil(whole.size / batch),
            must_stay_finite=frozenset(),
            checkpoints_per_run=0,
            samplers=(),
            root=training.root,
            global_seed=training.global_seed,
            parameter_seed=training.parameter_seed,
            loader_seed=training.loader_seed,
            prefetch_buffer_size=training.prefetch_buffer_size,
            loader_workers=training.loader_workers,
            checkpoint_root=training.checkpoint_root,
            log_every=training.log_every,
            log_title=training.log_title,
            logs=training.logs,
        )
        own_here = frozenset(whole.stream.prefix + name for name in own_with_totals)
        return Evaluation(experiment=experiment, own=own_here)

    return tuple(over(whole) for whole in sets)
