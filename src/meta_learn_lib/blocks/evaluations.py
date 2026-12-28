from dataclasses import replace

from ..data.streams import DataStream
from ..language.term import Term
from ..runner.run import Experiment
from .names import TEST_LOSS


def evaluated_once[Y, Z](
    training: Experiment[Y],
    program: Term[tuple[()], Z],
    stream: DataStream,
) -> Experiment[Z]:
    return replace(
        training,
        program=program,
        streams=(stream,),
        steps_per_call=1,
        calls=1,
        must_stay_finite=frozenset({TEST_LOSS}),
        checkpoints_per_run=0,
        samplers=(),
    )
