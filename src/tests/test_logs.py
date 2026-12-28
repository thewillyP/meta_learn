import numpy as np
from upath import UPath

from meta_learn_lib.logs.background import logging_to
from meta_learn_lib.logs.hdf5 import hdf5_curves
from meta_learn_lib.logs.lib_types import Scalars
from meta_learn_lib.logs.logs import Hdf5Log


def test_a_log_in_a_far_place_goes_on_from_the_last_checkpoint_when_the_machine_dies():
    log = UPath("memory://bucket/logs/metrics_run.h5")

    def steps(first: int, last: int) -> Scalars:
        iterations = np.arange(first, last + 1)
        return Scalars(iterations=iterations, values={"loss": 10.0 * iterations})

    logs = (Hdf5Log(directory="memory://bucket/logs"),)
    with logging_to(logs, "run", "train") as first_machine:
        first_machine.scalars(steps(1, 3))
        first_machine.flush()
        at_the_checkpoint = log.read_bytes()
        first_machine.scalars(steps(4, 4))
    log.write_bytes(at_the_checkpoint)
    with logging_to(logs, "run", "train") as second_machine:
        second_machine.scalars(steps(4, 6))

    _, (loss,) = hdf5_curves(str(log))
    assert loss.iterations.tolist() == [1, 2, 3, 4, 5, 6]
    assert loss.values.tolist() == [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
