import shutil
import time
import numpy as np
import pytest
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


def test_a_job_killed_before_its_first_number_can_start_again(tmp_path):
    left_by_the_killed_job = tmp_path / "left" / "metrics_run.h5"
    left_by_the_killed_job.parent.mkdir()
    with logging_to((Hdf5Log(directory=str(tmp_path)),), "run", "train"):
        shutil.copy(tmp_path / "metrics_run.h5", left_by_the_killed_job)
    with logging_to((Hdf5Log(directory=str(left_by_the_killed_job.parent)),), "run", "train") as restarted:
        restarted.scalars(Scalars(iterations=np.array([1, 2]), values={"loss": np.array([5.0, 4.0])}))

    _, (loss,) = hdf5_curves(str(left_by_the_killed_job))
    assert (loss.iterations.tolist(), loss.values.tolist()) == ([1, 2], [5.0, 4.0])


def test_a_failed_write_stops_the_run_and_not_only_its_end(tmp_path):
    one_step_two_values = Scalars(iterations=np.array([1]), values={"loss": np.array([5.0, 4.0])})
    good = Scalars(iterations=np.array([2]), values={"loss": np.array([3.0])})
    logged_after_the_failure = 0
    with pytest.raises(TypeError):
        with logging_to((Hdf5Log(directory=str(tmp_path)),), "run", "train") as logging:
            logging.scalars(one_step_two_values)
            while logged_after_the_failure < 200:
                time.sleep(0.01)
                logging.scalars(good)
                logged_after_the_failure += 1
    assert logged_after_the_failure < 200
