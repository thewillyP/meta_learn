import shutil
import time
import h5py
import numpy as np
import pytest
from upath import UPath

from meta_learn_lib.logs.background import logging_to
from meta_learn_lib.logs.hdf5 import hdf5_curves
from meta_learn_lib.logs.lib_types import Picture, Scalars
from meta_learn_lib.logs.logs import Hdf5Log, PointsLog
from meta_learn_lib.logs.points import saved_pictures
from meta_learn_lib.logs.storage import Disk, R2
from meta_learn_lib.reports.drawings import Lines, pixels_of


def test_a_log_in_a_far_place_goes_on_from_the_last_checkpoint_when_the_machine_dies(monkeypatch):
    for name in ("R2_ADDRESS", "R2_KEY", "R2_SECRET"):
        monkeypatch.setenv(name, "not used in memory")
    log = UPath("memory://bucket/logs/metrics_run.h5")

    def steps(first: int, last: int) -> Scalars:
        iterations = np.arange(first, last + 1)
        return Scalars(iterations=iterations, values={"loss": 10.0 * iterations})

    logs = (Hdf5Log(directory="memory://bucket/logs", server=R2()),)
    with logging_to(logs, "run", "train", "") as first_machine:
        first_machine.scalars(steps(1, 3))
        first_machine.flush()
        at_the_checkpoint = log.read_bytes()
        first_machine.scalars(steps(4, 4))
    log.write_bytes(at_the_checkpoint)
    with logging_to(logs, "run", "train", "") as second_machine:
        second_machine.scalars(steps(4, 6))

    _, (loss,) = hdf5_curves(log)
    assert loss.iterations.tolist() == [1, 2, 3, 4, 5, 6]
    assert loss.values.tolist() == [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]


def test_a_job_killed_before_its_first_number_can_start_again(tmp_path):
    left_by_the_killed_job = tmp_path / "left" / "metrics_run.h5"
    left_by_the_killed_job.parent.mkdir()
    with logging_to((Hdf5Log(directory=str(tmp_path), server=Disk()),), "run", "train", ""):
        shutil.copy(tmp_path / "metrics_run.h5", left_by_the_killed_job)
    with logging_to((Hdf5Log(directory=str(left_by_the_killed_job.parent), server=Disk()),), "run", "train", "") as restarted:
        restarted.scalars(Scalars(iterations=np.array([1, 2]), values={"loss": np.array([5.0, 4.0])}))

    _, (loss,) = hdf5_curves(UPath(left_by_the_killed_job))
    assert (loss.iterations.tolist(), loss.values.tolist()) == ([1, 2], [5.0, 4.0])


def test_a_curves_file_says_which_settings_made_it(tmp_path):
    settings = "trial: SMALL_TRIAL\nLEARNING_RATE: 0.001\n"
    with logging_to((Hdf5Log(directory=str(tmp_path), server=Disk()),), "run", "train", settings) as logging:
        logging.scalars(Scalars(iterations=np.array([1]), values={"loss": np.array([5.0])}))

    with h5py.File(tmp_path / "metrics_run.h5", "r") as file:
        assert file.attrs["settings"] == settings


def test_a_failed_write_stops_the_run_and_not_only_its_end(tmp_path):
    one_step_two_values = Scalars(iterations=np.array([1]), values={"loss": np.array([5.0, 4.0])})
    good = Scalars(iterations=np.array([2]), values={"loss": np.array([3.0])})
    logged_after_the_failure = 0
    with pytest.raises(TypeError):
        with logging_to((Hdf5Log(directory=str(tmp_path), server=Disk()),), "run", "train", "") as logging:
            logging.scalars(one_step_two_values)
            while logged_after_the_failure < 200:
                time.sleep(0.01)
                logging.scalars(good)
                logged_after_the_failure += 1
    assert logged_after_the_failure < 200


def test_a_picture_is_kept_as_numbers_and_drawn_later_as_it_would_be_drawn_live(tmp_path):
    def lines(iteration: int, height: float) -> Picture:
        drawing = Lines(
            lines=np.full((5, 2), height, dtype=np.float32),
            x_label="row",
            y_label="probability",
            line_names=("zero", "one"),
        )
        return Picture(title="rows/seen", series="trace/0", iteration=iteration, drawing=drawing)

    logs = (PointsLog(directory=str(tmp_path), server=Disk()),)
    with logging_to(logs, "run", "train", "") as killed_later:
        killed_later.picture(lines(20, 0.1))
        killed_later.picture(lines(100, 0.2))
    with logging_to(logs, "run", "train", "") as restarted:
        restarted.picture(lines(100, 0.3))

    run_id, (first, second) = saved_pictures(UPath(tmp_path / "points_run.h5"))
    assert run_id == "run"
    for kept, live in ((first, lines(20, 0.1)), (second, lines(100, 0.3))):
        assert (kept.title, kept.series, kept.iteration) == (live.title, live.series, live.iteration)
        match kept.drawing:
            case Lines(line_names=line_names):
                assert line_names == ("zero", "one")
            case _:
                pytest.fail("the lines came back as another kind of drawing")
        assert np.array_equal(pixels_of(kept.drawing), pixels_of(live.drawing))
