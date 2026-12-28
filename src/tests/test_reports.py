from unittest.mock import Mock
import jax.numpy as jnp
import numpy as np
from pyrsistent import pmap

from meta_learn_lib.data.datasets import Raw
from meta_learn_lib.environment.env import Env
from meta_learn_lib.logs.background import logging_to
from meta_learn_lib.logs.logs import ClearmlLog
from meta_learn_lib.reports.reports import ImageReporter, PlotReporter, Reporter, report


def sent_to_clearml(kind: Reporter, logged: np.ndarray) -> np.ndarray:
    task = Mock()
    with logging_to((ClearmlLog(task=task),), "", "", "") as logging:
        report(kind, Env(arrays=pmap({"logged": jnp.asarray(logged)})), 1, logging)
    return task.get_logger().report_image.call_args.kwargs["image"]


def test_an_image_reaches_clearml_with_its_shades():
    image = sent_to_clearml(
        ImageReporter(title="", log="logged", pixels=Raw()),
        np.array([[[-1.0, 0.0], [0.2, 2.0]]]),
    )
    assert image.dtype == np.uint8
    assert image.tolist() == [[0, 0], [51, 255]]


def test_a_drawn_plot_reaches_clearml_with_its_colours():
    plot = sent_to_clearml(
        PlotReporter(title="", log="logged", x_label="", y_label="", line_names=("line",)),
        np.zeros((5, 1)),
    )
    first_line_colour = (31, 119, 180)
    assert plot.dtype == np.uint8
    assert (plot == first_line_colour).all(axis=-1).any()
