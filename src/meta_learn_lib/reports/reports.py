from collections.abc import Mapping
from dataclasses import dataclass
from typing import overload
import numpy as np
from numpy.typing import NDArray
from plum import dispatch
from umap.umap_ import UMAP

from ..data.datasets import Pixels, inverse_pixel_function
from ..environment.env import Env
from .disentanglement import Metric, score
from .drawings import GridDeformation, Image, LabelledGrid, Lines, Scatter
from ..logs.lib_types import Logging, Picture, Scalars


@dataclass(frozen=True)
class Reporter: ...


@dataclass(frozen=True)
class ImageReporter(Reporter):
    title: str
    log: str
    pixels: Pixels


@dataclass(frozen=True)
class UmapReporter(Reporter):
    title: str
    points: str
    labels: str


@dataclass(frozen=True)
class GridReporter(Reporter):
    title: str
    images: str
    rows: int
    columns: int
    pixels: Pixels


@dataclass(frozen=True)
class LabelledGridReporter(Reporter):
    title: str
    images: str
    points: str
    rows: int
    columns: int
    row_label: str
    column_label: str
    pixels: Pixels


@dataclass(frozen=True)
class PlotReporter(Reporter):
    title: str
    log: str
    x_label: str
    y_label: str
    line_names: tuple[str, ...]


@dataclass(frozen=True)
class GridDeformationReporter(Reporter):
    title: str
    points: str
    labels: str
    per_axis: int
    x_label: str
    y_label: str
    label_names: tuple[str, str]


@dataclass(frozen=True)
class DisentanglementReporter(Reporter):
    title: str
    points: str
    factors: str
    metrics: Mapping[str, Metric]


def for_display(images: np.ndarray, pixels: Pixels) -> NDArray[np.uint8]:
    shown = np.clip(inverse_pixel_function(pixels)(images), 0.0, 1.0)
    return np.round(shown * 255).astype(np.uint8)


def tiled(images: np.ndarray, rows: int, columns: int) -> np.ndarray:
    in_rows = images.reshape(rows, columns, *images.shape[1:])
    return np.block([list(row) for row in in_rows])


def in_two_dimensions(points: np.ndarray) -> np.ndarray:
    if points.shape[1] == 2:
        return points
    return UMAP(n_components=2, n_neighbors=min(15, len(points) - 1)).fit_transform(points)


@overload
def report(kind: ImageReporter, logs: Env, iteration: int, logging: Logging) -> None:
    shown = for_display(np.asarray(logs.arrays[kind.log]), kind.pixels)
    for place in np.ndindex(shown.shape[:-3]):
        series = "/".join((kind.log, *map(str, place)))
        image = Image(pixels=shown[place])
        logging.picture(Picture(title=kind.title, series=series, iteration=iteration, drawing=image))


@overload
def report(kind: UmapReporter, logs: Env, iteration: int, logging: Logging) -> None:
    logged_points = np.asarray(logs.arrays[kind.points])
    logged_labels = np.asarray(logs.arrays[kind.labels])
    for place in np.ndindex(logged_points.shape[:-2]):
        points = in_two_dimensions(logged_points[place])
        labels = logged_labels[place].reshape(len(points), -1)
        one_label = labels.shape[1] == 1
        for component in range(labels.shape[1]):
            scatter = Scatter(
                points=points,
                labels=labels[:, component],
                colour_map="tab10" if one_label else "viridis",
            )
            series = "/".join((kind.points, *map(str, place), *(() if one_label else (f"dim{component}",))))
            logging.picture(Picture(title=kind.title, series=series, iteration=iteration, drawing=scatter))


@overload
def report(kind: GridReporter, logs: Env, iteration: int, logging: Logging) -> None:
    shown = for_display(np.asarray(logs.arrays[kind.images]), kind.pixels)
    for place in np.ndindex(shown.shape[:-4]):
        series = "/".join((kind.images, *map(str, place)))
        whole = Image(pixels=tiled(shown[place], kind.rows, kind.columns))
        logging.picture(Picture(title=kind.title, series=series, iteration=iteration, drawing=whole))


@overload
def report(kind: LabelledGridReporter, logs: Env, iteration: int, logging: Logging) -> None:
    shown = for_display(np.asarray(logs.arrays[kind.images]), kind.pixels)
    logged_points = np.asarray(logs.arrays[kind.points])
    for place in np.ndindex(shown.shape[:-4]):
        grid = LabelledGrid(
            images=shown[place],
            points=logged_points[place],
            rows=kind.rows,
            columns=kind.columns,
            row_label=kind.row_label,
            column_label=kind.column_label,
        )
        series = "/".join((kind.images, *map(str, place)))
        logging.picture(Picture(title=kind.title, series=series, iteration=iteration, drawing=grid))


@overload
def report(kind: PlotReporter, logs: Env, iteration: int, logging: Logging) -> None:
    logged = np.asarray(logs.arrays[kind.log])
    for place in np.ndindex(logged.shape[:-2]):
        lines = Lines(
            lines=logged[place],
            x_label=kind.x_label,
            y_label=kind.y_label,
            line_names=kind.line_names,
        )
        series = "/".join((kind.log, *map(str, place)))
        logging.picture(Picture(title=kind.title, series=series, iteration=iteration, drawing=lines))


@overload
def report(kind: GridDeformationReporter, logs: Env, iteration: int, logging: Logging) -> None:
    logged_points = np.asarray(logs.arrays[kind.points])
    logged_labels = np.asarray(logs.arrays[kind.labels])
    for place in np.ndindex(logged_points.shape[:-2]):
        grid = GridDeformation(
            points=logged_points[place].reshape(kind.per_axis, kind.per_axis, 2),
            labels=logged_labels[place].reshape(kind.per_axis, kind.per_axis, 2),
            x_label=kind.x_label,
            y_label=kind.y_label,
            label_names=kind.label_names,
        )
        series = "/".join((kind.points, *map(str, place)))
        logging.picture(Picture(title=kind.title, series=series, iteration=iteration, drawing=grid))


@overload
def report(kind: DisentanglementReporter, logs: Env, iteration: int, logging: Logging) -> None:
    logged_points = np.asarray(logs.arrays[kind.points])
    logged_factors = np.asarray(logs.arrays[kind.factors])
    for place in np.ndindex(logged_points.shape[:-2]):
        latent_means = logged_points[place]
        factors = logged_factors[place].reshape(len(latent_means), -1)
        values = {
            "/".join((kind.title, name, *map(str, place))): np.array([score(metric, latent_means, factors)])
            for name, metric in kind.metrics.items()
        }
        logging.scalars(Scalars(iterations=np.array([iteration]), values=values))


@overload
def report(kind: Reporter, logs: Env, iteration: int, logging: Logging) -> None:
    raise TypeError(f"no report for {type(kind).__name__}")


@dispatch
def report(kind: Reporter, logs: Env, iteration: int, logging: Logging) -> None:
    raise TypeError(f"no report for {type(kind).__name__}")
