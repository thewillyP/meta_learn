from dataclasses import dataclass
from typing import overload
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray
from plum import dispatch


@dataclass(frozen=True)
class Drawing: ...


@dataclass(frozen=True)
class Image(Drawing):
    pixels: NDArray[np.uint8]


@dataclass(frozen=True)
class LabelledGrid(Drawing):
    images: NDArray[np.uint8]
    points: np.ndarray
    rows: int
    columns: int
    row_label: str
    column_label: str


@dataclass(frozen=True)
class Scatter(Drawing):
    points: np.ndarray
    labels: np.ndarray
    colour_map: str


@dataclass(frozen=True)
class Lines(Drawing):
    lines: np.ndarray
    x_label: str
    y_label: str
    line_names: tuple[str, ...]


@dataclass(frozen=True)
class GridDeformation(Drawing):
    points: np.ndarray
    labels: np.ndarray
    x_label: str
    y_label: str
    label_names: tuple[str, str]


def height_width_channels(pixels: np.ndarray) -> np.ndarray:
    channels_last = np.transpose(pixels, (1, 2, 0)) if pixels.ndim == 3 and pixels.shape[0] in (1, 3) else pixels
    return channels_last.squeeze(2) if channels_last.ndim == 3 and channels_last.shape[2] == 1 else channels_last


def drawn(figure: Figure) -> NDArray[np.uint8]:
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3]


@overload
def pixels_of(drawing: Image) -> np.ndarray:
    return height_width_channels(drawing.pixels)


@overload
def pixels_of(drawing: Scatter) -> np.ndarray:
    figure = Figure(figsize=(8, 6))
    axes = figure.subplots()
    scatter = axes.scatter(
        drawing.points[:, 0],
        drawing.points[:, 1],
        c=drawing.labels,
        cmap=drawing.colour_map,
        s=10,
    )
    axes.grid(True, alpha=0.3)
    figure.colorbar(scatter, ax=axes)
    return drawn(figure)


@overload
def pixels_of(drawing: LabelledGrid) -> np.ndarray:
    figure = Figure(figsize=(max(drawing.columns * 0.6, 4), max(drawing.rows * 0.6, 4)))
    tiles = figure.subplots(
        nrows=drawing.rows,
        ncols=drawing.columns,
        squeeze=False,
        gridspec_kw={"wspace": 0.0, "hspace": 0.0},
    )
    for axes, image, point in zip(tiles.flat, drawing.images, drawing.points, strict=True):
        picture = height_width_channels(image)
        axes.imshow(picture, cmap="gray" if picture.ndim == 2 else None, vmin=0, vmax=255, aspect="auto")
        axes.set_xticks([])
        axes.set_yticks([])
        axes.set_frame_on(False)
        axes.set_xlabel(f"{point[1]:.2f}", fontsize=7)
        axes.set_ylabel(
            f"{point[0]:.2f}",
            fontsize=7,
            rotation="horizontal",
            horizontalalignment="right",
            verticalalignment="center",
        )
        axes.label_outer()
    figure.supxlabel(drawing.column_label)
    figure.supylabel(drawing.row_label)
    return drawn(figure)


@overload
def pixels_of(drawing: Lines) -> np.ndarray:
    figure = Figure(figsize=(8, 4))
    axes = figure.subplots()
    for line, name in zip(drawing.lines.T, drawing.line_names, strict=True):
        axes.plot(line, linewidth=1, label=name)
    axes.set_xlabel(drawing.x_label)
    axes.set_ylabel(drawing.y_label)
    axes.legend(loc="upper right", fontsize=8)
    axes.grid(True, alpha=0.3)
    return drawn(figure)


@overload
def pixels_of(drawing: GridDeformation) -> np.ndarray:
    low = drawing.labels.min(axis=(0, 1))
    high = drawing.labels.max(axis=(0, 1))
    shades = (drawing.labels - low) / np.maximum(high - low, 1e-9)
    colours = np.concatenate([shades, np.full_like(shades[..., :1], 0.5)], axis=-1)
    figure = Figure(figsize=(8, 8))
    axes = figure.subplots()
    for along_row, along_column in zip(drawing.points, drawing.points.transpose(1, 0, 2), strict=True):
        axes.plot(along_row[:, 0], along_row[:, 1], color="gray", linewidth=0.7, alpha=0.5)
        axes.plot(along_column[:, 0], along_column[:, 1], color="gray", linewidth=0.7, alpha=0.5)
    axes.scatter(
        drawing.points[..., 0].ravel(),
        drawing.points[..., 1].ravel(),
        c=colours.reshape(-1, 3),
        s=30,
        edgecolors="black",
        linewidths=0.4,
    )
    first_name, second_name = drawing.label_names
    axes.set_title(f"colour: {first_name} -> red, {second_name} -> green", fontsize=9)
    axes.set_xlabel(drawing.x_label)
    axes.set_ylabel(drawing.y_label)
    axes.grid(True, alpha=0.3)
    return drawn(figure)


@overload
def pixels_of(drawing: Drawing) -> np.ndarray:
    raise TypeError(f"no way to draw {type(drawing).__name__}")


@dispatch
def pixels_of(drawing: Drawing) -> np.ndarray:
    raise TypeError(f"no way to draw {type(drawing).__name__}")
