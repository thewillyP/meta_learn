import contextlib
import os
import sqlite3
from collections.abc import Callable, Generator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime
from typing import cast, overload
import clearml
import h5py
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray
from plum import dispatch

from ..environment.env import Env


@dataclass(frozen=True)
class Scalars:
    iterations: np.ndarray
    values: Mapping[str, np.ndarray]


@dataclass(frozen=True)
class Picture:
    title: str
    series: str
    iteration: int
    pixels: NDArray[np.uint8]


@dataclass(frozen=True)
class Curve:
    label: str
    series: str
    iterations: np.ndarray
    values: np.ndarray


@dataclass(frozen=True)
class Sink:
    scalars: Callable[[Scalars], None]
    picture: Callable[[Picture], None]


@dataclass(frozen=True)
class Logging:
    scalars: Callable[[Scalars], None]
    picture: Callable[[Picture], None]
    flush: Callable[[], None]


@dataclass(frozen=True)
class LogTo: ...


@dataclass(frozen=True)
class ConsoleLog(LogTo): ...


@dataclass(frozen=True)
class SqliteLog(LogTo):
    directory: str


@dataclass(frozen=True)
class Hdf5Log(LogTo):
    directory: str


@dataclass(frozen=True)
class MatplotlibLog(LogTo):
    directory: str


@dataclass(frozen=True)
class ClearmlLog(LogTo):
    task: clearml.Task


def series_of(name: str, logged: np.ndarray) -> dict[str, np.ndarray]:
    per_step = logged.reshape(logged.shape[0], -1).astype(np.float64)
    places = tuple(np.ndindex(logged.shape[1:]))
    return {"/".join((name, *map(str, place))): per_step[:, column] for column, place in enumerate(places)}


def table_of(logs: Env, first_step: int, steps: int, log_every: int) -> Scalars:
    per_name = (series_of(name, np.asarray(logged)) for name, logged in logs.arrays.items())
    series = {label: column for found in per_name for label, column in found.items()}
    iterations = first_step + 1 + np.arange(steps)
    kept = iterations % log_every == 0
    return Scalars(iterations=iterations[kept], values={label: column[kept] for label, column in series.items()})


def no_pictures(picture: Picture) -> None:
    return None


@contextlib.contextmanager
def console_sink(title: str) -> Generator[Sink]:
    def write(table: Scalars) -> None:
        means = ", ".join(f"{label} {np.nanmean(column):.6g}" for label, column in table.values.items())
        print(f"[{title}] step {table.iterations[-1]}: {means}")

    yield Sink(scalars=write, picture=no_pictures)


@contextlib.contextmanager
def sqlite_sink(directory: str, run_id: str, title: str) -> Generator[Sink]:
    os.makedirs(directory, exist_ok=True)
    database = os.path.join(directory, f"metrics_{run_id}.sqlite")
    connection = sqlite3.connect(database, check_same_thread=False, isolation_level=None)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA cache_size=-65536")
    connection.execute("PRAGMA mmap_size=268435456")
    connection.execute("PRAGMA temp_store=MEMORY")
    connection.execute("PRAGMA wal_autocheckpoint=2000")
    connection.execute("CREATE TABLE IF NOT EXISTS series (id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL)")
    connection.execute(
        """CREATE TABLE IF NOT EXISTS scalar_data (
            series_id INTEGER NOT NULL,
            iteration INTEGER NOT NULL,
            value REAL NOT NULL,
            run_label TEXT
        )"""
    )
    connection.execute(
        """CREATE VIEW IF NOT EXISTS scalars AS
            SELECT s.name AS series, d.iteration AS iteration, d.value AS value, d.run_label AS run_label
            FROM scalar_data d JOIN series s ON d.series_id = s.id
            WHERE d.rowid IN (SELECT MAX(rowid) FROM scalar_data GROUP BY series_id, iteration, run_label)"""
    )
    connection.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
    connection.execute("INSERT OR REPLACE INTO meta VALUES ('task_id', ?)", (run_id,))
    connection.execute("INSERT OR IGNORE INTO meta VALUES ('created', ?)", (datetime.now().isoformat(),))

    def series_id(label: str) -> int:
        connection.execute("INSERT OR IGNORE INTO series(name) VALUES (?)", (label,))
        return connection.execute("SELECT id FROM series WHERE name = ?", (label,)).fetchone()[0]

    def write(table: Scalars) -> None:
        ids = {label: series_id(label) for label in table.values}
        rows = [
            (ids[label], int(iteration), float(value), title)
            for label, column in table.values.items()
            for iteration, value in zip(table.iterations, column)
            if np.isfinite(value)
        ]
        connection.execute("BEGIN")
        connection.executemany(
            "INSERT INTO scalar_data(series_id, iteration, value, run_label) VALUES (?, ?, ?, ?)", rows
        )
        connection.execute("COMMIT")

    try:
        yield Sink(scalars=write, picture=no_pictures)
    finally:
        connection.close()


@contextlib.contextmanager
def hdf5_sink(directory: str, run_id: str, title: str) -> Generator[Sink]:
    os.makedirs(directory, exist_ok=True)
    file = h5py.File(os.path.join(directory, f"metrics_{run_id}.h5"), "a")
    file.attrs["task_id"] = run_id
    file.attrs.setdefault("created", datetime.now().isoformat())

    def growing(name: str, dtype: type, blank: float) -> h5py.Dataset:
        if name not in file:
            file.create_dataset(name, shape=(0,), maxshape=(None,), dtype=dtype, fillvalue=blank, chunks=(4096,))
        return cast(h5py.Dataset, file[name])

    def slot_of(steps: h5py.Dataset, step: int) -> int:
        if len(steps) == 0 or steps[-1] < step:
            return len(steps)
        return int(np.searchsorted(steps[:], step))

    def write(table: Scalars) -> None:
        for label, column in table.values.items():
            numbers = growing(label, np.float64, np.nan)
            numbers.attrs["series"] = title
            steps = growing(f"{label}_iterations", np.int32, -1)
            first = slot_of(steps, int(table.iterations[0]))
            last = first + len(table.iterations)
            needed = max(len(numbers), last)
            numbers.resize((needed,))
            steps.resize((needed,))
            numbers[first:last] = column
            steps[first:last] = table.iterations
        file.flush()

    try:
        yield Sink(scalars=write, picture=no_pictures)
    finally:
        file.close()


def hdf5_curves(path: str) -> tuple[str, list[Curve]]:
    with h5py.File(path, "r") as file:
        names: list[str] = []
        file.visit(names.append)
        labels = [name for name in names if "series" in file[name].attrs]
        values = {label: np.asarray(cast(h5py.Dataset, file[label])[:]) for label in labels}
        steps = {label: np.asarray(cast(h5py.Dataset, file[f"{label}_iterations"])[:]) for label in labels}
        kept = {label: (steps[label] >= 0) & np.isfinite(values[label]) for label in labels}
        curves = [
            Curve(
                label=label,
                series=str(file[label].attrs["series"]),
                iterations=steps[label][kept[label]],
                values=values[label][kept[label]],
            )
            for label in labels
        ]
        return str(file.attrs["task_id"]), curves


def height_width_channels(pixels: np.ndarray) -> np.ndarray:
    channels_last = np.transpose(pixels, (1, 2, 0)) if pixels.ndim == 3 and pixels.shape[0] in (1, 3) else pixels
    return channels_last.squeeze(2) if channels_last.ndim == 3 and channels_last.shape[2] == 1 else channels_last


@contextlib.contextmanager
def matplotlib_sink(directory: str) -> Generator[Sink]:
    os.makedirs(directory, exist_ok=True)
    curves: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}

    def file_for(*parts: str | int) -> str:
        return os.path.join(directory, "_".join(str(part).replace("/", "_") for part in parts) + ".png")

    def save(picture: Picture) -> None:
        image = height_width_channels(picture.pixels)
        figure = Figure()
        axes = figure.subplots()
        axes.imshow(image, cmap="gray" if image.ndim == 2 else None, vmin=0, vmax=255)
        axes.set_title(f"{picture.title} - {picture.series}")
        axes.axis("off")
        figure.savefig(file_for(picture.title, picture.series, picture.iteration), dpi=150, bbox_inches="tight")

    def keep(table: Scalars) -> None:
        for label, column in table.values.items():
            curves.setdefault(label, []).append((table.iterations, column))

    try:
        yield Sink(scalars=keep, picture=save)
    finally:
        for label, pieces in curves.items():
            iterations = np.concatenate([steps for steps, _ in pieces])
            values = np.concatenate([column for _, column in pieces])
            finite = np.isfinite(values)
            figure = Figure(figsize=(10, 6))
            axes = figure.subplots()
            axes.plot(
                iterations[finite],
                values[finite],
                linewidth=1,
                marker="." if np.count_nonzero(finite) == 1 else None,
            )
            axes.set_xlabel("Iteration")
            axes.set_ylabel("Value")
            axes.set_title(label)
            axes.grid(True, alpha=0.3)
            figure.savefig(file_for(label), dpi=150, bbox_inches="tight")


@contextlib.contextmanager
def clearml_sink(task: clearml.Task, title: str) -> Generator[Sink]:
    logger = task.get_logger()

    def write(table: Scalars) -> None:
        for label, column in table.values.items():
            for iteration, value in zip(table.iterations, column):
                if np.isfinite(value):
                    logger.report_scalar(title=label, series=title, value=float(value), iteration=int(iteration))

    def show(picture: Picture) -> None:
        logger.report_image(
            title=picture.title,
            series=picture.series,
            iteration=picture.iteration,
            image=height_width_channels(picture.pixels),
        )

    try:
        yield Sink(scalars=write, picture=show)
    finally:
        logger.flush()


@overload
def opened(kind: ConsoleLog, run_id: str, title: str) -> contextlib.AbstractContextManager[Sink]:
    return console_sink(title)


@overload
def opened(kind: ClearmlLog, run_id: str, title: str) -> contextlib.AbstractContextManager[Sink]:
    return clearml_sink(kind.task, title)


@overload
def opened(kind: SqliteLog, run_id: str, title: str) -> contextlib.AbstractContextManager[Sink]:
    return sqlite_sink(kind.directory, run_id, title)


@overload
def opened(kind: Hdf5Log, run_id: str, title: str) -> contextlib.AbstractContextManager[Sink]:
    return hdf5_sink(kind.directory, run_id, title)


@overload
def opened(kind: MatplotlibLog, run_id: str, title: str) -> contextlib.AbstractContextManager[Sink]:
    return matplotlib_sink(os.path.join(kind.directory, f"images_{run_id}"))


@overload
def opened(kind: LogTo, run_id: str, title: str) -> contextlib.AbstractContextManager[Sink]:
    raise TypeError(f"no way to log to {type(kind).__name__}")


@dispatch
def opened(kind: LogTo, run_id: str, title: str) -> contextlib.AbstractContextManager[Sink]:
    raise TypeError(f"no way to log to {type(kind).__name__}")


def under(prefix: str, logging: Logging) -> Logging:
    def scalars(table: Scalars) -> None:
        logging.scalars(replace(table, values={prefix + label: column for label, column in table.values.items()}))

    def picture(image: Picture) -> None:
        logging.picture(replace(image, series=prefix + image.series))

    return Logging(scalars=scalars, picture=picture, flush=logging.flush)


@contextlib.contextmanager
def in_background(sink: Sink) -> Generator[Logging]:
    with ThreadPoolExecutor(max_workers=1) as worker:
        waiting: list[Future[None]] = []

        def flush() -> None:
            while waiting:
                waiting.pop(0).result()

        yield Logging(
            scalars=lambda table: waiting.append(worker.submit(sink.scalars, table)),
            picture=lambda image: waiting.append(worker.submit(sink.picture, image)),
            flush=flush,
        )
        flush()


@contextlib.contextmanager
def logging_to(kinds: tuple[LogTo, ...], run_id: str, title: str) -> Generator[Logging]:
    with contextlib.ExitStack() as stack:
        sinks = [stack.enter_context(opened(kind, run_id, title)) for kind in kinds]

        def scalars_to_all(table: Scalars) -> None:
            if len(table.iterations) > 0:
                for sink in sinks:
                    sink.scalars(table)

        def picture_to_all(image: Picture) -> None:
            for sink in sinks:
                sink.picture(image)

        with in_background(Sink(scalars=scalars_to_all, picture=picture_to_all)) as logging:
            yield logging
