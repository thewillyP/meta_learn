import contextlib
import sqlite3
from collections.abc import Generator
from dataclasses import dataclass
from datetime import datetime
from typing import overload
import clearml
import numpy as np
from matplotlib.figure import Figure
from plum import dispatch
from upath import UPath

from ..reports.drawings import pixels_of
from .hdf5 import hdf5_sink
from .lib_types import Logging, Picture, Scalars
from .points import points_sink
from .storage import Server, path_on, saved_at


@dataclass(frozen=True)
class LogTo: ...


@dataclass(frozen=True)
class ConsoleLog(LogTo): ...


@dataclass(frozen=True)
class SqliteLog(LogTo):
    directory: str
    server: Server


@dataclass(frozen=True)
class Hdf5Log(LogTo):
    directory: str
    server: Server


@dataclass(frozen=True)
class PointsLog(LogTo):
    directory: str
    server: Server


@dataclass(frozen=True)
class MatplotlibLog(LogTo):
    directory: str
    server: Server


@dataclass(frozen=True)
class ClearmlLog(LogTo):
    task: clearml.Task


@contextlib.contextmanager
def console_sink(title: str) -> Generator[Logging]:
    def write(table: Scalars) -> None:
        means = ", ".join(f"{label} {np.nanmean(column):.6g}" for label, column in table.values.items())
        print(f"[{title}] step {table.iterations[-1]}: {means}")

    yield Logging(scalars=write, picture=lambda picture: None, flush=lambda: None)


@contextlib.contextmanager
def sqlite_sink(place: UPath, run_id: str, title: str, settings: str) -> Generator[Logging]:
    with (
        saved_at(place) as (path, save),
        contextlib.closing(sqlite3.connect(path, check_same_thread=False, isolation_level=None)) as connection,
    ):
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
        connection.execute("INSERT OR REPLACE INTO meta VALUES ('settings', ?)", (settings,))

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

        def flush() -> None:
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            save()

        yield Logging(scalars=write, picture=lambda picture: None, flush=flush)


@contextlib.contextmanager
def matplotlib_sink(directory: UPath) -> Generator[Logging]:
    curves: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}

    def store(figure: Figure, *parts: str | int) -> None:
        name = "_".join(str(part).replace("/", "_") for part in parts) + ".png"
        with saved_at(directory / name) as (path, _):
            figure.savefig(path, dpi=150, bbox_inches="tight")

    def save(picture: Picture) -> None:
        image = pixels_of(picture.drawing)
        figure = Figure()
        axes = figure.subplots()
        axes.imshow(image, cmap="gray" if image.ndim == 2 else None, vmin=0, vmax=255)
        axes.set_title(f"{picture.title} - {picture.series}")
        axes.axis("off")
        store(figure, picture.title, picture.series, picture.iteration)

    def keep(table: Scalars) -> None:
        for label, column in table.values.items():
            curves.setdefault(label, []).append((table.iterations, column))

    try:
        yield Logging(scalars=keep, picture=save, flush=lambda: None)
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
            store(figure, label)


@contextlib.contextmanager
def clearml_sink(task: clearml.Task, title: str) -> Generator[Logging]:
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
            image=pixels_of(picture.drawing),
        )

    try:
        yield Logging(scalars=write, picture=show, flush=lambda: None)
    finally:
        logger.flush()


@overload
def opened(kind: ConsoleLog, run_id: str, title: str, settings: str) -> contextlib.AbstractContextManager[Logging]:
    return console_sink(title)


@overload
def opened(kind: ClearmlLog, run_id: str, title: str, settings: str) -> contextlib.AbstractContextManager[Logging]:
    return clearml_sink(kind.task, title)


@overload
def opened(kind: SqliteLog, run_id: str, title: str, settings: str) -> contextlib.AbstractContextManager[Logging]:
    return sqlite_sink(path_on(kind.server, kind.directory) / f"metrics_{run_id}.sqlite", run_id, title, settings)


@overload
def opened(kind: Hdf5Log, run_id: str, title: str, settings: str) -> contextlib.AbstractContextManager[Logging]:
    return hdf5_sink(path_on(kind.server, kind.directory) / f"metrics_{run_id}.h5", run_id, title, settings)


@overload
def opened(kind: PointsLog, run_id: str, title: str, settings: str) -> contextlib.AbstractContextManager[Logging]:
    return points_sink(path_on(kind.server, kind.directory) / f"points_{run_id}.h5", run_id)


@overload
def opened(kind: MatplotlibLog, run_id: str, title: str, settings: str) -> contextlib.AbstractContextManager[Logging]:
    return matplotlib_sink(path_on(kind.server, kind.directory) / f"images_{run_id}")


@overload
def opened(kind: LogTo, run_id: str, title: str, settings: str) -> contextlib.AbstractContextManager[Logging]:
    raise TypeError(f"no way to log to {type(kind).__name__}")


@dispatch
def opened(kind: LogTo, run_id: str, title: str, settings: str) -> contextlib.AbstractContextManager[Logging]:
    raise TypeError(f"no way to log to {type(kind).__name__}")
