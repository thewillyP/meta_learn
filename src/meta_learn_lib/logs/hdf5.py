import contextlib
from collections.abc import Generator
from dataclasses import dataclass
from datetime import datetime
from typing import cast
import h5py
import numpy as np
from upath import UPath

from .lib_types import Logging, Scalars
from .storage import saved_at


@dataclass(frozen=True)
class Curve:
    label: str
    series: str
    iterations: np.ndarray
    values: np.ndarray


@contextlib.contextmanager
def hdf5_sink(place: UPath, run_id: str, title: str, settings: str) -> Generator[Logging]:
    with saved_at(place) as (path, save), h5py.File(path, "a") as file:
        file.attrs["task_id"] = run_id
        file.attrs.setdefault("created", datetime.now().isoformat())
        file.attrs["settings"] = settings
        file.flush()

        def growing(name: str, dtype: type, blank: float) -> h5py.Dataset:
            if name not in file:
                file.create_dataset(
                    name,
                    shape=(0,),
                    maxshape=(None,),
                    dtype=dtype,
                    fillvalue=blank,
                    chunks=(4096,),
                    shuffle=True,
                    compression="gzip",
                )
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

        def flush() -> None:
            file.flush()
            save()

        yield Logging(scalars=write, picture=lambda picture: None, flush=flush)


def hdf5_curves(path: str) -> tuple[str, list[Curve]]:
    with UPath(path).open("rb") as source, h5py.File(source, "r") as file:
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
