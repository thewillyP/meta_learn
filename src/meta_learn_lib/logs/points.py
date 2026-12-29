import contextlib
from collections.abc import Generator
from datetime import datetime
from urllib.parse import quote
import h5io
import h5py
from cattrs import Converter
from cattrs.strategies import configure_tagged_union, include_subclasses
from upath import UPath

from ..reports.drawings import Drawing
from .lib_types import Logging, Picture
from .storage import saved_at


def picture_converter() -> Converter:
    converter = Converter(structure_fallback_factory=lambda kind: lambda value, kind: value)
    include_subclasses(Drawing, converter, union_strategy=configure_tagged_union)
    return converter


@contextlib.contextmanager
def points_sink(place: UPath, run_id: str) -> Generator[Logging]:
    converter = picture_converter()
    with saved_at(place) as (path, save), h5py.File(path, "a") as file:
        file.attrs["task_id"] = run_id
        file.attrs.setdefault("created", datetime.now().isoformat())
        file.flush()

        def write(picture: Picture) -> None:
            name = quote(f"{picture.iteration}/{picture.title}/{picture.series}", safe="")
            h5io.write_hdf5(file, converter.unstructure(picture), title=name, overwrite="update", compression=0)  # pyright: ignore[reportArgumentType]
            file.flush()

        def flush() -> None:
            file.flush()
            save()

        yield Logging(scalars=lambda table: None, picture=write, flush=flush)


def saved_pictures(path: UPath) -> tuple[str, list[Picture]]:
    converter = picture_converter()
    with path.open("rb") as source, h5py.File(source, "r") as file:
        pictures = [converter.structure(h5io.read_hdf5(file, title=name), Picture) for name in file.keys()]
        return str(file.attrs["task_id"]), sorted(pictures, key=lambda picture: picture.iteration)
