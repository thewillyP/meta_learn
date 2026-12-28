import contextlib
import os
import tempfile
from collections.abc import Callable, Generator
from dataclasses import dataclass
from pathlib import Path
from fsspec.implementations.local import LocalFileSystem
from upath import UPath


@dataclass(frozen=True)
class Disk: ...


@dataclass(frozen=True)
class R2: ...


@dataclass(frozen=True)
class Amazon: ...


type Server = Disk | R2 | Amazon


def path_on(server: Server, path: str) -> UPath:
    match server:
        case Disk():
            return UPath(path, protocol="file")
        case R2():
            return UPath(
                path,
                endpoint_url=os.environ["R2_ADDRESS"],
                key=os.environ["R2_KEY"],
                secret=os.environ["R2_SECRET"],
            )
        case Amazon():
            return UPath(
                path,
                endpoint_url=os.environ["AMAZON_ADDRESS"],
                key=os.environ["AWS_ACCESS_KEY_ID"],
                secret=os.environ["AWS_SECRET_ACCESS_KEY"],
            )


@contextlib.contextmanager
def saved_at(place: UPath) -> Generator[tuple[Path, Callable[[], None]]]:
    place.parent.mkdir(parents=True, exist_ok=True)
    match place.fs:
        case LocalFileSystem():
            yield Path(place.path), lambda: None
        case files:
            with tempfile.TemporaryDirectory() as folder:
                copy = Path(folder) / place.name
                if place.exists():
                    files.get_file(place.path, str(copy))

                def save() -> None:
                    files.put_file(str(copy), place.path)

                try:
                    yield copy, save
                finally:
                    save()
