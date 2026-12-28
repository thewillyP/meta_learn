import contextlib
import tempfile
from collections.abc import Callable, Generator
from pathlib import Path
from fsspec.implementations.local import LocalFileSystem
from upath import UPath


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
