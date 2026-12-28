import os
import subprocess
import sys
from pathlib import Path

EXPERIMENTS = Path(__file__).parent.parent.parent / "examples" / "experiments"


def archive(folder: Path, *settings: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "archive_clearml.py",
            f"SCRATCH={folder}",
            "archive_server=disk",
            "archive.place=${SCRATCH}/archive",
            *settings,
        ],
        cwd=EXPERIMENTS,
        capture_output=True,
        text=True,
    )


def test_a_packed_sweep_comes_back_the_same_and_nothing_is_overwritten(tmp_path: Path):
    sweep = tmp_path / "logs" / "first_sweep"
    (sweep / "images").mkdir(parents=True)
    written = {f"metrics_{run}.h5": os.urandom(1000 * run) for run in range(3)} | {"images/one.png": b"one"}
    for name, content in written.items():
        (sweep / name).write_bytes(content)

    packed = archive(tmp_path, "mode=pack", "mode.folder=${SCRATCH}/logs/first_sweep")
    packed_twice = archive(tmp_path, "mode=pack", "mode.folder=${SCRATCH}/logs/first_sweep")
    back = archive(tmp_path, "mode=bring_back", "mode.sweep=first_sweep", "mode.into=${SCRATCH}/back")
    back_twice = archive(tmp_path, "mode=bring_back", "mode.sweep=first_sweep", "mode.into=${SCRATCH}/back")

    assert (packed.returncode, back.returncode) == (0, 0), packed.stderr + back.stderr
    assert "nothing in the archive is overwritten" in packed_twice.stderr
    assert "it is not overwritten" in back_twice.stderr
    found = tmp_path / "back" / "first_sweep"
    assert {str(path.relative_to(found)): path.read_bytes() for path in found.rglob("*") if path.is_file()} == written
    assert [path.name for path in (tmp_path / "back").iterdir()] == ["first_sweep"]
    listed = (tmp_path / "archive" / "first_sweep.files.txt").read_text().splitlines()
    assert sorted(listed) == sorted(f"{len(content)} {name}" for name, content in written.items())
