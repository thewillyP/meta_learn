import subprocess
import sys
from pathlib import Path

EXPERIMENTS = Path(__file__).parent.parent.parent / "examples" / "experiments"


def started_run(folder: Path) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [
            sys.executable,
            "main_local.py",
            "trial=DELAY_ADD_ONLINE_TRIAL",
            "args.deterministic=true",
            f"args.cache_dir={folder}/cache",
            "args.run_id=run",
            f"SCRATCH={folder}",
            "DELAY_ADD_ONLINE.calls=2",
            "DELAY_ADD_ONLINE.checkpoints_per_run=1",
        ],
        cwd=EXPERIMENTS,
    )


def test_two_deterministic_runs_that_compile_apart_give_the_same_bits(tmp_path: Path):
    folders = (tmp_path / "one", tmp_path / "two")
    runs = [started_run(folder) for folder in folders]
    assert [run.wait() for run in runs] == [0, 0]
    one, two = [(folder / "datasets" / "checkpoints" / "run" / "checkpoint.eqx").read_bytes() for folder in folders]
    assert one == two
