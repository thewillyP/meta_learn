import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import clearml
import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, DictConfig, OmegaConf
from s3fs import S3FileSystem
from upath import UPath

from clearml_settings import JOB_IMAGE, ONLY_HYDRA_READER, AwsParams, SlurmParams
from meta_learn_lib.logs.storage import Amazon, Disk, R2, path_on


@dataclass
class Args:
    project: str
    name: str
    queue: str | None
    draft: bool
    image: str


@dataclass
class Archive:
    place: str
    storage_class: str


@dataclass
class Pack:
    folder: str


@dataclass
class BringBack:
    sweep: str
    into: str
    tier: str
    days: int
    every_minutes: float


store = ConfigStore.instance()
store.store(
    group="mode",
    name="pack",
    package="_global_",
    node={
        "mode": Pack(folder=MISSING),
        "slurm": SlurmParams(options="--time=06:00:00 --cpus-per-task=2 --mem=8G"),
    },
)
store.store(
    group="mode",
    name="bring_back",
    package="_global_",
    node={
        "mode": BringBack(sweep=MISSING, into=MISSING, tier="Bulk", days=2, every_minutes=15.0),
        "slurm": SlurmParams(options="--time=60:00:00 --cpus-per-task=1 --mem=4G"),
    },
)
for server, kind in {"disk": Disk, "r2": R2, "amazon": Amazon}.items():
    store.store(group="log_server", name=server, node=kind)
    store.store(group="archive_server", name=server, node=kind)
store.store(
    name="archive",
    node={
        "defaults": [
            {"mode": "???"},
            {"log_server": "disk"},
            {"archive_server": "amazon"},
            {"override hydra/job_logging": "disabled"},
            {"override hydra/hydra_logging": "disabled"},
            "_self_",
        ],
        "SCRATCH": "${oc.env:SCRATCH}",
        "args": Args(
            project="utilities",
            name="archive_sweep",
            queue=None,
            draft=False,
            image=JOB_IMAGE,
        ),
        "archive": Archive(
            place="s3://thewillyp-clearml/archive",
            storage_class="DEEP_ARCHIVE",
        ),
        "aws": AwsParams(max_hours=None),
        "hydra": {"run": {"dir": "."}, "output_subdir": None},
    },
)


def pack(folder: UPath, tar: UPath, storage_class: str) -> dict[str, int]:
    def files_now() -> dict[str, dict[str, Any]]:
        folder.fs.invalidate_cache()
        return folder.fs.find(folder.path, detail=True)

    if tar.exists():
        raise FileExistsError(f"{tar} is already there, and nothing in the archive is overwritten")
    files = files_now()
    if not files:
        raise FileNotFoundError(f"no files in {folder}")
    names = {path: UPath(path).relative_to(UPath(folder.path)).as_posix() for path in files}
    tar.parent.mkdir(parents=True, exist_ok=True)
    with (
        tar.fs.transaction,
        tar.fs.open(tar.path, "wb", StorageClass=storage_class) as target,
        tarfile.open(fileobj=target, mode="w|gz") as packed,
    ):
        for path, about in files.items():
            member = tarfile.TarInfo(f"{folder.name}/{names[path]}")
            member.size = about["size"]
            member.mtime = time.time()
            with folder.fs.open(path, "rb") as source:
                packed.addfile(member, source)
        if files_now() != files:
            raise RuntimeError(f"{folder} changed while it was packed, so a run is not done yet: nothing was saved")
    return {names[path]: about["size"] for path, about in files.items()}


def wait_for_copy(s3: S3FileSystem, tar: str, tier: str, days: int, every_minutes: float) -> None:
    bucket, key, _ = s3.split_path(tar)
    while True:
        about = s3.call_s3("head_object", Bucket=bucket, Key=key)
        match about.get("StorageClass"), about.get("Restore"):
            case ("GLACIER" | "DEEP_ARCHIVE"), None:
                s3.call_s3(
                    "restore_object",
                    Bucket=bucket,
                    Key=key,
                    RestoreRequest={"Days": days, "GlacierJobParameters": {"Tier": tier}},
                )
                print(f"asked the archive for {tar}", flush=True)
            case _, 'ongoing-request="true"':
                print(f"not ready yet, looking again in {every_minutes} minutes", flush=True)
            case _:
                return
        time.sleep(every_minutes * 60)


def unpack(tar: UPath, sweep: str, into: Path) -> Path:
    def without_its_old_time(member: tarfile.TarInfo, folder: str) -> tarfile.TarInfo:
        return tarfile.data_filter(member, folder).replace(mtime=None)

    into.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=into) as unfinished:
        with tar.open("rb") as source, tarfile.open(fileobj=source, mode="r|gz") as packed:
            packed.extractall(unfinished, filter=without_its_old_time)
        return (Path(unfinished) / sweep).rename(into / sweep)


@hydra.main(version_base=None, config_path=None, config_name="archive")
def main(config: DictConfig) -> None:
    args = config.args
    if args.queue is not None and args.draft:
        raise ValueError("queue sends the task to run, draft only makes it: give one of the two")
    if args.queue is not None or args.draft or not clearml.Task.running_locally():
        task = clearml.Task.init(
            project_name=args.project,
            task_name=args.name,
            task_type=clearml.TaskTypes.data_processing,
            auto_resource_monitoring=False,
            auto_connect_arg_parser=False,
            auto_connect_frameworks=ONLY_HYDRA_READER,
            reuse_last_task_id=False,
        )
        task.set_parameter("Hydra/SCRATCH", config.SCRATCH)
        task.connect(OmegaConf.to_container(config.slurm, resolve=True), name="slurm")
        task.connect(OmegaConf.to_container(config.aws, resolve=True), name="aws")
        task.set_base_docker(docker_cmd=args.image)
        if args.queue is not None or args.draft:
            task.execute_remotely(queue_name=args.queue, clone=False, exit_process=True)

    place = path_on(OmegaConf.to_object(config.archive_server), config.archive.place)
    match OmegaConf.to_object(config.mode):
        case Pack(folder):
            sweep = path_on(OmegaConf.to_object(config.log_server), folder)
            tar = place / f"{sweep.name}.tar.gz"
            sizes = pack(sweep, tar, config.archive.storage_class)
            (place / f"{sweep.name}.files.txt").write_text("".join(f"{size} {name}\n" for name, size in sizes.items()))
            before, after = sum(sizes.values()) / 1e9, tar.stat().st_size / 1e9
            print(f"{len(sizes)} files, {before:.2f} GB, are now one tar of {after:.2f} GB: {tar}")
            print(f"{sweep} can be deleted")
        case BringBack(sweep, into, tier, days, every_minutes):
            if (Path(into) / sweep).exists():
                raise FileExistsError(f"{into} already has a {sweep}, and it is not overwritten")
            tar = place / f"{sweep}.tar.gz"
            match tar.fs:
                case S3FileSystem() as s3:
                    wait_for_copy(s3, tar.path, tier, days, every_minutes)
            print(f"{sweep} is back in {unpack(tar, sweep, Path(into))}")


if __name__ == "__main__":
    main()
