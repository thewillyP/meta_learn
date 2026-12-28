import itertools
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import clearml
import hydra
from clearml.backend_api.session.client import APIClient
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, DictConfig, OmegaConf
from upath import UPath

from clearml_settings import JOB_IMAGE, ONLY_HYDRA_READER, AwsParams, SlurmParams
from meta_learn_lib.logs.hdf5 import Curve, hdf5_curves


@dataclass
class Args:
    project: str
    name: str
    queue: str | None
    draft: bool
    image: str


@dataclass
class Upload:
    log_dir: str
    marker_dir: str
    events_per_request: int
    workers: int


@dataclass
class TaskIds:
    ids: list[str]


@dataclass
class Watch:
    every_minutes: float
    skip: list[str]


@dataclass
class IntoTask:
    file: str
    task: str


store = ConfigStore.instance()
store.store(group="mode", name="task_ids", node=TaskIds(ids=MISSING))
store.store(group="mode", name="watch", node=Watch(every_minutes=5.0, skip=[]))
store.store(group="mode", name="into_task", node=IntoTask(file=MISSING, task=MISSING))
store.store(
    name="upload",
    node={
        "defaults": [
            {"mode": "???"},
            {"override hydra/job_logging": "disabled"},
            {"override hydra/hydra_logging": "disabled"},
            "_self_",
        ],
        "SCRATCH": "${oc.env:SCRATCH}",
        "args": Args(
            project="utilities",
            name="upload_hdf5_curves",
            queue=None,
            draft=False,
            image=JOB_IMAGE,
        ),
        "upload": Upload(
            log_dir="${SCRATCH}/offline_logs",
            marker_dir="${SCRATCH}/upload_markers",
            events_per_request=60_000,
            workers=5,
        ),
        "slurm": SlurmParams(
            options="--time=06:00:00 --cpus-per-task=4 --mem=16G",
        ),
        "aws": AwsParams(max_hours=None),
        "hydra": {"run": {"dir": "."}, "output_subdir": None},
    },
)


def send_curves(
    curves: list[Curve],
    task_id: str,
    events_per_request: int,
    send: Callable[[list[dict[str, object]]], int],
) -> int:
    now = int(time.time() * 1000)
    events = (
        {
            "task": task_id,
            "type": "training_stats_scalar",
            "metric": curve.label,
            "variant": curve.series,
            "value": float(value),
            "iter": int(iteration),
            "timestamp": now,
        }
        for curve in curves
        for iteration, value in zip(curve.iterations, curve.values)
    )
    return sum(send(list(chunk)) for chunk in itertools.batched(events, events_per_request))


def upload_files(
    files: list[UPath],
    marker_dir: Path,
    events_per_request: int,
    workers: int,
    send: Callable[[list[dict[str, object]]], int],
) -> list[str]:
    def upload_one(path: UPath) -> str:
        done = marker_dir / f"{path.name}.done"
        if done.exists():
            return f"{path.name}: already uploaded"
        try:
            run_id, curves = hdf5_curves(str(path))
            sent = send_curves(
                curves=curves,
                task_id=run_id,
                events_per_request=events_per_request,
                send=send,
            )
        except Exception as error:
            return f"{path.name}: not uploaded, {type(error).__name__}: {error}"
        done.touch()
        return f"{path.name}: {sent} points to task {run_id}"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(upload_one, files))


@hydra.main(version_base=None, config_path=None, config_name="upload")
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

    client = APIClient()
    upload = config.upload
    log_dir = UPath(upload.log_dir)
    marker_dir = Path(upload.marker_dir)
    marker_dir.mkdir(parents=True, exist_ok=True)

    def send(events: list[dict[str, object]]) -> int:
        return client.events.add_batch(requests=events).added

    match OmegaConf.to_object(config.mode):
        case TaskIds(ids):
            files = [log_dir / f"metrics_{run_id}.h5" for run_id in ids]
            for path in files:
                if not path.exists():
                    print(f"{path.name}: no such file in {log_dir}")
            uploaded = upload_files(
                files=[path for path in files if path.exists()],
                marker_dir=marker_dir,
                events_per_request=upload.events_per_request,
                workers=upload.workers,
                send=send,
            )
            print("\n".join(uploaded))
        case IntoTask(file, task):
            run_id, curves = hdf5_curves(file)
            sent = send_curves(
                curves=curves,
                task_id=task,
                events_per_request=upload.events_per_request,
                send=send,
            )
            print(f"{Path(file).name}: {sent} points of run {run_id} to task {task}")
        case Watch(every_minutes, skip):
            while True:
                try:
                    found = sorted(log_dir.glob("metrics_*.h5"))
                    run_ids = {path: path.stem.removeprefix("metrics_") for path in found}
                    waiting = [
                        path
                        for path in found
                        if not (marker_dir / f"{path.name}.done").exists() and run_ids[path] not in skip
                    ]
                    statuses = {
                        path: [str(task.status) for task in client.tasks.get_all(id=[run_ids[path]])]
                        for path in waiting
                    }
                    finished = [path for path in waiting if statuses[path] == ["completed"]]
                    print(f"{len(found)} files, {len(waiting)} not uploaded, {len(finished)} of them finished")
                    uploaded = upload_files(
                        files=finished,
                        marker_dir=marker_dir,
                        events_per_request=upload.events_per_request,
                        workers=upload.workers,
                        send=send,
                    )
                    print("\n".join(uploaded))
                except Exception as error:
                    print(f"this pass failed, next one in {every_minutes} minutes: {type(error).__name__}: {error}")
                time.sleep(every_minutes * 60)


if __name__ == "__main__":
    main()
