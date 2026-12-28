import os
import random
import string
import time
from dataclasses import dataclass
import clearml
import hydra
import jax
from omegaconf import MISSING, DictConfig, OmegaConf

from clearml_settings import JOB_IMAGE, ONLY_HYDRA_READER, AwsParams, SlurmParams
import configs
from meta_learn_lib.runner.checkpoints import ClearmlCheckpoints, FileCheckpoints, FromScratch, FromTask
from meta_learn_lib.logs.background import logging_to
from meta_learn_lib.logs.logs import ClearmlLog
from meta_learn_lib.runner.knobs import store_knobs, trial_with_knobs
from meta_learn_lib.runner.run import evaluate, run
from meta_learn_lib.runner.saved_configs import config_from_saved, record_saved_config, save_config, saved_config


@dataclass
class Args:
    cache_dir: str
    deterministic: bool
    project: str
    name: str | None
    jitter: bool
    live_curves: bool
    queue: str | None
    draft: bool
    image: str
    config_id: str | None
    config_name: str | None
    save_as: str | None
    start_from: str | None


OWN_KNOBS = {
    "args": Args(
        cache_dir=MISSING,
        deterministic=False,
        project="temp",
        name=None,
        jitter=True,
        live_curves=True,
        queue=None,
        draft=False,
        image=JOB_IMAGE,
        config_id=None,
        config_name=None,
        save_as=None,
        start_from=None,
    ),
    "slurm": SlurmParams(
        options='--time=03:00:00 --cpus-per-task=4 --mem=16G --gres=gpu:1 --comment="preemption=yes;requeue=true"',
    ),
    "aws": AwsParams(max_hours=None),
}
store_knobs(
    configs=configs,
    name="knobs",
    also=OWN_KNOBS,
    changed={},
)


@hydra.main(version_base=None, config_path=None, config_name="knobs")
def main(typed: DictConfig) -> None:
    saved = saved_config(
        project=typed.args.project,
        tag="config",
        config_id=typed.args.config_id,
        config_name=typed.args.config_name,
    )
    config = (
        typed
        if saved is None
        else config_from_saved(
            configs=configs,
            saved=saved,
            typed=typed,
            also=OWN_KNOBS,
        )
    )
    args = config.args
    # When XLA compiles for the GPU it times several algorithms and keeps the fastest, so the same seed can give
    # different numbers after a new compile. args.deterministic=true gives the same bits every time, but slower:
    # 1.4 times on OHO_RNN32, 2.6 times on OHO_SOS (L40S). When it is off, runs still repeat as long as they
    # find their compiled program in args.cache_dir.
    if args.deterministic:
        os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true"
    trial = trial_with_knobs(configs=configs, config=config)

    jax.config.update("jax_compilation_cache_dir", os.path.expanduser(args.cache_dir))
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

    if args.save_as is not None:
        version = save_config(
            config=config,
            name=args.save_as,
            project=args.project,
            tag="config",
            also=OWN_KNOBS,
        )
        print(f"Saved config {args.save_as} is {version}.")
        return
    if args.queue is not None and args.draft:
        raise ValueError("queue sends the task to run, draft only makes it: give one of the two")

    if args.jitter:
        time.sleep(random.Random().uniform(1, 60))
    new_name = "".join(random.choices(string.ascii_lowercase + string.digits, k=8))
    task = clearml.Task.init(
        project_name=args.project,
        task_name=new_name if args.name is None else args.name,
        task_type=clearml.TaskTypes.training,
        auto_resource_monitoring=False,
        auto_connect_arg_parser=False,
        auto_connect_frameworks=ONLY_HYDRA_READER,
        output_uri=True,
        reuse_last_task_id=False,
        continue_last_task=0,
    )
    task.get_logger().set_default_upload_destination(uri=task.output_uri)
    task.set_parameter("Hydra/SCRATCH", config.SCRATCH)
    task.connect(OmegaConf.to_container(config.slurm, resolve=True), name="slurm")
    task.connect(OmegaConf.to_container(config.aws, resolve=True), name="aws")
    task.set_base_docker(docker_cmd=args.image)
    if saved is not None:
        record_saved_config(
            task=task,
            saved=saved,
            config=config,
            id_knob="args.config_id",
            name_knob="args.config_name",
        )
    if args.queue is not None or args.draft:
        task.execute_remotely(queue_name=args.queue, clone=False, exit_process=True)

    match args.start_from:
        case None:
            first_start = FromScratch()
        case other_task:
            first_start = FromTask(
                task=clearml.Task.get_task(task_id=other_task),
                artifact="checkpoint",
            )
    checkpoints = ClearmlCheckpoints(
        files=FileCheckpoints(directory=os.path.join(trial.training.checkpoint_root, task.id)),
        task=task,
        artifact="checkpoint",
        first_start=first_start,
    )
    logs = (*trial.training.logs, ClearmlLog(task=task)) if args.live_curves else trial.training.logs
    print(f"Run id {task.id}.")
    settings = OmegaConf.to_yaml(config, resolve=True)
    with logging_to(logs, task.id, trial.training.log_title, settings) as logging:
        trained = run(trial.training, checkpoints, logging)
        for evaluation in trial.evaluations:
            trained, _ = evaluate(evaluation, trained, logging)


if __name__ == "__main__":
    main()
