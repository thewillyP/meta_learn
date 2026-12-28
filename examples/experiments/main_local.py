import os
import random
import string
from dataclasses import dataclass
import hydra
import jax
from omegaconf import MISSING, DictConfig, OmegaConf

import configs
from meta_learn_lib.runner.checkpoints import FileCheckpoints
from meta_learn_lib.logs.background import logging_to
from meta_learn_lib.runner.knobs import store_knobs, trial_with_knobs
from meta_learn_lib.runner.run import evaluate, run


@dataclass
class Args:
    cache_dir: str
    deterministic: bool
    run_id: str | None


store_knobs(
    configs=configs,
    name="knobs",
    also={
        "args": Args(
            cache_dir=MISSING,
            deterministic=False,
            run_id=None,
        ),
    },
    changed={},
)


@hydra.main(version_base=None, config_path=None, config_name="knobs")
def main(config: DictConfig) -> None:
    # When XLA compiles for the GPU it times several algorithms and keeps the fastest, so the same seed can give
    # different numbers after a new compile. args.deterministic=true gives the same bits every time, but slower:
    # 1.4 times on OHO_RNN32, 2.6 times on OHO_SOS (L40S). When it is off, runs still repeat as long as they
    # find their compiled program in args.cache_dir.
    if config.args.deterministic:
        os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true"
    jax.config.update("jax_compilation_cache_dir", os.path.expanduser(config.args.cache_dir))
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

    trial = trial_with_knobs(configs=configs, config=config)
    new_run_id = "".join(random.choices(string.ascii_lowercase + string.digits, k=8))
    run_id = new_run_id if config.args.run_id is None else config.args.run_id
    checkpoints = FileCheckpoints(directory=os.path.join(trial.training.checkpoint_root, run_id))
    print(f"Run id {run_id}.")
    settings = OmegaConf.to_yaml(config, resolve=True)
    with logging_to(trial.training.logs, run_id, trial.training.log_title, settings) as logging:
        trained = run(trial.training, checkpoints, logging)
        for evaluation in trial.evaluations:
            trained, _ = evaluate(evaluation, trained, logging)


if __name__ == "__main__":
    main()
