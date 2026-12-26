import argparse
from pathlib import Path

import main_clearml
from clearml import Task
from clearml.automation import HyperParameterOptimizer

import configs
from clearml_settings import JOB_IMAGE
from meta_learn_lib.runner.sweeps import (
    checked_cells,
    described,
    one_or_all,
    parameters_of,
    search_of,
    sweep_of,
)


def main(sweep_file: str, check_only: bool, test: bool) -> None:
    if Task.running_locally():
        text = Path(sweep_file).read_text()
        sweep = sweep_of(text)
        cells = checked_cells(
            configs=configs,
            config_name="knobs",
            base=Task.get_task(task_id=sweep.base).get_parameters(backwards_compatibility=False),
            hyper_parameters=parameters_of(sweep=sweep, test=test),
        )
        print(described(sweep=sweep, cells=len(cells)))
        print(f"All {len(cells)} cells build.")
        if check_only:
            return
        manager = Task.init(
            project_name=sweep.project,
            task_name=f"{sweep.name} (test)" if test else sweep.name,
            task_type=Task.TaskTypes.optimizer,
        )
        manager.set_configuration_object(name="sweep", config_text=text, config_type="yaml")
        manager.set_base_docker(docker_cmd=JOB_IMAGE)
        manager.execute_remotely(queue_name=sweep.manager_queue, clone=False, exit_process=True)

    manager = Task.init(task_type=Task.TaskTypes.optimizer)
    sweep = sweep_of(manager.get_configuration_object(name="sweep"))
    optimizer = HyperParameterOptimizer(
        base_task_id=sweep.base,
        hyper_parameters=parameters_of(sweep=sweep, test=test),
        objective_metric_title=one_or_all([found.title for found in sweep.objectives]),
        objective_metric_series=one_or_all([found.series for found in sweep.objectives]),
        objective_metric_sign=one_or_all([found.sign for found in sweep.objectives]),
        optimizer_class=search_of(sweep.method),
        execution_queue=sweep.queue,
        spawn_project=sweep.project,
        max_number_of_concurrent_tasks=1 if test else sweep.limits.concurrent_jobs,
        total_max_jobs=1 if test else sweep.limits.total_jobs,
        time_limit_per_job=sweep.limits.minutes_per_job,
        optimization_time_limit=sweep.limits.minutes_in_total,
        compute_time_limit=sweep.limits.compute_minutes_in_total,
        min_iteration_per_job=sweep.limits.min_steps_per_job,
        max_iteration_per_job=sweep.limits.max_steps_per_job,
        save_top_k_tasks_only=sweep.limits.keep_best,
    )
    optimizer.start()
    optimizer.wait()
    optimizer.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep_file", help="A yaml text that says what the sweep changes")
    parser.add_argument("--check-only", action="store_true", help="Build every cell here and send nothing")
    parser.add_argument("--test", action="store_true", help="One cell, with the values under test: on top")
    args = parser.parse_args()
    main(
        sweep_file=args.sweep_file,
        check_only=args.check_only,
        test=args.test,
    )
