"""A sweep written as a short text, and what turns it into a ClearML sweep.

The text says which task to copy, where to send the copies, what to make small,
and which knobs change. Example:

    base: <task id>
    project: oho
    name: my sweep
    queue: torch
    manager_queue: services
    method: grid
    objectives:
      - {title: eval_accumulated/test_loss, series: oho_sos, sign: min}
    limits: {concurrent_jobs: 100, total_jobs: 100}
    set:
      args.live_curves: false
    vary:
      oho_sos.rule.epsilon: [1e-3, 1e-2]
      sos_oho_elbo.beta: {low: 0.0, high: 1.0, step: 0.5}
    one_of:
      sgd:
        set: {sos_oho_meta.opt.opt._call: sgd}
        remove: [sos_oho_meta.opt.opt.b2]
        vary: {sos_oho_meta.opt.opt.learning_rate.value: [1e-5, 1e-4]}
      adam:
        vary: {sos_oho_meta.opt.opt.learning_rate.value: [1e-4, 1e-3]}
"""

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any
from clearml.automation import (
    DiscreteParameterRange,
    GridSearch,
    LogUniformParameterRange,
    ParameterSet,
    RandomSearch,
    UniformIntegerParameterRange,
    UniformParameterRange,
)
from clearml.automation.optimization import SearchStrategy
from clearml.automation.parameters import Parameter
from hydra import compose, initialize
from omegaconf import OmegaConf

from .knobs import trial_with_knobs


@dataclass
class Objective:
    """One curve the sweep judges a cell by: its title and series in ClearML, and `min` or `max`."""

    title: str
    series: str
    sign: str


@dataclass
class Limits:
    """How much the sweep may run. Only the first two must be given.
      concurrent_jobs           cells running at the same time
      total_jobs                cells in all
      minutes_per_job           stop a cell after this long
      minutes_in_total          stop the whole sweep after this long
      compute_minutes_in_total  stop the sweep after this much run time summed over cells
      min_steps_per_job         a cell may not be stopped before this many steps
      max_steps_per_job         stop a cell after this many steps
      keep_best                 keep only the best N cells, archive the rest
    """

    concurrent_jobs: int
    total_jobs: int
    minutes_per_job: float | None = None
    minutes_in_total: float | None = None
    compute_minutes_in_total: float | None = None
    min_steps_per_job: int | None = None
    max_steps_per_job: int | None = None
    keep_best: int | None = None


@dataclass
class Bundle:
    """Knobs that change together, as one choice of `one_of`.
      set     knobs with one value
      add     arguments the written call does not have
      remove  arguments of the written call to take out
      vary    knobs with several values, tried only inside this bundle
    """

    set: dict[str, Any] = field(default_factory=dict)
    add: dict[str, Any] = field(default_factory=dict)
    remove: list[str] = field(default_factory=list)
    vary: dict[str, Any] = field(default_factory=dict)


@dataclass
class Sweep:
    """Every word a sweep text may use. A word that is not here is refused.
      base           id of the task every cell is a copy of
      project        where the sweep task and the cells go
      name           name of the sweep task
      queue          where the cells are sent
      manager_queue  where the sweep task itself runs
      method         grid or random
      objectives     what to make small or big
      limits         how much may run
      slurm          values for the slurm section of every cell
      aws            values for the aws section of every cell
      set            knobs with the same value in every cell
      vary           knobs with several values; every combination is a cell
      one_of         bundles; each cell uses exactly one
      test           knobs set on top when the sweep is started as a test
    """

    base: str
    project: str
    name: str
    queue: str
    manager_queue: str
    method: str
    objectives: list[Objective]
    limits: Limits
    slurm: dict[str, Any] = field(default_factory=dict)
    aws: dict[str, Any] = field(default_factory=dict)
    set: dict[str, Any] = field(default_factory=dict)
    vary: dict[str, Any] = field(default_factory=dict)
    one_of: dict[str, Bundle] = field(default_factory=dict)
    test: dict[str, Any] = field(default_factory=dict)


def sweep_of(text: str) -> Sweep:
    """Read a sweep text and check it against `Sweep`: unknown words and wrong types are refused."""
    sweep = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(Sweep), OmegaConf.create(text)))
    if not isinstance(sweep, Sweep):
        raise TypeError("a sweep text must be a mapping of the Sweep fields")
    return sweep


def search_of(method: str) -> type[SearchStrategy]:
    """The ClearML search for a method word. Optuna and BOHB need their own packages and are not offered here."""
    match method:
        case "grid":
            return GridSearch
        case "random":
            return RandomSearch
        case _:
            raise ValueError(f"method must be grid or random, got {method}")


def one_or_all(words: Sequence[str]) -> str | list[str]:
    """One word as it is, several as a list: ClearML's sweep manager takes a plain word for a single objective."""
    match words:
        case [only]:
            return only
        case _:
            return list(words)


def as_typed(value: object) -> object:
    """A value the way it is typed on the command line: text gets quotes, as Hydra needs for `frozenset({"lr"})`."""
    match value:
        case str():
            escaped = value.replace("\\", "\\\\").replace("'", "\\'")
            return f"'{escaped}'"
        case _:
            return value


def values_of(name: str, written: object) -> Parameter:
    """The values of one varied knob, as ClearML wants them.
      [1e-5, 1e-4]                             those values
      {low: 0.0, high: 1.0, step: 0.5}         0.0, 0.5, 1.0
      {low: 1, high: 4, step: 1}               1, 2, 3, 4 as whole numbers
      {low: -5, high: -3, step: 1, base: 10}   1e-5, 1e-4, 1e-3
    """
    match written:
        case list():
            return DiscreteParameterRange(name, values=[as_typed(value) for value in written])
        case {"low": low, "high": high, "step": step, "base": base, **other} if not other:
            return LogUniformParameterRange(
                name,
                min_value=low,
                max_value=high,
                base=base,
                step_size=step,
                include_max_value=True,
            )
        case {"low": int() as low, "high": int() as high, "step": int() as step, **other} if not other:
            return UniformIntegerParameterRange(
                name,
                min_value=low,
                max_value=high,
                step_size=step,
                include_max_value=True,
            )
        case {"low": low, "high": high, "step": step, **other} if not other:
            return UniformParameterRange(
                name,
                min_value=low,
                max_value=high,
                step_size=step,
                include_max_value=True,
            )
        case _:
            raise ValueError(f"{name} must be a list of values or low, high, step (and base), got {written}")


def parameters_of(sweep: Sweep, test: bool) -> list[Parameter]:
    """Everything the sweep changes, as the list ClearML's sweep manager takes.
    Each knob becomes `Hydra/<knob>`, which is how ClearML hands a knob to a run:
      set     -> the knob with a list of one value
      vary    -> the knob with its values
      one_of  -> one ParameterSet; each bundle is a dict of its knobs,
                 `Hydra/+<knob>` for an added argument, `Hydra/~<knob>` for a removed one
      slurm   -> `slurm/<name>` with one value
      aws     -> `aws/<name>` with one value
    """

    def same(values: Mapping[str, object]) -> dict[str, object]:
        return {f"Hydra/{knob}": as_typed(value) for knob, value in values.items()}

    def varied(vary: Mapping[str, object]) -> dict[str, Parameter]:
        return {f"Hydra/{knob}": values_of(f"Hydra/{knob}", written) for knob, written in vary.items()}

    bundles = [
        {
            **same(bundle.set),
            **{f"Hydra/+{knob}": as_typed(value) for knob, value in bundle.add.items()},
            **{f"Hydra/~{knob}": None for knob in bundle.remove},
            **varied(bundle.vary),
        }
        for bundle in sweep.one_of.values()
    ]
    in_every_cell = {**same(sweep.set), **(same(sweep.test) if test else {})}
    return [
        *([ParameterSet(parameter_combinations=bundles)] if bundles else []),
        *varied(sweep.vary).values(),
        *(DiscreteParameterRange(name, values=[value]) for name, value in in_every_cell.items()),
        *(DiscreteParameterRange(f"slurm/{name}", values=[value]) for name, value in sweep.slurm.items()),
        *(DiscreteParameterRange(f"aws/{name}", values=[value]) for name, value in sweep.aws.items()),
    ]


def typed_knobs(stored: Mapping[str, object]) -> list[str]:
    """The `Hydra/` entries of a task or of a cell, as the knobs one would type: `a.b=1`, `+a.c=2`, `~a.d`."""
    knobs = {name.removeprefix("Hydra/"): value for name, value in stored.items() if name.startswith("Hydra/")}
    return [
        name if name.startswith("~") else f"{name}={value}"
        for name, value in knobs.items()
        if name != "_allow_omegaconf_edit_"
    ]


def checked_cells(
    configs: ModuleType,
    config_name: str,
    base: Mapping[str, object],
    hyper_parameters: Sequence[Parameter],
) -> list[dict[str, object]]:
    """Every cell of the sweep, each one built here first.
    A cell is one value for every knob. Its knobs go on top of the base task's knobs
    and the trial is built from them, so a wrong knob stops here and not on the cluster.
    """
    choices = itertools.product(*(parameter.to_list() for parameter in hyper_parameters))
    cells = [{name: value for part in parts for name, value in part.items()} for parts in choices]
    with initialize(version_base=None, config_path=None):
        for cell in cells:
            try:
                config = compose(config_name=config_name, overrides=typed_knobs({**base, **cell}))
                trial_with_knobs(configs=configs, config=config)
            except Exception as error:
                raise ValueError(f"this cell of the sweep does not build: {cell}") from error
    return cells


def described(sweep: Sweep, cells: int) -> str:
    """A few lines that say what the sweep does, printed before anything is sent."""
    lines = [
        f"{sweep.name}",
        f"  copies of task {sweep.base}, sent to queue {sweep.queue}, method {sweep.method}",
        *(f"  objective: {found.sign} of {found.title} ({found.series})" for found in sweep.objectives),
        f"  same in every cell: {len(sweep.set)} knobs",
        *(f"  varied: {knob}: {written}" for knob, written in sweep.vary.items()),
        *(f"  one of: {label}: varies {dict(bundle.vary)}" for label, bundle in sweep.one_of.items()),
        f"  total: {cells} cells",
    ]
    return "\n".join(lines)
