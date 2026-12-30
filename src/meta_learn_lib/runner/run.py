import contextlib
import itertools
import zlib
from collections.abc import Callable
from dataclasses import dataclass, replace
import equinox as eqx
import grain
import jax
import jax.numpy as jnp
import numpy as np

from ..data.streams import DataStream, dataloader, uploaded
from ..environment.env import Env
from ..environment.record import fold, keep_left, names, recordwise, restrict_keys, without_keys
from ..language.build import build
from ..language.init import init_and_start
from ..language.layout import layout
from ..language.term import Term
from ..lib_types import PRNG
from ..utility.util import fold_in
from .checkpoints import Checkpoint, Checkpoints, StartingFrom, latest, save
from ..logs.lib_types import Logging, Picture, Scalars
from ..logs.logs import LogTo
from ..reports.reports import Reporter, report


@dataclass(frozen=True)
class Sampler:
    program: Term[tuple[()], tuple[()]]
    streams: tuple[DataStream, ...]
    times_per_run: int
    new_draws_each_time: bool
    reporter: Reporter


@dataclass(frozen=True)
class Experiment[Y]:
    program: Term[tuple[()], Y]
    streams: tuple[DataStream, ...]
    root: str
    steps_per_call: int
    calls: int
    global_seed: int
    parameter_seed: int
    loader_seed: int
    prefetch_buffer_size: int
    loader_workers: int
    must_stay_finite: frozenset[str]
    checkpoints_per_run: int
    checkpoint_root: str
    log_every: int
    log_title: str
    logs: tuple[LogTo, ...]
    samplers: tuple[Sampler, ...]


@dataclass(frozen=True)
class Evaluation[Y]:
    experiment: Experiment[Y]
    own: frozenset[str]


@dataclass(frozen=True)
class Trial[Y, Z]:
    training: Experiment[Y]
    evaluations: tuple[Evaluation[Z], ...]


def run[Y](experiment: Experiment[Y], checkpoints: Checkpoints, logging: Logging) -> Env:
    def looped[Z](given: Experiment[Z]) -> Term[tuple[()], Z]:
        return given.program.scan(to_scan=frozenset(layout(given.program)), length=given.steps_per_call)

    def loader_of[Z](given: Experiment[Z]) -> grain.IterDataset[dict[str, np.ndarray]]:
        return dataloader(
            layouts=layout(looped(given)),
            streams=given.streams,
            root=given.root,
            global_seed=given.global_seed,
            loader_seed=given.loader_seed,
            workers=given.loader_workers,
        )

    def one_call_of[Z](given: Experiment[Z]) -> Callable[[Env, Env, Env], tuple[Env, Env]]:
        machine = build(looped(given))

        def one_call(parameters: Env, state: Env, data: Env) -> tuple[Env, Env]:
            result = machine.step.arrow.run((recordwise().mappend(parameters, data), (state, ())))
            (next_state, _), _ = result.value
            return next_state, fold(result.log)

        return one_call

    def parameter_key(global_seed: int) -> PRNG:
        return PRNG(jax.random.key(fold_in(global_seed, zlib.crc32(b"parameters"), experiment.parameter_seed)))

    @eqx.filter_jit
    def init_and_start_without[X, Z](
        whole: Term[X, Z],
        key: PRNG,
        held_fixed: frozenset[str],
        held_state: frozenset[str],
    ) -> tuple[Env, Env]:
        parameters, state = init_and_start(whole, key)
        return without_keys(held_fixed)(parameters), without_keys(held_state)(state)

    calls = iter(loader_of(experiment))
    stream = grain.experimental.ThreadPrefetchDatasetIterator(
        calls,
        prefetch_buffer_size=experiment.prefetch_buffer_size,
    )
    whole = looped(experiment)
    start_key = parameter_key(experiment.global_seed)
    parameter_shapes, start_shapes = eqx.filter_eval_shape(init_and_start, whole, start_key)
    fresh = Checkpoint(state=Env(), loader_position=stream.get_state(), calls_done=0)
    found = latest(checkpoints, start_shapes, fresh)
    found_fixed = restrict_keys(names(parameter_shapes) - names(start_shapes))(found.state)
    found_state = restrict_keys(names(start_shapes))(found.state)
    missing_fixed, missing_state = init_and_start_without(whole, start_key, names(found_fixed), names(found_state))
    parameters = keep_left(found_fixed, missing_fixed)
    begin = replace(found, state=keep_left(found_state, missing_state))
    stream.set_state(begin.loader_position)
    calls.start_prefetch()
    if begin.calls_done > 0:
        print(f"Resumed from checkpoint at call {begin.calls_done}.")
    batches = map(uploaded, stream)
    first_data = next(batches)
    compiled: Callable[[Env, Env, Env], tuple[Env, Env]] = (
        eqx.filter_jit(one_call_of(experiment), donate="all-except-first")
        .lower(parameters, begin.state, first_data)  # pyright: ignore[reportFunctionMemberAccess]
        .compile()
    )
    training_names = names(begin.state)

    def prepared_sampler(sampler: Sampler) -> Callable[[Checkpoint], None]:
        alone = replace(
            experiment,
            program=sampler.program,
            streams=sampler.streams,
            steps_per_call=1,
            calls=1,
            loader_workers=0,
            checkpoints_per_run=0,
            samplers=(),
        )
        one_call = one_call_of(alone)
        sampler_whole = looped(alone)
        _, sampler_shapes = eqx.filter_eval_shape(init_and_start, sampler_whole, start_key)
        read_by_sampler = restrict_keys(names(sampler_shapes))

        def draws(global_seed: int) -> tuple[Env, Env, grain.IterDataset[dict[str, np.ndarray]]]:
            own_parameters, own_state = init_and_start_without(
                sampler_whole,
                parameter_key(global_seed),
                frozenset(),
                training_names,
            )
            return own_parameters, own_state, loader_of(replace(alone, global_seed=global_seed))

        def inputs(
            drawn: tuple[Env, Env, grain.IterDataset[dict[str, np.ndarray]]],
            training_state: Env,
        ) -> tuple[Env, Env, Env]:
            own_parameters, own_state, loader = drawn
            return own_parameters, keep_left(read_by_sampler(training_state), own_state), uploaded(next(iter(loader)))

        def only_logs(parameters: Env, state: Env, data: Env) -> Env:
            _, logs = one_call(parameters, state, data)
            return logs

        same_draws = draws(experiment.global_seed)
        example_parameters, example_state, example_data = inputs(same_draws, begin.state)
        compiled_sampler: Callable[[Env, Env, Env], Env] = (
            eqx.filter_jit(only_logs, donate="none").lower(example_parameters, example_state, example_data).compile()  # pyright: ignore[reportFunctionMemberAccess]
        )

        def sample(reached: Checkpoint) -> None:
            new_seed = fold_in(experiment.global_seed, zlib.crc32(b"sample"), reached.calls_done)
            drawn = draws(new_seed) if sampler.new_draws_each_time else same_draws
            sample_parameters, sample_state, sample_data = inputs(drawn, reached.state)
            logs = compiled_sampler(sample_parameters, sample_state, sample_data)
            report(sampler.reporter, logs, reached.calls_done * experiment.steps_per_call, logging)

        return sample

    def table_of(logs: Env, calls_done: int) -> Scalars:
        def series_of(name: str, logged: np.ndarray) -> dict[str, np.ndarray]:
            per_step = logged.reshape(logged.shape[0], -1).astype(np.float64)
            places = tuple(np.ndindex(logged.shape[1:]))
            return {"/".join((name, *map(str, place))): per_step[:, column] for column, place in enumerate(places)}

        def gap_without_labels(name: str, logged: jax.Array) -> np.ndarray:
            return np.where(np.asarray(logs.scalars.get(name, 1.0)) > 0, np.asarray(logged), np.nan)

        per_name = (series_of(name, gap_without_labels(name, logged)) for name, logged in logs.arrays.items())
        series = {label: column for found in per_name for label, column in found.items()}
        iterations = (calls_done - 1) * experiment.steps_per_call + 1 + np.arange(experiment.steps_per_call)
        kept = iterations % experiment.log_every == 0
        return Scalars(iterations=iterations[kept], values={label: column[kept] for label, column in series.items()})

    def spread_over_the_run(times: int) -> frozenset[int]:
        return frozenset(np.linspace(0, experiment.calls, times + 1)[1:].round().astype(int).tolist())

    checkpoint_calls = spread_over_the_run(experiment.checkpoints_per_run)
    sampler_calls = tuple(spread_over_the_run(sampler.times_per_run) for sampler in experiment.samplers)
    prepared_samplers = tuple(prepared_sampler(sampler) for sampler in experiment.samplers)
    reached = begin
    remaining = itertools.islice(itertools.chain([first_data], batches), experiment.calls - begin.calls_done)
    with contextlib.closing(stream):
        for calls_done, data in enumerate(remaining, start=begin.calls_done + 1):
            state, logs = jax.block_until_ready(compiled(parameters, reached.state, data))
            reached = Checkpoint(state=state, loader_position=stream.get_state(), calls_done=calls_done)
            logging.scalars(table_of(logs, reached.calls_done))
            if not all(bool(jnp.isfinite(logs.arrays[name]).all()) for name in experiment.must_stay_finite):
                watched = sorted(experiment.must_stay_finite)
                print(f"[abort] non-finite value in {watched} at call {reached.calls_done}; stopping.")
                break
            if reached.calls_done in checkpoint_calls:
                logging.flush()
                save(checkpoints, reached)
            for its_calls, sample in zip(sampler_calls, prepared_samplers):
                if reached.calls_done in its_calls:
                    sample(reached)
    return reached.state


def evaluate[Y](evaluation: Evaluation[Y], trained: Env, logging: Logging) -> Scalars:
    def under(prefix: str) -> Logging:
        def scalars(table: Scalars) -> None:
            logging.scalars(replace(table, values={prefix + label: column for label, column in table.values.items()}))

        def picture(image: Picture) -> None:
            logging.picture(replace(image, series=prefix + image.series))

        return Logging(scalars=scalars, picture=picture, flush=logging.flush)

    tables: list[Scalars] = []
    per_step = under("eval/")

    def keep_and_pass_on(table: Scalars) -> None:
        tables.append(table)
        per_step.scalars(table)

    experiment = evaluation.experiment
    run(
        replace(experiment, log_every=experiment.calls * experiment.steps_per_call),
        StartingFrom(state=without_keys(evaluation.own)(trained)),
        Logging(scalars=keep_and_pass_on, picture=per_step.picture, flush=logging.flush),
    )
    at_the_end = tables[-1]
    under("eval_accumulated/").scalars(at_the_end)
    return at_the_end
