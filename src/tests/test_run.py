import gc
import math
import threading
import tracemalloc
from collections.abc import Mapping
from dataclasses import replace
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from pyrsistent import pmap

from meta_learn_lib.blocks.classifiers import classifier, log_accuracy
from meta_learn_lib.blocks.evaluations import WholeSet, evaluated_once
from meta_learn_lib.blocks.labels import Integers
from meta_learn_lib.blocks.names import PASS_OWN
from meta_learn_lib.blocks.readouts import linear_readout
from meta_learn_lib.blocks.rnn import RNN_LAYER_CARRIED, rnn_layer
from meta_learn_lib.blocks.setups import held_out_pass, windowed_loss
from meta_learn_lib.choices.initializers import Constant
from meta_learn_lib.choices.starters import Fresh
from meta_learn_lib.data.datasets import ArrayFiles
from meta_learn_lib.data.pools import ExamplesWhenNeeded, Given
from meta_learn_lib.data.streams import DataStream, FromRun, uploaded
from meta_learn_lib.environment.env import Env
from meta_learn_lib.environment.record import keep_left, names, restrict_keys
from meta_learn_lib.environment.reset_schedule import Always
from meta_learn_lib.environment.shared_gradient import SummedInside
from meta_learn_lib.library.optimizers import sgd
from meta_learn_lib.lib_types import BIAS, PRNG, SCALAR
from meta_learn_lib.library.layers import gaussian_sample, source, weighted
from meta_learn_lib.library.losses import masked_mean
from meta_learn_lib.library.wiring import copy, drop, last, log
from meta_learn_lib.logs.lib_types import Logging, Picture
from meta_learn_lib.reports.reports import PlotReporter
from meta_learn_lib.runner.checkpoints import (
    Checkpoint,
    Checkpoints,
    FileCheckpoints,
    NoCheckpoints,
    keys_to_data,
    latest,
    save,
)
from meta_learn_lib.runner.run import Evaluation, Experiment, Sampler, evaluate, run

from .small_programs import (
    BATCH,
    CARRIED,
    CLASSES,
    HIDDEN,
    INPUTS,
    PER_EXAMPLE,
    TIME,
    WEIGHTS,
    batched_rnn_loss,
    one_training_step,
    rnn_cell,
    started,
)

EXAMPLES = 30
numbers = np.random.default_rng(0)
examples = Given(
    {
        "x": numbers.normal(size=(EXAMPLES, TIME, INPUTS)),
        "y": numbers.integers(0, CLASSES, size=EXAMPLES),
    }
)
training_examples = DataStream(
    pool=examples,
    prefix="",
    shuffle=True,
    padding={"x": 0.0, "y": -1.0},
    picking=(),
    seed=FromRun(),
)
loss = batched_rnn_loss(rnn_cell, SummedInside()) >> log("loss")
experiment = Experiment(
    program=one_training_step(
        loss,
        sgd(
            trained=(WEIGHTS, Fresh()),
            learning_rate=("lr", Constant(0.3)),
            weight_decay=("wd", Constant(0.01)),
            momentum=("mom", Constant(0.9)),
            optstate="opt",
        ),
    ).reset(to_reset=CARRIED, prng="resets", schedule=Always()),
    streams=(training_examples,),
    root=".",
    steps_per_call=4,
    calls=6,
    global_seed=0,
    parameter_seed=0,
    loader_seed=0,
    prefetch_buffer_size=2,
    loader_workers=0,
    must_stay_finite=frozenset({"loss"}),
    checkpoints_per_run=0,
    checkpoint_root="",
    log_every=1,
    log_title="",
    logs=(),
    samplers=(),
)
state_sampler = Sampler(
    program=held_out_pass(
        body=rnn_cell.scan(to_scan=frozenset({"x"}), length=TIME) >> log("states") >> drop(),
        trained=(WEIGHTS, Fresh()),
        to_reset=CARRIED,
        prng="resets",
        own=frozenset({"x", "h", "resets", "states"}),
        prefix="sample_",
    ),
    streams=(replace(training_examples, pool=Given({"x": examples.arrays["x"]}), prefix="sample_"),),
    times_per_run=3,
    new_draws_each_time=True,
    reporter=PlotReporter(
        title="states",
        log="sample_states",
        x_label="time",
        y_label="state",
        line_names=tuple(str(unit) for unit in range(HIDDEN)),
    ),
)


def weight_arrays_alive() -> int:
    gc.collect()
    return sum(array.shape == (HIDDEN, HIDDEN) for array in jax.live_arrays())


def trained[Y](given: Experiment[Y], checkpoints: Checkpoints) -> tuple[Env, list[Picture], list[int]]:
    alive_before = weight_arrays_alive()
    pictures: list[Picture] = []
    alive: list[int] = []
    final = run(
        given,
        checkpoints,
        Logging(
            scalars=lambda table: alive.append(weight_arrays_alive() - alive_before),
            picture=pictures.append,
            flush=lambda: None,
        ),
    )
    return jax.tree.map(np.asarray, eqx.filter(keys_to_data(final), eqx.is_array)), pictures, alive


def test_a_run_that_stops_and_resumes_ends_where_a_straight_run_ends(tmp_path):
    straight, _, _ = trained(experiment, NoCheckpoints())
    files = FileCheckpoints(directory=str(tmp_path))
    halfway, _, first_calls = trained(replace(experiment, calls=3, checkpoints_per_run=1), files)
    resumed, _, last_calls = trained(experiment, files)
    assert (len(first_calls), len(last_calls)) == (3, 3)
    assert eqx.tree_equal(straight, resumed)
    assert not eqx.tree_equal(straight, halfway)


def test_a_checkpoint_in_a_far_place_comes_back_whole():
    def started() -> Env:
        return Env(arrays=pmap({"w": jnp.arange(6.0).reshape(2, 3)}), prngs=pmap({"key": PRNG(jax.random.key(7))}))

    place = FileCheckpoints(directory="memory://bucket/checkpoints/run")
    fresh = Checkpoint(state=started(), loader_position={}, calls_done=0)
    assert latest(place, eqx.filter_eval_shape(started), fresh) is fresh
    save(place, Checkpoint(state=started(), loader_position={"next": 5}, calls_done=3))
    back = latest(place, eqx.filter_eval_shape(started), fresh)
    assert eqx.tree_equal(keys_to_data(back.state), keys_to_data(started()))
    assert (back.loader_position, back.calls_done) == ({"next": 5}, 3)


def test_a_sampler_neither_changes_training_nor_holds_weights_of_its_own():
    alone, _, alive_alone = trained(experiment, NoCheckpoints())
    with_sampler, pictures, alive_with_sampler = trained(
        replace(experiment, samplers=(state_sampler,)),
        NoCheckpoints(),
    )
    assert len(pictures) == 3
    assert eqx.tree_equal(alone, with_sampler)
    assert alive_with_sampler == alive_alone
    assert set(alive_alone) == {1}


def test_an_evaluation_holds_no_weights_of_its_own():
    quiet = Logging(scalars=lambda table: None, picture=lambda picture: None, flush=lambda: None)
    evaluations = evaluated_once(
        training=experiment,
        example=classifier(
            features=rnn_cell.scan(to_scan=frozenset({"x"}), length=TIME) >> last(),
            readout=linear_readout(n_in=HIDDEN, classes=CLASSES),
            target="y",
            label_mask=-1.0,
            labels=Integers(),
        ),
        mapped=PER_EXAMPLE,
        batch=BATCH,
        reduce=log_accuracy() >> masked_mean(),
        to_reset=CARRIED,
        own=PER_EXAMPLE | PASS_OWN,
        sets=(
            WholeSet(stream=replace(training_examples, prefix="val_"), size=EXAMPLES),
            WholeSet(stream=replace(training_examples, prefix="test_"), size=EXAMPLES),
        ),
    )
    final = run(experiment, NoCheckpoints(), quiet)
    alive_before = weight_arrays_alive()
    alive: list[int] = []
    counting = replace(quiet, scalars=lambda table: alive.append(weight_arrays_alive()))
    for evaluation in evaluations:
        evaluate(evaluation, final, counting)
    assert alive_before > 0
    assert set(alive) == {alive_before}


def test_pictures_are_spread_over_the_run_and_the_last_comes_at_the_end():
    calls_with_a_picture = {0: [], 1: [6], 2: [3, 6], 4: [2, 3, 4, 6], 50: [1, 2, 3, 4, 5, 6]}
    samplers = tuple(
        replace(
            state_sampler,
            times_per_run=times,
            reporter=replace(state_sampler.reporter, title=str(times)),
        )
        for times in calls_with_a_picture
    )
    _, pictures, _ = trained(replace(experiment, samplers=samplers), NoCheckpoints())
    for times, calls in calls_with_a_picture.items():
        steps = [picture.iteration for picture in pictures if picture.title == str(times)]
        assert steps == [call * experiment.steps_per_call for call in calls]


def test_only_the_thread_that_trains_uploads_the_data(monkeypatch):
    here = threading.current_thread()
    uploads = []

    def watched(arrays: dict[str, np.ndarray]) -> Env:
        assert all(isinstance(array, np.ndarray) for array in arrays.values())
        uploads.append(threading.current_thread())
        return uploaded(arrays)

    monkeypatch.setattr("meta_learn_lib.runner.run.uploaded", watched)
    trained(experiment, NoCheckpoints())
    assert uploads == [here] * experiment.calls


def test_a_program_that_logs_nothing_still_runs():
    silent = one_training_step(
        batched_rnn_loss(rnn_cell, SummedInside()),
        sgd(
            trained=(WEIGHTS, Fresh()),
            learning_rate=("lr", Constant(0.3)),
            weight_decay=("wd", Constant(0.01)),
            momentum=("mom", Constant(0.9)),
            optstate="opt",
        ),
    ).reset(to_reset=CARRIED, prng="resets", schedule=Always())
    with_logs, _, _ = trained(experiment, NoCheckpoints())
    without_logs, _, calls = trained(
        replace(experiment, program=silent, must_stay_finite=frozenset()),
        NoCheckpoints(),
    )
    assert len(calls) == experiment.calls
    assert eqx.tree_equal(with_logs, without_logs)


def test_the_final_evaluation_does_not_depend_on_how_often_training_logs():
    def final_loss(log_every: int) -> np.ndarray:
        given = replace(experiment, calls=1, log_every=log_every)
        quiet = Logging(scalars=lambda table: None, picture=lambda picture: None, flush=lambda: None)
        final = evaluate(
            Evaluation(experiment=given, own=frozenset()),
            run(given, NoCheckpoints(), quiet),
            quiet,
        )
        return final.values["loss"]

    assert np.isfinite(final_loss(1)).all()
    assert np.array_equal(final_loss(1), final_loss(10))


def test_final_evaluations_read_a_big_file_batch_by_batch_and_are_exact(tmp_path):
    pixels, batch, last_batch = 1_000, 1_000, 50
    labels = np.concatenate([np.zeros(25 * batch, int), np.ones(last_batch, int)])
    images = np.lib.format.open_memmap(
        tmp_path / "x.npy",
        mode="w+",
        dtype=np.float32,
        shape=(len(labels), pixels),
    )
    images.flush()
    file_size = images.nbytes
    del images
    np.save(tmp_path / "y.npy", labels)
    first = DataStream(
        pool=ExamplesWhenNeeded(dataset=ArrayFiles(files=("x.npy", "y.npy")), names=("x", "y")),
        prefix="val_",
        shuffle=False,
        padding={"x": 0.0, "y": -1.0},
        picking=(),
        seed=FromRun(),
    )
    evaluations = evaluated_once(
        training=replace(experiment, root=str(tmp_path)),
        example=classifier(
            features=source("x", (pixels,)),
            readout=linear_readout(n_in=pixels, classes=CLASSES),
            target="y",
            label_mask=-1.0,
            labels=Integers(),
        ),
        mapped=frozenset({"x", "y"}),
        batch=batch,
        reduce=log_accuracy() >> masked_mean(),
        to_reset=frozenset(),
        own=frozenset({"x", "y"}) | PASS_OWN,
        sets=(
            WholeSet(stream=first, size=len(labels)),
            WholeSet(stream=replace(first, prefix="test_"), size=len(labels)),
        ),
    )
    logits = np.array([2.0, 0.0, 0.0])
    losses = np.log(np.exp(logits).sum()) - logits[labels]
    weights = Env(biases=pmap({"c": BIAS(jnp.asarray(logits))}))
    quiet = Logging(scalars=lambda table: None, picture=lambda picture: None, flush=lambda: None)
    for evaluation, prefix in zip(evaluations, ("val_", "test_"), strict=True):
        tracemalloc.start()
        final = evaluate(evaluation, weights, quiet)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert np.allclose(final.values[prefix + "loss"], losses.mean(), rtol=1e-12)
        assert np.allclose(final.values[prefix + "accuracy"], np.mean(labels == 0), rtol=1e-12)
        assert peak < file_size / 3


def test_an_evaluation_reads_one_long_stream_window_by_window_and_keeps_its_memory(tmp_path):
    inputs, window, last_window = 1_000, 1_000, 50
    steps = 25 * window + last_window
    rng = np.random.default_rng(0)
    long = np.lib.format.open_memmap(
        tmp_path / "x.npy",
        mode="w+",
        dtype=np.float32,
        shape=(1, steps, inputs),
    )
    long[0, :, 0] = rng.normal(size=steps)
    long.flush()
    file_size = long.nbytes
    del long
    np.save(tmp_path / "y.npy", rng.integers(0, CLASSES, size=(1, steps)))

    def evaluation(length: int) -> Evaluation[jax.Array]:
        (found,) = evaluated_once(
            training=replace(experiment, root=str(tmp_path)),
            example=classifier(
                features=source("x", (inputs,)) >> rnn_layer(n_in=inputs, hidden=HIDDEN),
                readout=linear_readout(n_in=HIDDEN, classes=CLASSES),
                target="y",
                label_mask=-1.0,
                labels=Integers(),
            ).scan(
                to_scan=frozenset({"x", "y"}),
                length=length,
            ),
            mapped=RNN_LAYER_CARRIED | {"x", "y"},
            batch=1,
            reduce=log_accuracy() >> masked_mean(),
            to_reset=frozenset(),
            own=RNN_LAYER_CARRIED | {"x", "y"} | PASS_OWN,
            sets=(
                WholeSet(
                    stream=DataStream(
                        pool=ExamplesWhenNeeded(dataset=ArrayFiles(files=("x.npy", "y.npy")), names=("x", "y")),
                        prefix="train_",
                        shuffle=False,
                        padding={"x": 0.0, "y": -1.0},
                        picking=(),
                        seed=FromRun(),
                    ),
                    size=math.ceil(steps / length),
                ),
            ),
        )
        return found

    quiet = Logging(scalars=lambda table: None, picture=lambda picture: None, flush=lambda: None)
    _, start = started(evaluation(window).experiment.program)
    memory_left_by_training = jax.tree.map(lambda h: h + 1.0, restrict_keys(frozenset({"train_h"}))(start))
    at_once = evaluate(evaluation(steps), Env(), quiet).values
    tracemalloc.start()
    in_windows = evaluate(evaluation(window), memory_left_by_training, quiet).values
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert names(memory_left_by_training) == {"train_h"}
    assert np.allclose(in_windows["train_loss"], at_once["train_loss"], rtol=1e-12)
    assert np.allclose(in_windows["train_accuracy"], at_once["train_accuracy"], rtol=1e-12)
    assert peak < file_size / 3


def test_an_evaluation_reads_learned_numbers_by_name_and_keeps_its_own():
    quiet = Logging(scalars=lambda table: None, picture=lambda picture: None, flush=lambda: None)
    without_beta = frozenset({"x", "y", "noise"}) | PASS_OWN
    training_batch, evaluation_batch = 4, 10

    def evaluation(batch: int, own: frozenset[str]) -> Evaluation[jax.Array]:
        (found,) = evaluated_once(
            training=experiment,
            example=classifier(
                features=source("x", (INPUTS,)) >> copy() >> gaussian_sample("noise"),
                readout=linear_readout(n_in=INPUTS, classes=CLASSES),
                target="y",
                label_mask=-1.0,
                labels=Integers(),
            ),
            mapped=frozenset({"x", "y", "noise"}),
            batch=batch,
            reduce=log_accuracy() >> masked_mean() >> weighted(("beta", Constant(1.0))),
            to_reset=frozenset(),
            own=own,
            sets=(
                WholeSet(
                    stream=replace(
                        training_examples,
                        pool=Given({"x": examples.arrays["x"][:, 0], "y": examples.arrays["y"]}),
                        prefix="train_",
                        shuffle=False,
                    ),
                    size=EXAMPLES,
                ),
            ),
        )
        return found

    learned, left_over = started(evaluation(training_batch, without_beta).experiment.program)

    def loss_with(beta: float, own: frozenset[str]) -> np.ndarray:
        trained_state = keep_left(Env.scalars["beta"].set(learned, SCALAR(jnp.asarray(beta))), left_over)
        return evaluate(evaluation(evaluation_batch, own), trained_state, quiet).values["train_loss"]

    assert np.allclose(loss_with(3.0, without_beta), 3.0 * loss_with(1.0, without_beta), rtol=1e-12)
    assert np.array_equal(loss_with(3.0, without_beta | {"beta"}), loss_with(1.0, without_beta))


def logged_with(changed: dict[str, np.ndarray]) -> list[Mapping[str, np.ndarray]]:
    labeled_loss = windowed_loss(
        losses=classifier(
            features=rnn_cell.scan(to_scan=frozenset({"x"}), length=TIME) >> last(),
            readout=linear_readout(n_in=HIDDEN, classes=CLASSES),
            target="y",
            label_mask=-1.0,
            labels=Integers(),
        ).batch(to_map=PER_EXAMPLE, size=BATCH, shared_gradient=SummedInside())
        >> log_accuracy(),
    )
    program = one_training_step(
        labeled_loss,
        sgd(
            trained=(WEIGHTS, Fresh()),
            learning_rate=("lr", Constant(0.3)),
            weight_decay=("wd", Constant(0.01)),
            momentum=("mom", Constant(0.9)),
            optstate="opt",
        ),
    ).reset(to_reset=CARRIED, prng="resets", schedule=Always())
    in_order = replace(training_examples, pool=Given({**examples.arrays, **changed}), shuffle=False)
    logged: list[Mapping[str, np.ndarray]] = []
    run(
        replace(experiment, program=program, streams=(in_order,)),
        NoCheckpoints(),
        Logging(
            scalars=lambda table: logged.append(table.values),
            picture=lambda picture: None,
            flush=lambda: None,
        ),
    )
    return logged


def test_a_loss_that_breaks_in_the_middle_of_a_call_stops_the_run_at_that_call():
    third_batch_broken = np.array(examples.arrays["x"])
    third_batch_broken[2 * BATCH : 3 * BATCH] = np.nan
    logged = logged_with({"x": third_batch_broken})
    assert len(logged) == 1
    assert np.isfinite(logged[0]["loss"]).tolist() == [True, True, False, False]


def test_a_step_without_labels_leaves_a_gap_and_the_run_goes_on():
    third_batch_unlabeled = np.array(examples.arrays["y"])
    third_batch_unlabeled[2 * BATCH : 3 * BATCH] = -1
    logged = logged_with({"y": third_batch_unlabeled})
    assert len(logged) == experiment.calls
    assert np.isfinite(logged[0]["loss"]).tolist() == [True, True, False, True]
    assert np.isfinite(logged[0]["accuracy"]).tolist() == [True, True, False, True]
