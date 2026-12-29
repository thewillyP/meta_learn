from collections.abc import Callable
from dataclasses import replace
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from meta_learn_lib.choices.initializers import Constant, Normal
from meta_learn_lib.choices.starters import Centered, Fresh, Start, Stored
from meta_learn_lib.data.pools import AnyRows, Given, Listed, Split
from meta_learn_lib.data.streams import DataStream, FromRun, Shared, dataloader
from meta_learn_lib.environment.env import Env
from meta_learn_lib.environment.optimizer import Optimizer
from meta_learn_lib.environment.record import names, recordwise
from meta_learn_lib.environment.reset_schedule import Always
from meta_learn_lib.environment.shared_gradient import SummedInside
from meta_learn_lib.language.build import build
from meta_learn_lib.language.layout import layout
from meta_learn_lib.language.term import Term
from meta_learn_lib.library.learning_rules import rtrl
from meta_learn_lib.library.optimizers import first_order, sgd
from meta_learn_lib.library.wiring import log, seed, total
from meta_learn_lib.logs.lib_types import Logging
from meta_learn_lib.runner.checkpoints import StartingFrom
from meta_learn_lib.runner.run import run

from .by_hand import Weights, validation_loss_after_sgd, weights_of
from .small_programs import (
    BATCH,
    CARRIED,
    CLASSES,
    INPUTS,
    TIME,
    WEIGHTS,
    batched_rnn_loss,
    one_training_step,
    random_batches,
    rnn_cell,
    started,
    train_then_validate,
    value_and_gradient,
)
from .test_run import experiment

type ThroughGradient = Callable[[Weights, jax.Array], tuple[Weights, jax.Array]]

OUTER_STEPS, TASKS, INNER_STEPS = 2, 3, 4
INNER_RATE, OUTER_RATE = 0.3, 0.1
TASK_DATA = frozenset({"train_x", "train_y", "val_x", "val_y"})
NUMBER_OF_WEIGHTS = 43

loss = batched_rnn_loss(rnn_cell, SummedInside())


def learner(start: Start, rate: tuple[str, float], prefix: str) -> Optimizer:
    name, value = rate
    return sgd(
        trained=(WEIGHTS, start),
        learning_rate=(name, Constant(value)),
        weight_decay=(f"{prefix}wd", Constant(0.0)),
        momentum=(f"{prefix}mom", Constant(0.0)),
        optstate=f"{prefix}opt",
    )


def inner_step(start: Start) -> Term[tuple[()], tuple[()]]:
    return one_training_step(loss, learner(start=start, rate=("lr", INNER_RATE), prefix=""))


def with_rtrl(step: Term[tuple[()], tuple[()]], targets: frozenset[str]) -> Term[tuple[()], tuple[()]]:
    return step.gradient(rtrl(targets=targets, states=WEIGHTS, influence="influence_of_start"))


def loss_over_tasks(step: Term[tuple[()], tuple[()]], tasks: int) -> Term[tuple[()], jax.Array]:
    one_task = train_then_validate(step=step, steps=INNER_STEPS, validation=loss).reset(
        to_reset=WEIGHTS | {"opt", "influence_of_start"},
        prng="task_resets",
        schedule=Always(),
    )
    return one_task.per_task().batch(to_map=TASK_DATA, size=tasks, shared_gradient=SummedInside()) >> total()


def maml(step: Term[tuple[()], tuple[()]], tasks: int) -> Term[tuple[()], tuple[()]]:
    outer_learner = learner(start=Fresh(), rate=("outer_lr", OUTER_RATE), prefix="outer_")
    return (loss_over_tasks(step, tasks) >> log("meta_loss") >> seed()).learn(outer_learner)


def keep(gradient: Weights, average: jax.Array) -> tuple[Weights, jax.Array]:
    return gradient, average


def stop(gradient: Weights, average: jax.Array) -> tuple[Weights, jax.Array]:
    return jax.lax.stop_gradient(gradient), average


def loss_over_tasks_by_hand(
    weights: Weights,
    inner_rate: jax.Array,
    data: dict[str, jax.Array],
    through_gradient: ThroughGradient,
) -> jax.Array:
    losses = [
        validation_loss_after_sgd(
            inner_rate,
            jnp.asarray(0.0),
            weights,
            through_gradient,
            jnp.asarray(0.0),
            (train_x, train_y),
            (val_x, val_y),
        )
        for train_x, train_y, val_x, val_y in zip(data["train_x"], data["train_y"], data["val_x"], data["val_y"])
    ]
    return jnp.sum(jnp.stack(losses))


def maml_by_hand(weights: Weights, outer_steps: list[dict[str, jax.Array]], through_gradient: ThroughGradient) -> Weights:
    for data in outer_steps:
        gradient = jax.grad(loss_over_tasks_by_hand)(weights, jnp.asarray(INNER_RATE), data, through_gradient)
        weights = {name: w - OUTER_RATE * gradient[name] for name, w in weights.items()}
    return weights


def task_batches(leading: tuple[int, ...]) -> Env:
    return recordwise().mappend(
        random_batches(name="train_", leading=(*leading, TASKS, INNER_STEPS), number=1),
        random_batches(name="val_", leading=(*leading, TASKS), number=2),
    )


@pytest.mark.parametrize("through_inner_steps", ["backpropagation", "rtrl"])
def test_maml_moves_the_start_weights_by_the_gradient_through_the_inner_steps(through_inner_steps: str):
    step = inner_step(Stored())
    match through_inner_steps:
        case "rtrl":
            step = with_rtrl(step, targets=WEIGHTS)
    program = maml(step, TASKS).scan(to_scan=TASK_DATA, length=OUTER_STEPS)
    parameters, state = started(program)
    data = task_batches(leading=(OUTER_STEPS,))
    everything = recordwise().mappend(parameters, data)
    (after, _), _ = eqx.filter_jit(build(program).step.arrow.run)((everything, (state, ()))).value
    outer_steps: list[dict[str, jax.Array]] = [
        {name: array[number] for name, array in data.data.items()} for number in range(OUTER_STEPS)
    ]
    true = maml_by_hand(weights_of(state), outer_steps, keep)
    first_order = maml_by_hand(weights_of(state), outer_steps, stop)
    for name, found in weights_of(after).items():
        assert jnp.allclose(found, true[name], rtol=0, atol=1e-12)
        assert jnp.max(jnp.abs(true[name] - first_order[name])) > 1e-4
        assert jnp.max(jnp.abs(true[name] - weights_of(state)[name])) > 1e-3


def first_order_step() -> Term[tuple[()], tuple[()]]:
    return one_training_step(loss, first_order(learner(start=Stored(), rate=("lr", INNER_RATE), prefix="")))


@pytest.mark.parametrize("through_inner_steps", ["backpropagation", "rtrl"])
def test_first_order_maml_takes_the_validation_gradient_at_the_adapted_weights(through_inner_steps: str):
    step = first_order_step()
    match through_inner_steps:
        case "rtrl":
            step = with_rtrl(step, targets=WEIGHTS)
    program = loss_over_tasks(step, TASKS)
    parameters, state = started(program)
    data = task_batches(leading=())
    value, gradient = value_and_gradient(program, parameters, state, data)

    def by_hand(through_gradient: ThroughGradient) -> tuple[jax.Array, Weights]:
        return jax.value_and_grad(loss_over_tasks_by_hand)(
            weights_of(parameters), jnp.asarray(INNER_RATE), dict(data.data), through_gradient
        )

    true_value, first = by_hand(stop)
    _, second = by_hand(keep)
    assert jnp.allclose(value, true_value, rtol=1e-12)
    for name, found in weights_of(gradient).items():
        assert jnp.allclose(found, first[name], rtol=0, atol=1e-12)
        assert jnp.max(jnp.abs(first[name] - second[name])) > 1e-3


def test_the_influence_of_first_order_maml_stays_the_identity_and_the_one_of_maml_does_not():
    def influence_after(step: Term[tuple[()], tuple[()]]) -> jax.Array:
        fresh_examples = with_rtrl(step, targets=WEIGHTS).reset(to_reset=CARRIED, prng="resets", schedule=Always())
        program = fresh_examples.scan(to_scan=frozenset({"x", "y"}), length=INNER_STEPS)
        parameters, state = started(program)
        everything = recordwise().mappend(parameters, random_batches(name="", leading=(INNER_STEPS,), number=1))
        (after, _), _ = eqx.filter_jit(build(program).step.arrow.run)((everything, (state, ()))).value
        return after.influences["influence_of_start"]

    identity = jnp.eye(NUMBER_OF_WEIGHTS)
    assert jnp.allclose(influence_after(first_order_step()), identity, rtol=0, atol=1e-12)
    assert jnp.max(jnp.abs(influence_after(inner_step(Stored())) - identity)) > 1e-2


def test_all_tasks_share_one_set_of_start_weights():
    def kept_between_outer_steps(tasks: int) -> tuple[Env, Env]:
        return started(maml(with_rtrl(inner_step(Stored()), targets=WEIGHTS), tasks))

    parameters, state = kept_between_outer_steps(TASKS)
    _, state_with_more_tasks = kept_between_outer_steps(2 * TASKS)
    assert not names(parameters) & WEIGHTS
    assert names(state) == WEIGHTS | {"outer_opt", "task_resets", "train_resets", "val_resets"}
    assert eqx.tree_equal(weights_of(state), weights_of(state_with_more_tasks))
    assert sum(w.size for w in weights_of(state).values()) == NUMBER_OF_WEIGHTS


@pytest.mark.parametrize("start", [Stored(), Centered(noise=Normal(0.1))], ids=["stored", "stored plus noise"])
def test_rtrl_over_the_inner_steps_starts_from_the_identity(start: Start):
    _, state = started(with_rtrl(inner_step(start), targets=WEIGHTS | {"lr"}))
    from_start_weights, from_learning_rate = jnp.eye(NUMBER_OF_WEIGHTS), jnp.zeros((NUMBER_OF_WEIGHTS, 1))
    expected = jnp.concatenate([from_start_weights, from_learning_rate], axis=1)
    assert jnp.array_equal(state.influences["influence_of_start"], expected)


def test_rtrl_starts_from_zeros_when_the_start_weights_are_not_learned():
    _, state = started(with_rtrl(inner_step(Fresh()), targets=frozenset({"lr", "wd"})))
    assert jnp.array_equal(state.influences["influence_of_start"], jnp.zeros((NUMBER_OF_WEIGHTS, 2)))


def test_rtrl_gives_the_gradient_of_the_start_weights_and_of_the_inner_learning_rate_together():
    program = loss_over_tasks(with_rtrl(inner_step(Stored()), targets=WEIGHTS | {"lr"}), TASKS)
    parameters, state = started(program)
    data = task_batches(leading=())
    value, gradient = value_and_gradient(program, parameters, state, data)
    true_value, (true_weights, true_rate) = jax.value_and_grad(loss_over_tasks_by_hand, argnums=(0, 1))(
        weights_of(parameters), jnp.asarray(INNER_RATE), dict(data.data), keep
    )
    assert jnp.allclose(value, true_value, rtol=1e-12)
    assert jnp.abs(true_rate) > 1e-3
    assert jnp.allclose(gradient.scalars["lr"], true_rate, rtol=1e-10)
    for name, found in weights_of(gradient).items():
        assert jnp.allclose(found, true_weights[name], rtol=0, atol=1e-12)


def test_the_outer_learner_has_nothing_to_train_when_every_task_starts_from_new_weights():
    _, state = started(maml(inner_step(Fresh()), TASKS))
    assert not names(state) & WEIGHTS


def test_maml_through_the_loader_and_the_runner_equals_one_step_by_hand():
    numbers = np.random.default_rng(0)
    training_examples, validation_examples = INNER_STEPS * BATCH, BATCH

    def one_task() -> Given:
        count = training_examples + validation_examples
        return Given(
            {
                "x": numbers.normal(size=(count, TIME, INPUTS)),
                "y": numbers.integers(0, CLASSES, size=count),
            }
        )

    tasks = DataStream(
        pool=Split(
            of=Listed(members=tuple(one_task() for _ in range(2 * TASKS))),
            parts={"train_": training_examples, "val_": validation_examples},
            cut=AnyRows(),
            seed=0,
        ),
        prefix="",
        shuffle=True,
        padding={"x": 0.0, "y": -1.0},
        picking=(Shared(stay=1),),
        seed=FromRun(),
    )
    program = maml(inner_step(Stored()), TASKS)
    given = replace(
        experiment,
        program=program,
        streams=(tasks,),
        steps_per_call=1,
        calls=1,
        must_stay_finite=frozenset({"meta_loss"}),
    )
    calls = dataloader(
        layouts=layout(program.scan(to_scan=TASK_DATA, length=1)),
        streams=given.streams,
        root=given.root,
        global_seed=given.global_seed,
        loader_seed=given.loader_seed,
        workers=given.loader_workers,
    )
    first_call = {name: jnp.asarray(array[0]) for name, array in next(iter(calls)).data.items()}
    _, state = started(program)
    true = maml_by_hand(weights_of(state), [first_call], keep)
    silent = Logging(scalars=lambda table: None, picture=lambda picture: None, flush=lambda: None)
    final = run(given, StartingFrom(state=state), silent)
    for name, found in weights_of(final).items():
        assert jnp.allclose(found, true[name], rtol=0, atol=1e-12)
