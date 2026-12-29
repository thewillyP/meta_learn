from dataclasses import replace
from functools import reduce
from typing import Callable
import equinox as eqx
import jax
import jax.flatten_util
import jax.numpy as jnp
import optax
from donotation import do
from pyrsistent import pmap

from ..category.lens import Lens
from ..category.lib_types import Proxy, Unit
from ..category.mealy import Mealy
from ..category.paralens import ParaLens
from ..category.writer import pure
from ..choices.initializers import Init, initializer
from ..choices.products import Exact, FiniteDifference, Leak, ProbeStep, probe_step
from ..choices.starters import no_state
from ..choices.step_changes import StepChange, step_change
from ..environment.env import Env, Log, Par, St
from ..environment.learning_rule import LearningRule, RuleInput
from ..environment.origin import Origin, both
from ..environment.record import keep_left, restrict_keys, without_keys
from ..lib_types import JACOBIAN, PRNG, SCALAR
from ..utility.distributions import SAMPLER
from ..utility.util import Vector, to_vector, zero_cotangent_like


def immediate_influence(
    push: Callable[[jax.Array, jax.Array], jax.Array],
    row: Callable[[jax.Array], jax.Array],
    shape: tuple[int, int],
) -> jax.Array:
    n, p = shape
    if n > p:
        return jax.vmap(lambda e: push(e, jnp.zeros(n)), in_axes=0, out_axes=1)(jnp.eye(p))
    else:
        return jax.vmap(row)(jnp.eye(n))


def rtrl_like[X, Y](
    rule_input: RuleInput[X, Y],
    targets: frozenset[str],
    states: frozenset[str],
    influence: frozenset[str],
    update_influence: Callable[
        [
            Par,
            Callable[[jax.Array, jax.Array], jax.Array],
            Callable[[jax.Array], jax.Array],
            St,
        ],
        St,
    ],
    grad_through_influence: Callable[[Par, St, Y, jax.Array, St], jax.Array],
) -> Mealy[Log, Par, Par, St, St, X, X, Y, Y]:
    cell = rule_input.cell
    merge = cell.step.monoid.mappend
    only_targets = restrict_keys(targets)
    without_targets = without_keys(targets)
    only_states = restrict_keys(states)
    without_states = without_keys(states)
    only_influence = restrict_keys(influence)
    without_influence = without_keys(influence)
    only_states_and_influence = restrict_keys(states | influence)

    @do()
    def run(params_state_x: tuple[Par, tuple[St, X]]):
        params, (whole_state, x) = params_state_x
        cell_state = without_influence(whole_state)
        influence_state = only_influence(whole_state)
        scale, shift = reduce(
            lambda so_far, change: step_change(change)(cell_state, *so_far),
            rule_input.changes,
            (1.0, 0.0),
        )

        def changed_credit[T](credit: T) -> tuple[T, T]:
            return jax.tree.map(lambda g: scale * g, credit), jax.tree.map(lambda g: shift * g, credit)

        _, vec_to_tracked = jax.flatten_util.ravel_pytree(eqx.filter(only_states(cell_state), eqx.is_inexact_array))
        _, vec_to_target = jax.flatten_util.ravel_pytree(eqx.filter(only_targets(params), eqx.is_inexact_array))
        (next_cell_state, y), cell_pull_back = yield from cell.step.arrow.run((params, (cell_state, x)))

        @do()
        def pull_back(grads: tuple[St, Y]):
            grad_next_state, grad_y = grads
            grad_into_cell, grad_around_cell = changed_credit(only_states(grad_next_state))
            grad_next_into_cell = merge(without_states(grad_next_state), grad_into_cell)
            grad_params, (grad_state, grad_x) = yield from cell_pull_back((grad_next_into_cell, grad_y))
            match rule_input.product:
                case Leak(name):
                    alpha = params.scalars[name]
                    grad_through_leak = jax.tree.map(lambda g: (1 - alpha) * g, grad_into_cell)
                    grad_through_cell = merge(without_states(grad_state), grad_through_leak)
                case Exact() | FiniteDifference():
                    grad_through_cell = grad_state
            return pure(Proxy[Log](), (grad_params, (merge(grad_through_cell, grad_around_cell), grad_x)))

        zero_other_params = zero_cotangent_like(without_targets(params))
        zero_untracked_state = zero_cotangent_like(without_states(cell_state))
        zero_untracked_next_state = zero_cotangent_like(without_states(next_cell_state))
        zero_x = zero_cotangent_like(x)
        zero_y = zero_cotangent_like(y)

        def grad_through_step(grad_next_tracked: jax.Array) -> jax.Array:
            grad_next_cell_state = merge(vec_to_tracked(grad_next_tracked), zero_untracked_next_state)
            grad_params, _ = pull_back((grad_next_cell_state, zero_y)).value
            grad_targets, _ = jax.flatten_util.ravel_pytree(only_targets(grad_params))
            return grad_targets

        match rule_input.product:
            case Exact() | Leak():
                push_forward = jax.linear_transpose(
                    lambda grads: pull_back(grads).value,
                    zero_cotangent_like((next_cell_state, y)),
                )

                def exact_through_step(delta_targets: jax.Array, delta_tracked: jax.Array) -> jax.Array:
                    delta_params = merge(zero_other_params, vec_to_target(delta_targets))
                    delta_cell_state = merge(vec_to_tracked(delta_tracked), zero_untracked_state)
                    ((delta_next_state, _),) = push_forward((delta_params, (delta_cell_state, zero_x)))
                    delta_next_tracked, _ = jax.flatten_util.ravel_pytree(only_states(delta_next_state))
                    return delta_next_tracked

                delta_through_step = exact_through_step
            case FiniteDifference(epsilon, step):
                tracked = to_vector(only_states(cell_state))
                from_targets = jax.linear_transpose(grad_through_step, tracked.vector)
                changed_delta = jax.linear_transpose(changed_credit, tracked.vector)

                def step_from(tracked_vector: jax.Array) -> jax.Array:
                    probed_state = keep_left(tracked.to_param(tracked_vector), cell_state)
                    (probed_next_state, _), _ = cell.step.arrow.run((params, (probed_state, x))).value
                    return to_vector(only_states(probed_next_state)).vector

                def finite_through_step(delta_targets: jax.Array, delta_tracked: jax.Array) -> jax.Array:
                    h = probe_step(step)(epsilon, tracked.vector, delta_tracked)
                    ahead = step_from(tracked.vector + h * delta_tracked)
                    behind = step_from(tracked.vector - h * delta_tracked)
                    (delta_from_tracked,) = changed_delta(((ahead - behind) / (2 * h), delta_tracked))
                    (delta_from_targets,) = from_targets(delta_targets)
                    return delta_from_targets + delta_from_tracked

                delta_through_step = finite_through_step

        next_influence_state = update_influence(params, delta_through_step, grad_through_step, influence_state)

        @do()
        def backward(grads: tuple[St, Y]):
            grad_next_state, grad_y = grads
            grad_next_cell_state = without_influence(grad_next_state)
            grad_params_from_cell, (grad_cell_state, grad_x) = yield from pull_back((grad_next_cell_state, grad_y))
            grad_tracked, _ = jax.flatten_util.ravel_pytree(only_states(grad_cell_state))
            grad_params_from_influence = vec_to_target(
                grad_through_influence(
                    params,
                    grad_next_cell_state,
                    grad_y,
                    grad_tracked,
                    influence_state,
                )
            )
            grad_params = merge(grad_params_from_cell, grad_params_from_influence)
            grad_passed_back = without_states(grad_cell_state)
            zero_stopped = zero_cotangent_like(only_states_and_influence(whole_state))
            grad_whole_state = merge(grad_passed_back, zero_stopped)
            return pure(Proxy[Log](), (grad_params, (grad_whole_state, grad_x)))

        next_whole_state = merge(next_cell_state, next_influence_state)
        return pure(Proxy[Log](), ((next_whole_state, y), backward))

    return Mealy(ParaLens(Lens(run), cell.step.monoid))


def start_state(
    start_cell: Callable[[Par, Callable[[str], PRNG]], St],
    states: frozenset[str],
    theta: Vector[Par],
    p: Par,
    key: Callable[[str], PRNG],
) -> Callable[[jax.Array], jax.Array]:
    only_states = restrict_keys(states)

    def run(vector: jax.Array) -> jax.Array:
        trained_params = theta.to_param(vector)
        whole_params = keep_left(trained_params, p)
        state = start_cell(whole_params, key)
        tracked_state = only_states(state)
        return to_vector(tracked_state).vector

    return run


def rtrl[X, Y](targets: frozenset[str], states: frozenset[str], influence: str) -> LearningRule[X, Y]:
    def update_influence(
        params: Par,
        push: Callable[[jax.Array, jax.Array], jax.Array],
        row: Callable[[jax.Array], jax.Array],
        influence_state: St,
    ) -> St:
        M0 = influence_state.influences[influence]
        n, p = M0.shape
        if n > p:
            M1 = jax.vmap(lambda e, col: push(e, col), in_axes=(0, 1), out_axes=1)(jnp.eye(p), M0)
        else:
            J_p = immediate_influence(push, row, (n, p))
            jmp_M0 = jax.vmap(lambda col: push(jnp.zeros(p), col), in_axes=1, out_axes=1)(M0)
            M1 = jmp_M0 + J_p
        return Env.influences[influence].set(influence_state, JACOBIAN(M1))

    def grad_through_influence(
        params: Par,
        grad_next_state: St,
        grad_y: Y,
        grad_tracked: jax.Array,
        influence_state: St,
    ) -> jax.Array:
        return grad_tracked @ influence_state.influences[influence]

    def on_cell(rule_input: RuleInput[X, Y]) -> Mealy[Log, Par, Par, St, St, X, X, Y, Y]:
        return rtrl_like(rule_input, targets, states, frozenset({influence}), update_influence, grad_through_influence)

    def gradient_memory_origin(start_cell: Callable[[Par, Callable[[str], PRNG]], St]) -> Origin:
        def start(p: Par, key: Callable[[str], PRNG]) -> St:
            s = start_cell(p, key)
            theta = to_vector(restrict_keys(targets)(p))
            tracked = to_vector(restrict_keys(states)(s)).vector
            differentiate = jax.jacfwd if tracked.size > theta.vector.size else jax.jacrev
            sensitivity = JACOBIAN(differentiate(start_state(start_cell, states, theta, p, key))(theta.vector))
            return Env(influences=pmap({influence: sensitivity}))

        return Origin(lambda key: Env(), start)

    return LearningRule(
        targets=targets,
        states=states,
        on_cell=on_cell,
        gradient_memory_origin=gradient_memory_origin,
    )


def uoro[X, Y](
    targets: frozenset[str],
    states: frozenset[str],
    distribution: SAMPLER,
    aux: str,
    prng: str,
) -> LearningRule[X, Y]:
    def update_influence(
        params: Par,
        push: Callable[[jax.Array, jax.Array], jax.Array],
        row: Callable[[jax.Array], jax.Array],
        influence_state: St,
    ) -> St:
        A0, B0 = influence_state.uoros[aux]
        key = influence_state.prngs[prng]
        noise_key, next_key = jax.random.split(key)
        nu = distribution(PRNG(noise_key), A0.shape)
        jmp_A0 = push(jnp.zeros_like(B0), A0)
        nu_J_p = row(nu)
        rho0 = jnp.sqrt(optax.safe_norm(B0, 1e-12) / optax.safe_norm(jmp_A0, 1e-12))
        rho1 = jnp.sqrt(optax.safe_norm(nu_J_p, 1e-12) / optax.safe_norm(nu, 1e-12))
        A1: jax.Array = rho0 * jmp_A0 + rho1 * nu
        B1: jax.Array = B0 / rho0 + nu_J_p / rho1
        influence_state1 = Env.uoros[aux].set(influence_state, (A1, B1))
        influence_state2 = Env.prngs[prng].set(influence_state1, PRNG(next_key))
        return influence_state2

    def grad_through_influence(
        params: Par,
        grad_next_state: St,
        grad_y: Y,
        grad_tracked: jax.Array,
        influence_state: St,
    ) -> jax.Array:
        A0, B0 = influence_state.uoros[aux]
        return (grad_tracked @ A0) * B0

    def on_cell(rule_input: RuleInput[X, Y]) -> Mealy[Log, Par, Par, St, St, X, X, Y, Y]:
        return rtrl_like(rule_input, targets, states, frozenset({aux, prng}), update_influence, grad_through_influence)

    def gradient_memory_origin(start_cell: Callable[[Par, Callable[[str], PRNG]], St]) -> Origin:
        def start(p: Par, key: Callable[[str], PRNG]) -> St:
            theta = to_vector(restrict_keys(targets)(p))
            noise_key, next_key = jax.random.split(key(prng))
            state, backward = jax.vjp(start_state(start_cell, states, theta, p, key), theta.vector)
            nu = distribution(PRNG(noise_key), state.shape)
            (projected,) = backward(nu)
            return Env(uoros=pmap({aux: (nu, projected)}), prngs=pmap({prng: PRNG(next_key)}))

        return Origin(lambda key: Env(), start)

    return LearningRule(
        targets=targets,
        states=states,
        on_cell=on_cell,
        gradient_memory_origin=gradient_memory_origin,
    )


def rflo[X](
    targets: frozenset[str],
    states: frozenset[str],
    influence: str,
    decay: tuple[str, Init],
) -> LearningRule[X, Unit]:
    """rtrl that keeps only the leak: M1 = (1 - alpha) * M0 + J.

    The cell must have no output: end it in drop(), then read its state with recall(). Else the gradient is wrong.
    """
    name, kind = decay
    rule: LearningRule[X, Unit] = rtrl(targets, states, influence)

    def on_cell(rule_input: RuleInput[X, Unit]) -> Mealy[Log, Par, Par, St, St, X, X, Unit, Unit]:
        return rule.on_cell(replace(rule_input, product=Leak(alpha=name)))

    def init_alpha(key: Callable[[str], PRNG]) -> Par:
        return Env(scalars=pmap({name: SCALAR(initializer(kind)(key(name), ()))}))

    def gradient_memory_origin(start_cell: Callable[[Par, Callable[[str], PRNG]], St]) -> Origin:
        return both(rule.gradient_memory_origin(start_cell), no_state(init_alpha))

    return replace(rule, on_cell=on_cell, gradient_memory_origin=gradient_memory_origin)


def truncated[X, Y](states: frozenset[str]) -> LearningRule[X, Y]:
    targets = frozenset[str]()

    def update_influence(
        params: Par,
        push: Callable[[jax.Array, jax.Array], jax.Array],
        row: Callable[[jax.Array], jax.Array],
        influence_state: St,
    ) -> St:
        return influence_state

    def grad_through_influence(
        params: Par,
        grad_next_state: St,
        grad_y: Y,
        grad_tracked: jax.Array,
        influence_state: St,
    ) -> jax.Array:
        return jnp.zeros(0)

    def on_cell(rule_input: RuleInput[X, Y]) -> Mealy[Log, Par, Par, St, St, X, X, Y, Y]:
        return rtrl_like(rule_input, targets, states, frozenset(), update_influence, grad_through_influence)

    def gradient_memory_origin(start_cell: Callable[[Par, Callable[[str], PRNG]], St]) -> Origin:
        return Origin(lambda key: Env(), lambda p, key: Env())

    return LearningRule(
        targets=targets,
        states=states,
        on_cell=on_cell,
        gradient_memory_origin=gradient_memory_origin,
    )


def changed[X, Y](rule: LearningRule[X, Y], changes: tuple[StepChange, ...]) -> LearningRule[X, Y]:
    return replace(
        rule,
        on_cell=lambda rule_input: rule.on_cell(replace(rule_input, changes=rule_input.changes + changes)),
    )


def finite_difference[X, Y](rule: LearningRule[X, Y], epsilon: float, step: ProbeStep) -> LearningRule[X, Y]:
    return replace(
        rule,
        on_cell=lambda rule_input: rule.on_cell(
            replace(
                rule_input,
                product=FiniteDifference(
                    epsilon=epsilon,
                    step=step,
                ),
            )
        ),
    )


def smoothed[X, Y](rule: LearningRule[X, Y], decay: float, memory: str) -> LearningRule[X, Y]:
    only_targets = restrict_keys(rule.targets)
    only_states = restrict_keys(rule.states)
    without_states = without_keys(rule.states)
    only_memory = restrict_keys(frozenset({memory}))
    without_memory = without_keys(frozenset({memory}))

    def on_cell(rule_input: RuleInput[X, Y]) -> Mealy[Log, Par, Par, St, St, X, X, Y, Y]:
        cell = rule_input.cell
        merge = cell.step.monoid.mappend

        @do()
        def run(params_state_x: tuple[Par, tuple[St, X]]):
            params, (whole_state, x) = params_state_x
            cell_state = without_memory(whole_state)
            tracked = to_vector(only_states(cell_state))
            _, vec_to_tracked = jax.flatten_util.ravel_pytree(eqx.filter(only_states(cell_state), eqx.is_inexact_array))
            theta, vec_to_target = jax.flatten_util.ravel_pytree(eqx.filter(only_targets(params), eqx.is_inexact_array))
            (next_cell_state, y), cell_pull_back = yield from cell.step.arrow.run((params, (cell_state, x)))
            zero_untracked_next_state = zero_cotangent_like(without_states(next_cell_state))
            zero_y = zero_cotangent_like(y)

            def row(grad_next_tracked: jax.Array) -> jax.Array:
                grad_next_cell_state = merge(vec_to_tracked(grad_next_tracked), zero_untracked_next_state)
                grad_params, _ = cell_pull_back((grad_next_cell_state, zero_y)).value
                grad_targets, _ = jax.flatten_util.ravel_pytree(only_targets(grad_params))
                return grad_targets

            def push(delta_targets: jax.Array, delta_tracked: jax.Array) -> jax.Array:
                (delta_next_tracked,) = jax.linear_transpose(row, tracked.vector)(delta_targets)
                return delta_next_tracked

            immediate = immediate_influence(push, row, (tracked.vector.size, theta.size))
            average = decay * whole_state.influences[memory] + (1.0 - decay) * immediate

            @do()
            def pull_back(grads: tuple[St, Y]):
                grad_next_state, grad_y = grads
                grad_params, (grad_state, grad_x) = yield from cell_pull_back((without_memory(grad_next_state), grad_y))
                grad_next_tracked, _ = jax.flatten_util.ravel_pytree(only_states(grad_next_state))
                grad_targets = vec_to_target(grad_next_tracked @ (average - immediate))
                zero_memory = zero_cotangent_like(only_memory(whole_state))
                return pure(Proxy[Log](), (merge(grad_params, grad_targets), (merge(grad_state, zero_memory), grad_x)))

            next_memory = Env(influences=pmap({memory: JACOBIAN(average)}))
            return pure(Proxy[Log](), ((merge(next_cell_state, next_memory), y), pull_back))

        return rule.on_cell(replace(rule_input, cell=Mealy(ParaLens(Lens(run), cell.step.monoid))))

    def gradient_memory_origin(start_cell: Callable[[Par, Callable[[str], PRNG]], St]) -> Origin:
        def start(p: Par, key: Callable[[str], PRNG]) -> St:
            tracked = to_vector(only_states(start_cell(p, key))).vector
            theta = to_vector(only_targets(p)).vector
            return Env(influences=pmap({memory: JACOBIAN(jnp.zeros((tracked.size, theta.size), tracked.dtype))}))

        return both(rule.gradient_memory_origin(start_cell), Origin(lambda key: Env(), start))

    return replace(
        rule,
        on_cell=on_cell,
        gradient_memory_origin=gradient_memory_origin,
    )
