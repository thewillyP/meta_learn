from dataclasses import dataclass, replace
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
from ..category.writer import Writer, pure
from ..choices.influence_clips import ClipInput, ColumnClip, EigenvalueLog, LanczosClip, influence_clip
from ..choices.initializers import Init, initializer
from ..choices.products import Exact, FiniteDifference, Leak, ProbeStep, probe_step
from ..choices.starters import no_state
from ..choices.step_changes import StepChange, step_change
from ..environment.env import Env, Log, Par, St
from ..environment.learning_rule import LearningRule, RuleInput
from ..environment.origin import Origin, both
from ..environment.record import keep_left, restrict_keys, without_keys
from ..language.build import build
from ..language.term import Term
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
    pushed_columns: Callable[[jax.Array, St], jax.Array],
    update_influence: Callable[
        [
            Par,
            Callable[[jax.Array, jax.Array], jax.Array],
            Callable[[jax.Array], jax.Array],
            jax.Array,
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
    memory = influence | rule_input.clip_memory
    only_influence = restrict_keys(influence)
    only_clip_memory = restrict_keys(rule_input.clip_memory)
    without_memory = without_keys(memory)
    only_states_and_memory = restrict_keys(states | memory)

    @dataclass(frozen=True)
    class Step:
        pull: Callable[[tuple[St, Y]], Writer[Log, tuple[Par, tuple[St, X]]]]
        push: Callable[[jax.Array, jax.Array], jax.Array]

    @do()
    def run(params_state_x: tuple[Par, tuple[St, X]]):
        params, (whole_state, x) = params_state_x
        cell_state = without_memory(whole_state)
        scale, shift = reduce(
            lambda so_far, change: step_change(change)(cell_state, *so_far),
            rule_input.changes,
            (1.0, 0.0),
        )
        tracked = to_vector(only_states(cell_state))
        _, vec_to_tracked = jax.flatten_util.ravel_pytree(eqx.filter(only_states(cell_state), eqx.is_inexact_array))
        _, vec_to_target = jax.flatten_util.ravel_pytree(eqx.filter(only_targets(params), eqx.is_inexact_array))
        (next_cell_state, y), cell_pull_back = yield from cell.step.arrow.run((params, (cell_state, x)))
        influence_state = only_influence(whole_state)
        zero_other_params = zero_cotangent_like(without_targets(params))
        zero_untracked_state = zero_cotangent_like(without_states(cell_state))
        zero_untracked_next_state = zero_cotangent_like(without_states(next_cell_state))
        zero_x = zero_cotangent_like(x)
        zero_y = zero_cotangent_like(y)

        def credit_through(
            pull: Callable[[tuple[St, Y]], Writer[Log, tuple[Par, tuple[St, X]]]],
            grad_next_tracked: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            grad_next_cell_state = merge(vec_to_tracked(grad_next_tracked), zero_untracked_next_state)
            grad_params, (grad_state, _) = pull((grad_next_cell_state, zero_y)).value
            grad_targets, _ = jax.flatten_util.ravel_pytree(only_targets(grad_params))
            grad_tracked, _ = jax.flatten_util.ravel_pytree(only_states(grad_state))
            return grad_targets, grad_tracked

        def flipped(
            pull: Callable[[tuple[St, Y]], Writer[Log, tuple[Par, tuple[St, X]]]],
        ) -> Callable[[jax.Array, jax.Array], jax.Array]:
            push_forward = jax.linear_transpose(
                lambda grads: pull(grads).value,
                zero_cotangent_like((next_cell_state, y)),
            )

            def push(delta_targets: jax.Array, delta_tracked: jax.Array) -> jax.Array:
                delta_params = merge(zero_other_params, vec_to_target(delta_targets))
                delta_cell_state = merge(vec_to_tracked(delta_tracked), zero_untracked_state)
                ((delta_next_state, _),) = push_forward((delta_params, (delta_cell_state, zero_x)))
                delta_next_tracked, _ = jax.flatten_util.ravel_pytree(only_states(delta_next_state))
                return delta_next_tracked

            return push

        match rule_input.product:
            case Exact():
                step = Step(pull=cell_pull_back, push=flipped(cell_pull_back))

            case Leak(name):
                alpha = params.scalars[name]

                @do()
                def leak_pull(grads: tuple[St, Y]):
                    grad_next_state, _ = grads
                    grad_params, (grad_state, grad_x) = yield from cell_pull_back(grads)
                    grad_through_leak = jax.tree.map(lambda g: (1 - alpha) * g, only_states(grad_next_state))
                    grad_through_cell = merge(without_states(grad_state), grad_through_leak)
                    return pure(Proxy[Log](), (grad_params, (grad_through_cell, grad_x)))

                step = Step(pull=leak_pull, push=flipped(leak_pull))

            case FiniteDifference(epsilon, probe):
                from_targets = jax.linear_transpose(lambda g: credit_through(cell_pull_back, g)[0], tracked.vector)

                def step_from(tracked_vector: jax.Array) -> jax.Array:
                    probed_state = keep_left(tracked.to_param(tracked_vector), cell_state)
                    (probed_next_state, _), _ = cell.step.arrow.run((params, (probed_state, x))).value
                    return to_vector(only_states(probed_next_state)).vector

                def finite_push(delta_targets: jax.Array, delta_tracked: jax.Array) -> jax.Array:
                    h = probe_step(probe)(epsilon, tracked.vector, delta_tracked)
                    ahead = step_from(tracked.vector + h * delta_tracked)
                    behind = step_from(tracked.vector - h * delta_tracked)
                    (delta_from_targets,) = from_targets(delta_targets)
                    return delta_from_targets + (ahead - behind) / (2 * h)

                step = Step(pull=cell_pull_back, push=finite_push)

        columns = pushed_columns(tracked.vector, influence_state)
        clipping = yield from influence_clip(rule_input.clip)(
            ClipInput(
                times_J=lambda g: credit_through(step.pull, g)[1],
                columns=columns,
                memory=only_clip_memory(whole_state),
            )
        )

        def changed_credit[T](credit: T) -> tuple[T, T]:
            return jax.tree.map(lambda g: scale * g, credit), jax.tree.map(lambda g: shift * g, credit)

        def changed_delta(delta_through_step: jax.Array, delta_around_step: jax.Array) -> jax.Array:
            join = jax.linear_transpose(changed_credit, tracked.vector)
            (delta_next_tracked,) = join((delta_through_step, delta_around_step))
            return delta_next_tracked

        @do()
        def full_pull(grads: tuple[St, Y]):
            grad_next_state, grad_y = grads
            grad_into_step, grad_around_step = changed_credit(only_states(grad_next_state))
            grad_next_into_step = merge(without_states(grad_next_state), grad_into_step)
            grad_params, (grad_state, grad_x) = yield from step.pull((grad_next_into_step, grad_y))
            return pure(Proxy[Log](), (grad_params, (merge(grad_state, grad_around_step), grad_x)))

        def full_push(delta_targets: jax.Array, delta_tracked: jax.Array) -> jax.Array:
            return changed_delta(step.push(delta_targets, delta_tracked), delta_tracked)

        cut, _ = changed_credit(clipping.excess)

        next_influence_state = update_influence(
            params,
            full_push,
            lambda g: credit_through(full_pull, g)[0],
            cut,
            influence_state,
        )

        @do()
        def backward(grads: tuple[St, Y]):
            grad_next_state, grad_y = grads
            grad_next_cell_state = without_memory(grad_next_state)
            grad_params_from_cell, (grad_cell_state, grad_x) = yield from full_pull((grad_next_cell_state, grad_y))
            grad_tracked, _ = jax.flatten_util.ravel_pytree(only_states(grad_cell_state))
            grad_next_tracked, _ = jax.flatten_util.ravel_pytree(only_states(grad_next_cell_state))
            grad_columns = grad_tracked @ columns - grad_next_tracked @ cut
            grad_params_from_influence = vec_to_target(
                grad_through_influence(
                    params,
                    grad_next_cell_state,
                    grad_y,
                    grad_columns,
                    influence_state,
                )
            )
            grad_params = merge(grad_params_from_cell, grad_params_from_influence)
            grad_passed_back = without_states(grad_cell_state)
            zero_stopped = zero_cotangent_like(only_states_and_memory(whole_state))
            grad_whole_state = merge(grad_passed_back, zero_stopped)
            return pure(Proxy[Log](), (grad_params, (grad_whole_state, grad_x)))

        next_memory = merge(next_influence_state, clipping.next_memory)
        next_whole_state = merge(next_cell_state, next_memory)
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
    def pushed_columns(tracked: jax.Array, influence_state: St) -> jax.Array:
        return influence_state.influences[influence]

    def update_influence(
        params: Par,
        push: Callable[[jax.Array, jax.Array], jax.Array],
        row: Callable[[jax.Array], jax.Array],
        cut: jax.Array,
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
        return Env.influences[influence].set(influence_state, JACOBIAN(M1 - cut))

    def grad_through_influence(
        params: Par,
        grad_next_state: St,
        grad_y: Y,
        grad_columns: jax.Array,
        influence_state: St,
    ) -> jax.Array:
        return grad_columns

    def on_cell(rule_input: RuleInput[X, Y]) -> Mealy[Log, Par, Par, St, St, X, X, Y, Y]:
        return rtrl_like(
            rule_input,
            targets,
            states,
            frozenset({influence}),
            pushed_columns,
            update_influence,
            grad_through_influence,
        )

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
    def pushed_columns(tracked: jax.Array, influence_state: St) -> jax.Array:
        A0, _ = influence_state.uoros[aux]
        return A0[:, None]

    def update_influence(
        params: Par,
        push: Callable[[jax.Array, jax.Array], jax.Array],
        row: Callable[[jax.Array], jax.Array],
        cut: jax.Array,
        influence_state: St,
    ) -> St:
        A0, B0 = influence_state.uoros[aux]
        key = influence_state.prngs[prng]
        noise_key, next_key = jax.random.split(key)
        nu = distribution(PRNG(noise_key), A0.shape)
        jmp_A0 = push(jnp.zeros_like(B0), A0) - cut[:, 0]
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
        grad_columns: jax.Array,
        influence_state: St,
    ) -> jax.Array:
        _, B0 = influence_state.uoros[aux]
        return grad_columns * B0

    def on_cell(rule_input: RuleInput[X, Y]) -> Mealy[Log, Par, Par, St, St, X, X, Y, Y]:
        return rtrl_like(
            rule_input,
            targets,
            states,
            frozenset({aux, prng}),
            pushed_columns,
            update_influence,
            grad_through_influence,
        )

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

    def pushed_columns(tracked: jax.Array, influence_state: St) -> jax.Array:
        return jnp.zeros((tracked.size, 0), tracked.dtype)

    def update_influence(
        params: Par,
        push: Callable[[jax.Array, jax.Array], jax.Array],
        row: Callable[[jax.Array], jax.Array],
        cut: jax.Array,
        influence_state: St,
    ) -> St:
        return influence_state

    def grad_through_influence(
        params: Par,
        grad_next_state: St,
        grad_y: Y,
        grad_columns: jax.Array,
        influence_state: St,
    ) -> jax.Array:
        return jnp.zeros(0)

    def on_cell(rule_input: RuleInput[X, Y]) -> Mealy[Log, Par, Par, St, St, X, X, Y, Y]:
        return rtrl_like(
            rule_input,
            targets,
            states,
            frozenset(),
            pushed_columns,
            update_influence,
            grad_through_influence,
        )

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


def lanczos_clipped[X, Y](
    rule: LearningRule[X, Y],
    limit: float,
    vectors: int,
    tolerance: float,
    prng: str,
    logs: tuple[tuple[str, EigenvalueLog], ...],
) -> LearningRule[X, Y]:
    """Keeps the eigenvalues of J in M1 = J @ M0 + B between -limit and limit. limit=math.inf only logs them.

    J must be symmetric, as I - lr * H is. A gradient clip, momentum or Adam inside the step breaks that, and then
    Lanczos finds the wrong directions.
    """
    clip = LanczosClip(
        limit=limit,
        vectors=vectors,
        tolerance=tolerance,
        prng=prng,
        logs=logs,
    )

    def start(p: Par, key: Callable[[str], PRNG]) -> St:
        return Env(prngs=pmap({prng: key(prng)}))

    return replace(
        rule,
        on_cell=lambda rule_input: rule.on_cell(replace(rule_input, clip=clip, clip_memory=frozenset({prng}))),
        gradient_memory_origin=lambda start_cell: both(
            rule.gradient_memory_origin(start_cell),
            Origin(lambda key: Env(), start),
        ),
    )


def column_clipped[X, Y](rule: LearningRule[X, Y], limit: float, vectors: int) -> LearningRule[X, Y]:
    """Keeps the eigenvalues of J in M1 = J @ M0 + B between -limit and limit, with one Lanczos run per column of M0.

    limit must be just below 1. More vectors come closer to the exact clip; each costs one product with J per column.
    J must be symmetric, as in lanczos_clipped.
    """
    clip = ColumnClip(limit=limit, vectors=vectors)
    return replace(
        rule,
        on_cell=lambda rule_input: rule.on_cell(replace(rule_input, clip=clip, clip_memory=frozenset())),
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


def natural_gradient[X, Y, Z](
    targets: frozenset[str],
    states: frozenset[str],
    damping: float,
    outputs: Term[X, Z],
    loss: Term[Z, jax.Array],
) -> LearningRule[X, Y]:
    """Turns the gradient g of the targets into (F + damping * I)^-1 g, with F = K.T @ H @ K.

    K is the Jacobian of the network's outputs with respect to the targets, H the Hessian of the loss with respect to
    those outputs. K goes through the targets themselves and through states, the names the cell updates before the
    network reads them: empty when the targets are the weights, the weights when the targets are hyperparameters.
    A gradient clip inside the cell changes g and leaves F alone.

    Do not put this around a single uoro. Its guess m of the influence M is right on average, so g is too, but F holds
    m twice. With C the curvature of the loss with respect to the states:
        average(m.T @ C @ m) = M.T @ C @ M + average((m - M).T @ C @ (m - M))
    The last term is never negative, so F is too big on average, and the step can even point the wrong way on average.
    Another noise distribution only changes the size of that term. Use rtrl, or average k guesses, which divides it by k.

    Tallec and Ollivier, Unbiased Online Recurrent Optimization, 2017: https://arxiv.org/abs/1702.05043
    Amari, Natural gradient works efficiently in learning, 1998: https://doi.org/10.1162/089976698300017746
    """
    only_targets = restrict_keys(targets)
    without_targets = without_keys(targets)
    only_states = restrict_keys(states)
    without_states = without_keys(states)
    network = build(outputs)
    objective = build(loss)

    def on_cell(rule_input: RuleInput[X, Y]) -> Mealy[Log, Par, Par, St, St, X, X, Y, Y]:
        cell = rule_input.cell
        merge = cell.step.monoid.mappend

        @do()
        def run(params_state_x: tuple[Par, tuple[St, X]]):
            params, (state, x) = params_state_x
            (next_state, y), cell_pull_back = yield from cell.step.arrow.run(params_state_x)
            network_state = merge(without_states(state), only_states(next_state))
            (next_network_state, z), network_pull_back = network.step.arrow.run((params, (network_state, x))).value
            _, vec_to_target = jax.flatten_util.ravel_pytree(eqx.filter(only_targets(params), eqx.is_inexact_array))
            zero_other_next_state = zero_cotangent_like(without_states(next_state))
            zero_next_network_state = zero_cotangent_like(next_network_state)
            zero_y = zero_cotangent_like(y)

            def credit(grad_z: Z) -> jax.Array:
                grad_params, (grad_state, _) = network_pull_back((zero_next_network_state, grad_z)).value
                grad_next_state = merge(only_states(grad_state), zero_other_next_state)
                grad_params_through_states, _ = cell_pull_back((grad_next_state, zero_y)).value
                grad_targets, _ = jax.flatten_util.ravel_pytree(
                    merge(only_targets(grad_params), only_targets(grad_params_through_states))
                )
                return grad_targets

            def loss_gradient(z: Z) -> Z:
                (_, value), pull_back = objective.step.arrow.run((params, (next_network_state, z))).value
                _, (_, grad_z) = pull_back((zero_next_network_state, jnp.ones_like(value))).value
                return grad_z

            zero_credit, push = jax.vjp(credit, zero_cotangent_like(z))

            def column(delta_targets: jax.Array) -> tuple[jax.Array, jax.Array]:
                (delta_z,) = push(delta_targets)
                _, curved_delta_z = eqx.filter_jvp(loss_gradient, (z,), (delta_z,))
                return jax.flatten_util.ravel_pytree(delta_z)[0], jax.flatten_util.ravel_pytree(curved_delta_z)[0]

            identity = jnp.eye(zero_credit.size)
            K_transposed, HK_transposed = jax.vmap(column)(identity)
            damped_F = K_transposed @ HK_transposed.T + damping * identity

            @do()
            def backward(grads: tuple[St, Y]):
                grad_params, grad_state_and_x = yield from cell_pull_back(grads)
                gradient, _ = jax.flatten_util.ravel_pytree(only_targets(grad_params))
                natural = vec_to_target(jnp.linalg.solve(damped_F, gradient))
                return pure(Proxy[Log](), (merge(without_targets(grad_params), natural), grad_state_and_x))

            return pure(Proxy[Log](), ((next_state, y), backward))

        return Mealy(ParaLens(Lens(run), cell.step.monoid))

    return LearningRule(
        targets=targets,
        states=states,
        on_cell=on_cell,
        gradient_memory_origin=lambda start_cell: Origin(lambda key: Env(), lambda p, key: Env()),
    )
