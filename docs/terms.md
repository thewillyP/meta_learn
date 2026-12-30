# Building programs from terms

`tune_while_training` and `learn_the_start` cover the common cases. When you need something else, such as a different
order of training and validation, several models that learn from each other, or a learner inside a learner, build the
program yourself. Those two functions are made from the same parts.

## The idea

A **term** is a description of a computation, with an input and an output. It does nothing until you build it. You make
small terms and join them into bigger ones:

| you write | you get |
|---|---|
| `f >> g` | `f`, then `g` on its output |
| `f @ g` | both side by side, on a pair |
| `t.scan(to_scan, length)` | `t` repeated in time, with its state carried along |
| `t.batch(to_map, size, shared_gradient)` | `t` on many examples at once |
| `t.learn(optimizer)` | a training step: runs `t`, then updates its weights |
| `t.gradient(rule)` | the same `t`, with another way to send gradients through its state |
| `t.reset(to_reset, prng, schedule)` | `t` with parts of its state started again |
| `t.reparam(change)` | `t` with its weights changed before use, or its gradient changed after |
| `t.rename(pairs)` | `t` with other names |

**Everything has a name.** Weights, hidden states, learning rates, data and random keys all live in one record, the
`Env`, under names that you choose. That is how you say what is learned, what is reset and what is tracked: by name.

## A first program

```python
import equinox as eqx
import jax
import jax.numpy as jnp
from pyrsistent import pmap

from meta_learn_lib.terms import (
    Always,
    Cell,
    Constant,
    Env,
    Fresh,
    LecunNormal,
    Log,
    NoNorm,
    Origin,
    Orthogonal,
    PerExample,
    Proxy,
    Stored,
    SummedInside,
    Tanh,
    Zeros,
    adam,
    bias,
    held_out_pass,
    init_and_start,
    last,
    linear,
    log,
    masked_mean,
    paired,
    projected,
    pure,
    rnn,
    rtrl,
    run_once,
    seed,
    sgd,
    source,
    squared_error,
)

prediction = (
    source(name="x", shape=(3,))
    >> linear(n_in=3, n=1, weights=("w", LecunNormal()))
    >> bias(shape=(1,), offset=("b", Zeros()))
)
one_example = paired(
    main=prediction,
    other=source(name="y", shape=(1,)),
) >> squared_error(mask_value=-100.0, reduction=PerExample())
loss = (
    one_example.batch(to_map=frozenset({"x", "y"}), size=32, shared_gradient=SummedInside())
    >> masked_mean()
    >> log("loss")
)
```

`source` reads data by name. `linear` and `bias` name their weights `"w"` and `"b"` and say how they start. `paired`
puts the target beside the prediction. The model is written for a single example, and `batch` maps it over the names
that differ from example to example. Examples whose target equals `mask_value` do not count.

## Running a program

`init_and_start` makes the parameters and the first state of a program. `run_once` runs it on some data. Compile it as
you would any JAX function:

```python
run = eqx.filter_jit(run_once)
truth = jnp.array([[1.0], [-2.0], [0.5]])


def data_like(key, leading):
    x = jax.random.normal(key, (*leading, 32, 3))
    return x, x @ truth


x, y = data_like(jax.random.key(1), ())
parameters, state = init_and_start(loss, jax.random.key(0))
state, value, logs = run(loss, parameters, state, {"x": x, "y": y})
```

You get back the next state, the output, and everything that `log` wrote down. `parameters` stay the same from call to
call. `state` changes, and you hand it to the next call. For `loss` alone, the
weights are parameters.

## Training

`seed()` ends a program: it says that this number is what gradients are taken of. `learn` then turns the loss into a
training step.

```python
learner = sgd(
    trained=(frozenset({"w", "b"}), Fresh()),
    learning_rate=("lr", Constant(0.01)),
    weight_decay=("wd", Constant(0.0)),
    momentum=("mom", Constant(0.0)),
    optstate="opt",
)
training_step = (loss >> seed()).learn(learner)
training = training_step.scan(to_scan=frozenset({"x", "y"}), length=100)

xs, ys = data_like(jax.random.key(2), (100,))
parameters, state = init_and_start(training, jax.random.key(0))
state, _, logs = run(training, parameters, state, {"x": xs, "y": ys})
```

Now the weights are **state** of the program, and the learning rate `"lr"` is a parameter. That is the whole trick of
this library: a training step is a term like any other, with parameters of its own. So it can be trained, too.

## Learning the learning rate

```python
followed = training_step.gradient(
    rtrl(targets=frozenset({"lr"}), states=frozenset({"w", "b"}), influence="influence_of_lr"),
).rename((("x", "train_x"), ("y", "train_y"), ("loss", "train_loss")))
validation = held_out_pass(
    body=loss,
    trained=(frozenset({"w", "b"}), Fresh()),
    to_reset=frozenset(),
    prng="resets",
    own=frozenset({"x", "y", "loss", "resets"}),
    prefix="val_",
)
outer_learner = projected(
    opt=adam(
        trained=(frozenset({"lr"}), Fresh()),
        learning_rate=("outer_lr", Constant(0.003)),
        weight_decay=("outer_wd", Constant(0.0)),
        momentum=("outer_mom", Constant(0.9)),
        b2=0.999,
        eps=1e-8,
        eps_root=0.0,
        optstate="outer_opt",
    ),
    names=frozenset({"lr"}),
    low=0.0,
    high=1.0,
)
tuning_step = (followed >> validation >> seed()).learn(outer_learner)
tuning = tuning_step.scan(
    to_scan=frozenset({"train_x", "train_y", "val_x", "val_y"}),
    length=100,
)

val_xs, val_ys = data_like(jax.random.key(3), (100,))
parameters, state = init_and_start(tuning, jax.random.key(0))
state, _, logs = run(
    tuning,
    parameters,
    state,
    {"train_x": xs, "train_y": ys, "val_x": val_xs, "val_y": val_ys},
)
learned_rate = state.scalars["lr"]
```

Read it from the inside out:

1. `gradient(rtrl(...))` follows how `"lr"` has moved `"w"` and `"b"` so far. `states` is what it follows through.
2. `held_out_pass` measures the loss on other data with the weights just trained, and does not train them.
3. The outer `learn` moves `"lr"` down the gradient of that validation loss.

## Memory and resets

A recurrent network keeps a hidden state under a name. `scan` carries it through time, `last` keeps the last output, and
`reset` starts it again, here before every sequence.

```python
features = (
    source(name="x", shape=(3,))
    >> rnn(
        n_in=3,
        n=16,
        act=Tanh(),
        w_rec="W",
        w_in="U",
        offset="b",
        normalization=("ln", NoNorm()),
        time_constant=("alpha", Constant(1.0)),
        hidden=("h", Zeros(), Stored()),
    )
).scan(to_scan=frozenset({"x"}), length=10) >> last()
sequences = features.batch(
    to_map=frozenset({"x", "h"}),
    size=8,
    shared_gradient=SummedInside(),
).reset(to_reset=frozenset({"h"}), prng="resets", schedule=Always())

parameters, state = init_and_start(sequences, jax.random.key(0))
state, outputs, _ = run(sequences, parameters, state, {"x": jnp.ones((8, 10, 3))})
```

## Writing your own part

A `Cell` is a step and a way to start. The step gets the parameters, the state and the input, and returns the next state
and the output. The origin says how the parameters begin (`init`) and how the state begins (`start`).

```python
def scale(name, first_value):
    def step(p, s, x):
        return pure(Proxy[Log](), (s, p.scalars[name] * x))

    def init(key):
        return Env(scalars=pmap({name: jnp.asarray(first_value)}))

    return Cell(step, Origin(init=init, start=lambda p, key: Env()))


doubled = source(name="x", shape=(3,)) >> scale("factor", 2.0)
parameters, state = init_and_start(doubled, jax.random.key(0))
state, output, _ = run(doubled, parameters, state, {"x": jnp.ones(3)})
```

It is differentiated for you, and works with every method in the first table.

## Three mistakes that give no error

Names are explicit, so you can see them. But a missing name is a valid program that computes something else.

- **An influence that is not reset.** If you reset `"h"` and follow it with `rtrl(..., influence="influence")`, reset
  `"influence"` with it. Otherwise it remembers a past that `"h"` has forgotten.
- **A state that is not tracked.** `states` must name everything that carries the effect on. An `lstm` has two: its
  hidden state and its cell. A learner with momentum has `"opt"` besides the weights. `learner.state` holds the right
  names for you.
- **A learner above with nothing to train.** An outer learner can train the start weights of an inner one (MAML) only if
  the inner one keeps them: `trained=(names, Stored())`. With `Fresh()` every reset draws new ones.

## What is there

| | |
|---|---|
| layers | `linear` `bias` `conv2d` `conv_transpose2d` `max_pool2d` `avg_pool2d` `norm` `rnn` `gru` `lstm` `weighted` `gaussian_sample` `memory_scan` `augmented` |
| activations | `activation(...)` with `Relu` `Tanh` `Sigmoid` `Softmax` |
| starting values | `Zeros` `Constant` `Normal` `LecunNormal` `Orthogonal` `PytorchUniform` `PytorchBias` |
| losses | `squared_error` `cross_entropy` `cross_entropy_with_integer_labels` `bernoulli` `kl_gaussian` `kl_sampled`, then `masked_mean` |
| wiring | `source` `paired` `concat` `add` `copy` `fst` `drop` `first` `last` `total` `average` `reshape` `halves` `log` `seed` |
| learners | `sgd` `sgd_normalized` `adam` `multiplicative_descent` `exponentiated_gradient_descent` `frozen`, changed by `first_order` `projected` `gradient_logged` |
| gradient rules | `rtrl` `uoro` `rflo` `truncated`, changed by `changed` `finite_difference` `lanczos_clipped` `column_clipped` `smoothed`, and `natural_gradient` on top |
| changes to weights and gradients | `gradient_clip` `gradient_scale` `low_rank` `broadcast`, and `elementwise` with `Exp` `Softplus` `SoftClamp` `SoftRelu` `HardRelu` `SiluPositive` `Squared` `Unchanged` |
| running | `init_and_start` `run_once` |
| where states start | `Stored` a parameter, `Fresh` drawn anew, `Centered` a parameter plus noise |
| ready programs | `baseline` `oho` `held_out_pass` `pooled_pass` |

## Where this comes from

A term is a **parametric lens**: a forward pass and a backward pass kept together, with parameters. The model, the loss,
the learning rate (`seed`) and the optimizer are all of this kind, and training a model means changing the parameters
of one lens by another (`learn`). Because the result is again a parametric lens, it can be trained in turn. This view
is due to

- G. S. H. Cruttwell, B. Gavranović, N. Ghani, P. Wilson and F. Zanasi,
  [Categorical Foundations of Gradient-Based Learning](https://arxiv.org/abs/2103.01931), ESOP 2022.
- The same authors, [Deep Learning with Parametric Lenses](https://arxiv.org/abs/2404.00408), 2024.

This library adds state to the lens, so that a term can be repeated in time, and lets `gradient` replace the backward
pass through that state. The rules for doing so come from

- R. J. Williams and D. Zipser, [A Learning Algorithm for Continually Running Fully Recurrent Neural
  Networks](https://doi.org/10.1162/neco.1989.1.2.270), Neural Computation, 1989 (`rtrl`).
- C. Tallec and Y. Ollivier, [Unbiased Online Recurrent Optimization](https://arxiv.org/abs/1702.05043), 2017 (`uoro`).
- O. Marschall, K. Cho and C. Savin, [A Unified Framework of Online Learning Algorithms for Training Recurrent Neural
  Networks](https://jmlr.org/papers/v21/19-562.html), JMLR 2020, which compares these and others.
