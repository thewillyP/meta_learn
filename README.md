# meta_learn_lib

Learn hyperparameters while you train, and other gradients through training, in JAX.

You bring a plain JAX loss. You keep your own training loop and your own data. The library gives you an `init` and a
`step`, as Optax does.

```
pip install git+https://github.com/thewillyP/meta_learn.git
```

## Learn the learning rate while you train

One run, no sweep. Every step trains the parameters on one batch, checks a validation batch, and moves the
hyperparameters you picked down the gradient of the validation loss. That gradient reaches through all training steps
so far.

```python
import jax
import jax.numpy as jnp
import meta_learn_lib as ml


def loss(params, batch):
    x, y = batch
    return jnp.mean((x @ params["w"] + params["b"] - y) ** 2)


def training_loss(params, hyperparameters, batch, key):
    return loss(params, batch) + hyperparameters["l2"] * jnp.sum(params["w"] ** 2)


tuner = ml.tune_while_training(
    training=ml.from_loss(training_loss),
    validation_loss=loss,
    hyperparameters={"l2": 0.01},
    learned={
        "learning_rate": ml.Range(low=0.0, high=1.0),
        "l2": ml.Range(low=0.0, high=jnp.inf),
    },
    inner=ml.Sgd(learning_rate=0.01, weight_decay=0.0, momentum=0.0),
    through_training=ml.Rtrl(),
    tracked={"params"},
    outer=ml.Adam(
        learning_rate=0.003,
        weight_decay=0.0,
        momentum=0.9,
        second_momentum=0.999,
        epsilon=1e-8,
        epsilon_root=0.0,
    ),
)

truth = jnp.array([1.0, -2.0, 0.5])


def batch_from(key):
    x = jax.random.normal(key, (32, 3))
    return x, x @ truth


state = tuner.init({"w": jnp.zeros(3), "b": jnp.zeros(())}, jax.random.key(0))
for step in range(100):
    training_key, validation_key = jax.random.split(jax.random.key(step))
    state, logs = tuner.step(state, batch_from(training_key), batch_from(validation_key))

print(logs["validation_loss"], state.hyperparameters)
```

The learning rate starts ten times too small at `0.01` and climbs to about `0.09`. The validation loss of this toy
problem ends near `1e-13`. With the learning rate left at `0.01` it is still at `0.11` after the same 100 steps.

`params` can be any pytree: a dictionary, or an Equinox module. If the inner learner has momentum, or is Adam, write
`tracked={"params", "optimizer"}`.

## Learn a starting point for new tasks (MAML)

```python
maml = ml.learn_the_start(
    training=ml.from_loss(lambda params, hyperparameters, batch, key: loss(params, batch)),
    validation_loss=loss,
    hyperparameters={},
    learned={},
    inner=ml.Sgd(learning_rate=0.1, weight_decay=0.0, momentum=0.0),
    inner_steps=5,
    order=ml.SecondOrder(),
    through_inner_steps=ml.Backprop(),
    tasks=4,
    outer=ml.Sgd(learning_rate=0.01, weight_decay=0.0, momentum=0.0),
)

slopes = jax.random.normal(jax.random.key(1), (4, 3))
training_x = jax.random.normal(jax.random.key(2), (4, 5, 32, 3))
validation_x = jax.random.normal(jax.random.key(3), (4, 32, 3))
training_batches = (training_x, jnp.einsum("tsex,tx->tse", training_x, slopes))
validation_batches = (validation_x, jnp.einsum("tex,tx->te", validation_x, slopes))

state = maml.init({"w": jnp.zeros(3), "b": jnp.zeros(())}, jax.random.key(0))
state, logs = maml.step(state, training_batches, validation_batches)
```

Training batches have the leading axes `(tasks, inner_steps)`, validation batches `(tasks,)`. Use `ml.FirstOrder()` for
first-order MAML.

## Train a recurrent network on a stream that never ends

If your model carries memory from one batch to the next, write one time step for one example instead of a loss. With
`Rtrl` the gradient sees past the edge of the batch, where backpropagation has to stop.

```python
def rnn_step(params, hyperparameters, memory, now, key):
    x, y = now
    memory = jnp.tanh(params["recurrent"] @ memory + params["input"] @ x)
    return memory, jnp.mean((params["output"] @ memory - y) ** 2)


trainer = ml.train(
    training=ml.Recurrent(
        step=rnn_step,
        start=lambda params: jnp.zeros(16),
        time=ml.Steps(count=10),
        examples=ml.EachAlone(count=8),
        through_time=ml.Rtrl(),
        memory=ml.GoesOn(),
    ),
    inner=ml.Sgd(learning_rate=0.01, weight_decay=0.0, momentum=0.0),
)

recurrent_key, input_key, output_key = jax.random.split(jax.random.key(4), 3)
state = trainer.init(
    {
        "recurrent": 0.1 * jax.random.normal(recurrent_key, (16, 16)),
        "input": 0.1 * jax.random.normal(input_key, (16, 3)),
        "output": 0.1 * jax.random.normal(output_key, (2, 16)),
    },
    jax.random.key(0),
)
for window in range(3):
    x = jax.random.normal(jax.random.key(window), (8, 10, 3))
    state, logs = trainer.step(state, (x, x[..., :2]))
```

The same model can go into `tune_while_training`.

## How the gradient travels

| choice | what it does |
|---|---|
| `Backprop()` | ordinary backpropagation through the steps that are run together |
| `Rtrl()` | exact, forward in time, cheap for a few learned numbers |
| `Uoro(...)` | noisy but right on average, with very little memory |
| `Measured(...)` | a forward rule with finite differences instead of second derivatives |
| `Changed(...)` | a forward rule with damping or averaging |

Every name has a help text with its arguments: `help(ml.tune_while_training)`.

## Build your own

Both functions above are made from smaller parts, which you can put together yourself:
[Building programs from terms](docs/terms.md).

## Papers

- D. J. Im, C. Savin and K. Cho, [Online hyperparameter optimization by real-time recurrent
  learning](https://arxiv.org/abs/2102.07813), 2021. The idea behind `tune_while_training`.
- C. Finn, P. Abbeel and S. Levine, [Model-Agnostic Meta-Learning for Fast Adaptation of Deep
  Networks](https://arxiv.org/abs/1703.03400), 2017. The algorithm behind `learn_the_start`.
- G. S. H. Cruttwell, B. Gavranović, N. Ghani, P. Wilson and F. Zanasi, [Deep Learning with Parametric
  Lenses](https://arxiv.org/abs/2404.00408), 2024. The mathematics the library is built on.

## Experiments and tests

Clone the repository, then set `SCRATCH` to a folder with room for data, logs and checkpoints:

```
pip install -e ".[runner,test]"
export SCRATCH=/path/to/folder
python examples/experiments/main_local.py trial=RNN32_BASELINE_TRIAL args.cache_dir=$HOME/jax_cache
cd src && python -m pytest tests
```

## License

MIT
