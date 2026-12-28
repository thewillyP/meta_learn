from collections.abc import Mapping
import jax

from ..choices.activations import Softmax, Tanh, activation
from ..choices.initializers import Constant, Zeros
from ..choices.norms import NoNorm
from ..choices.starters import Fresh, Stored
from ..data.streams import DataStream, FromRun
from ..data.pools import AnyRows, Part, Pool, Split
from ..environment.shared_gradient import SummedInside
from ..language.term import Term
from ..library.layers import gru, lstm, rnn
from ..library.wiring import drop, log
from ..reports.reports import PlotReporter
from ..runner.run import Sampler
from .inputs import flat_image
from .names import RESETS
from .setups import held_out_pass

RNN_LAYER_WEIGHTS = frozenset({"W", "U", "b"})
RNN_LAYER_CARRIED = frozenset({"h"})
GRU_LAYER_WEIGHTS = frozenset({"gru"})
GRU_LAYER_CARRIED = frozenset({"h"})
LSTM_LAYER_WEIGHTS = frozenset({"lstm"})
LSTM_LAYER_CARRIED = frozenset({"h", "cell"})


def rnn_layer(n_in: int, hidden: int) -> Term[jax.Array, jax.Array]:
    return rnn(
        n_in=n_in,
        n=hidden,
        act=Tanh(),
        w_rec="W",
        w_in="U",
        offset="b",
        normalization=("ln", NoNorm()),
        time_constant=("alpha", Constant(1.0)),
        hidden=("h", Zeros(), Stored()),
    )


def gru_layer(n_in: int, hidden: int) -> Term[jax.Array, jax.Array]:
    return gru(
        n_in=n_in,
        n=hidden,
        use_bias=True,
        weights="gru",
        time_constant=("alpha", Constant(1.0)),
        hidden=("h", Zeros(), Stored()),
    )


def lstm_layer(n_in: int, hidden: int) -> Term[jax.Array, jax.Array]:
    return lstm(
        n_in=n_in,
        n=hidden,
        use_bias=True,
        weights="lstm",
        time_constant=("alpha", Constant(1.0)),
        hidden=("h", Zeros(), Stored()),
        memory=("cell", Zeros(), Stored()),
    )


def row_states(
    layer: Term[jax.Array, jax.Array],
    name: str,
    columns: int,
    rows: int,
) -> Term[tuple[()], jax.Array]:
    return (
        flat_image(
            name=name,
            image_shape=(1, 1, columns),
            pixels=columns,
        )
        >> layer
    ).scan(
        to_scan=frozenset({name}),
        length=rows,
    )


def row_trace_sampler(
    layer: Term[jax.Array, jax.Array],
    readout: Term[jax.Array, jax.Array],
    name: str,
    columns: int,
    rows: int,
    classes: int,
    samples: int,
    weights: frozenset[str],
    carried: frozenset[str],
    pool: Pool,
    padding: Mapping[str, float],
    times_per_run: int,
) -> Sampler:
    return Sampler(
        program=held_out_pass(
            body=(
                (
                    row_states(layer=layer, name=name, columns=columns, rows=rows)
                    >> readout.batch(
                        to_map=frozenset(),
                        size=rows,
                        shared_gradient=SummedInside(),
                    )
                    >> activation(Softmax())
                ).batch(
                    to_map=carried | {name},
                    size=samples,
                    shared_gradient=SummedInside(),
                )
                >> log("prediction")
                >> drop()
            ),
            trained=(weights, Fresh()),
            to_reset=carried,
            prng=RESETS,
            own=carried | {name, "prediction", RESETS},
            prefix="trace_",
        ),
        streams=(
            DataStream(
                pool=Part(
                    split=Split(
                        of=pool,
                        parts={"trace_": samples},
                        cut=AnyRows(),
                        seed=0,
                    ),
                    name="trace_",
                ),
                prefix="trace_",
                shuffle=False,
                padding=padding,
                picking=(),
                seed=FromRun(),
            ),
        ),
        times_per_run=times_per_run,
        new_draws_each_time=True,
        reporter=PlotReporter(
            title="rnn_predictions",
            log="trace_prediction",
            x_label="row read",
            y_label="probability",
            line_names=tuple(str(digit) for digit in range(classes)),
        ),
    )
