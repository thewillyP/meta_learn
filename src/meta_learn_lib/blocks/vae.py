from collections.abc import Mapping
from dataclasses import dataclass
from functools import reduce
from itertools import accumulate, pairwise
from operator import rshift
import jax

from ..choices.activations import Relu, activation
from ..choices.initializers import Constant, LecunNormal, Zeros
from ..choices.norms import GroupNorm
from ..choices.priors import GaussianPrior
from ..choices.reductions import PerExample
from ..choices.starters import Fresh
from ..data.datasets import Grid, Pixels, PriorDraws, Quantile
from ..data.streams import DataStream, FromRun
from ..data.pools import AnyRows, Examples, Part, Pool, Split
from ..environment.shared_gradient import SummedInside
from ..language.term import Term
from ..library.layers import bias, conv2d, conv_transpose2d, gaussian_sample, linear, norm, source, weighted
from ..library.losses import kl_gaussian, masked_mean, squared_error
from ..library.wiring import add, copy, drop, fst, halves, identity, interpolate, log, paired, reshape
from ..reports.disentanglement import Metric
from ..reports.reports import (
    DisentanglementReporter,
    GridDeformationReporter,
    GridReporter,
    ImageReporter,
    LabelledGridReporter,
    UmapReporter,
)
from ..runner.run import Sampler
from ..utility.util import prefixed
from .names import LOSS, RESETS
from .setups import held_out_pass

VAE_MAPPED = frozenset({"image", "noise"})
VAE_CARRIED = frozenset[str]()
VAE_OWN = VAE_MAPPED | {LOSS, "reconstruction", "kl", RESETS}
VAE_HELD_OUT_OWN = VAE_OWN | {"beta"}


@dataclass(frozen=True)
class Vae:
    latent: int
    image: Term[tuple[()], jax.Array]
    encoder: Term[jax.Array, jax.Array]
    decoder: Term[jax.Array, jax.Array]
    weights: frozenset[str]


def strided_vae(
    latent: int,
    image_channels: int,
    image_size: int,
    encoder_channels: tuple[int, ...],
    decoder_channels: tuple[int, ...],
) -> Vae:
    kernel, stride, padding = 3, 2, 1

    def conv_out_size(size: int) -> int:
        return (size + 2 * padding - kernel) // stride + 1

    def conv_transpose_kernel_for_target(size: int, target: int) -> tuple[int, int]:
        difference = target - (size - 1) * stride + 2 * padding
        for transpose_kernel in (3, 4):
            for output_padding in range(stride):
                if transpose_kernel + output_padding == difference:
                    return transpose_kernel, output_padding
        raise ValueError(f"no kernel and output padding take size {size} to {target}")

    def norm_and_relu(channels: int, weights: str) -> Term[jax.Array, jax.Array]:
        return norm(
            n=channels,
            layer=(weights, GroupNorm(groups=channels // 4, epsilon=1e-5, channelwise_affine=True)),
        ) >> activation(Relu())

    def down(layer: int, c_in: int, c_out: int) -> Term[jax.Array, jax.Array]:
        return conv2d(
            c_in=c_in,
            c_out=c_out,
            kernel_size=kernel,
            stride=stride,
            padding=padding,
            use_bias=True,
            weights=f"encoder_conv{layer}",
        ) >> norm_and_relu(channels=c_out, weights=f"encoder_norm{layer}")

    def up(layer: int, c_in: int, c_out: int, size: int, target: int) -> Term[jax.Array, jax.Array]:
        transpose_kernel, output_padding = conv_transpose_kernel_for_target(size, target)
        return conv_transpose2d(
            c_in=c_in,
            c_out=c_out,
            kernel_size=transpose_kernel,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            use_bias=True,
            weights=f"decoder_convT{layer}",
        )

    sizes = tuple(accumulate(encoder_channels, lambda size, _: conv_out_size(size), initial=image_size))
    code_channels, code_size = encoder_channels[-1], sizes[-1]
    code_entries = code_channels * code_size * code_size

    downs = [
        down(layer, c_in, c_out)
        for layer, (c_in, c_out) in enumerate(pairwise((image_channels, *encoder_channels)), start=1)
    ]
    *hidden_ups, last_up = [
        up(layer, c_in, c_out, size, target)
        for layer, ((c_in, c_out), (size, target)) in enumerate(
            zip(
                pairwise((code_channels, *decoder_channels, image_channels)),
                pairwise(reversed(sizes)),
                strict=True,
            ),
            start=1,
        )
    ]
    normed_ups = [
        hidden_up >> norm_and_relu(channels=channels, weights=f"decoder_norm{layer}")
        for layer, (hidden_up, channels) in enumerate(zip(hidden_ups, decoder_channels, strict=True), start=1)
    ]
    return Vae(
        latent=latent,
        image=source(name="image", shape=(image_channels, image_size, image_size)),
        encoder=(
            reduce(rshift, downs)
            >> reshape((-1,))
            >> linear(n_in=code_entries, n=2 * latent, weights=("encoder_out", LecunNormal()))
            >> bias(shape=(2 * latent,), offset=("encoder_out_bias", Zeros()))
        ),
        decoder=(
            linear(n_in=latent, n=code_entries, weights=("decoder_proj", LecunNormal()))
            >> bias(shape=(code_entries,), offset=("decoder_proj_bias", Zeros()))
            >> reshape((code_channels, code_size, code_size))
            >> reduce(rshift, [*normed_ups, last_up])
        ),
        weights=frozenset(
            {"encoder_out", "encoder_out_bias", "decoder_proj", "decoder_proj_bias"}
            | {f"encoder_conv{layer}" for layer, _ in enumerate(downs, start=1)}
            | {f"encoder_norm{layer}" for layer, _ in enumerate(downs, start=1)}
            | {f"decoder_convT{layer}" for layer, _ in enumerate([*normed_ups, last_up], start=1)}
            | {f"decoder_norm{layer}" for layer, _ in enumerate(normed_ups, start=1)}
        ),
    )


def vae_reconstruction_and_kl(
    vae: Vae,
    prior: GaussianPrior,
    unlabeled_mask: float,
) -> Term[tuple[()], tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]]:
    reconstruction = paired(
        main=gaussian_sample("noise") >> vae.decoder,
        other=vae.image,
    ) >> squared_error(
        mask_value=unlabeled_mask,
        reduction=PerExample(),
    )
    divergence = paired(
        main=identity(),
        other=vae.image,
    ) >> kl_gaussian(
        prior=prior,
        mask_value=unlabeled_mask,
        reduction=PerExample(),
    )
    return vae.image >> vae.encoder >> halves() >> copy() >> (reconstruction @ divergence)


def weighted_elbo(
    beta: float,
) -> Term[tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]], jax.Array]:
    return (
        (masked_mean() >> log("reconstruction")) @ (masked_mean() >> log("kl") >> weighted(("beta", Constant(beta))))
    ) >> add()


def vae_latent_mean(vae: Vae) -> Term[tuple[()], jax.Array]:
    return vae.image >> vae.encoder >> halves() >> fst()


def vae_labelled_code(
    vae: Vae,
    label_shape: tuple[int, ...],
) -> Term[tuple[()], tuple[jax.Array, jax.Array]]:
    return paired(
        main=vae_latent_mean(vae=vae),
        other=source(name="label", shape=label_shape),
    )


def vae_prior_sampler(
    vae: Vae,
    prior: GaussianPrior,
    samples: int,
    pixels: Pixels,
    unlabeled_mask: float,
    times_per_run: int,
) -> Sampler:
    return Sampler(
        program=held_out_pass(
            body=(
                (
                    source(
                        name="z",
                        shape=(vae.latent,),
                    )
                    >> vae.decoder
                ).batch(
                    to_map=frozenset({"z"}),
                    size=samples,
                    shared_gradient=SummedInside(),
                )
                >> log("prediction")
                >> drop()
            ),
            trained=(vae.weights, Fresh()),
            to_reset=VAE_CARRIED,
            prng=RESETS,
            own=frozenset({"z", "prediction", RESETS}),
            prefix="prior_",
        ),
        streams=(
            DataStream(
                pool=Examples(
                    dataset=PriorDraws(
                        prior=prior,
                        shape=(vae.latent,),
                        count=samples,
                        seed=0,
                    ),
                    names=("z",),
                ),
                prefix="prior_",
                shuffle=False,
                padding={"z": unlabeled_mask},
                picking=(),
                seed=FromRun(),
            ),
        ),
        times_per_run=times_per_run,
        new_draws_each_time=True,
        reporter=ImageReporter(
            title="vae_samples",
            log="prior_prediction",
            pixels=pixels,
        ),
    )


def vae_latent_sampler(
    vae: Vae,
    label_shape: tuple[int, ...],
    samples: int,
    pool: Pool,
    title: str,
    padding: Mapping[str, float],
    times_per_run: int,
) -> Sampler:
    return Sampler(
        program=held_out_pass(
            body=(
                vae_labelled_code(vae=vae, label_shape=label_shape).batch(
                    to_map=frozenset({"image", "label"}),
                    size=samples,
                    shared_gradient=SummedInside(),
                )
                >> (log("prediction") @ log("label"))
                >> drop()
            ),
            trained=(vae.weights, Fresh()),
            to_reset=VAE_CARRIED,
            prng=RESETS,
            own=frozenset({"image", "label", "prediction", RESETS}),
            prefix="latent_",
        ),
        streams=(
            DataStream(
                pool=Part(
                    split=Split(
                        of=pool,
                        parts={"latent_": samples},
                        cut=AnyRows(),
                        seed=42,
                    ),
                    name="latent_",
                ),
                prefix="latent_",
                shuffle=False,
                padding=padding,
                picking=(),
                seed=FromRun(),
            ),
        ),
        times_per_run=times_per_run,
        new_draws_each_time=False,
        reporter=UmapReporter(
            title=title,
            points="latent_prediction",
            labels="latent_label",
        ),
    )


def vae_grid_sampler(
    vae: Vae,
    prior: GaussianPrior,
    per_axis: int,
    pixels: Pixels,
    unlabeled_mask: float,
    times_per_run: int,
) -> Sampler:
    return Sampler(
        program=held_out_pass(
            body=(
                paired(
                    main=source(name="z", shape=(vae.latent,)) >> vae.decoder,
                    other=source(name="z", shape=(vae.latent,)),
                ).batch(
                    to_map=frozenset({"z"}),
                    size=per_axis**vae.latent,
                    shared_gradient=SummedInside(),
                )
                >> (log("prediction") @ log("point"))
                >> drop()
            ),
            trained=(vae.weights, Fresh()),
            to_reset=VAE_CARRIED,
            prng=RESETS,
            own=frozenset({"z", "prediction", "point", RESETS}),
            prefix="grid_",
        ),
        streams=(
            DataStream(
                pool=Examples(
                    dataset=Grid(
                        dimensions=vae.latent,
                        low=0.05,
                        high=0.95,
                        per_axis=per_axis,
                        spacing=Quantile(prior=prior),
                    ),
                    names=("z",),
                ),
                prefix="grid_",
                shuffle=False,
                padding={"z": unlabeled_mask},
                picking=(),
                seed=FromRun(),
            ),
        ),
        times_per_run=times_per_run,
        new_draws_each_time=False,
        reporter=LabelledGridReporter(
            title="vae_grid",
            images="grid_prediction",
            points="grid_point",
            rows=per_axis,
            columns=per_axis,
            row_label="z0",
            column_label="z1",
            pixels=pixels,
        ),
    )


def vae_interpolation_sampler(
    vae: Vae,
    pairs: int,
    steps: int,
    pool: Pool,
    pixels: Pixels,
    padding: Mapping[str, float],
    times_per_run: int,
) -> Sampler:
    ends = Split(
        of=pool,
        parts={"from_": pairs, "to_": pairs},
        cut=AnyRows(),
        seed=42,
    )
    return Sampler(
        program=held_out_pass(
            body=(
                (
                    paired(
                        main=vae_latent_mean(vae=vae).rename(
                            prefixed(
                                names=frozenset({"image"}),
                                prefix="from_",
                            )
                        ),
                        other=vae_latent_mean(vae=vae).rename(
                            prefixed(
                                names=frozenset({"image"}),
                                prefix="to_",
                            )
                        ),
                    )
                    >> interpolate(steps=steps)
                    >> vae.decoder.batch(
                        to_map=frozenset(),
                        size=steps,
                        shared_gradient=SummedInside(),
                    )
                ).batch(
                    to_map=frozenset({"from_image", "to_image"}),
                    size=pairs,
                    shared_gradient=SummedInside(),
                )
                >> log("prediction")
                >> drop()
            ),
            trained=(vae.weights, Fresh()),
            to_reset=VAE_CARRIED,
            prng=RESETS,
            own=frozenset({"from_image", "to_image", "prediction", RESETS}),
            prefix="interp_",
        ),
        streams=(
            DataStream(
                pool=Part(split=ends, name="from_"),
                prefix="interp_from_",
                shuffle=False,
                padding=padding,
                picking=(),
                seed=FromRun(),
            ),
            DataStream(
                pool=Part(split=ends, name="to_"),
                prefix="interp_to_",
                shuffle=False,
                padding=padding,
                picking=(),
                seed=FromRun(),
            ),
        ),
        times_per_run=times_per_run,
        new_draws_each_time=False,
        reporter=GridReporter(
            title="vae_interp",
            images="interp_prediction",
            rows=1,
            columns=steps,
            pixels=pixels,
        ),
    )


def vae_disentanglement_sampler(
    vae: Vae,
    label_shape: tuple[int, ...],
    samples: int,
    pool: Pool,
    title: str,
    metrics: Mapping[str, Metric],
    padding: Mapping[str, float],
    times_per_run: int,
) -> Sampler:
    return Sampler(
        program=held_out_pass(
            body=(
                vae_labelled_code(vae=vae, label_shape=label_shape).batch(
                    to_map=frozenset({"image", "label"}),
                    size=samples,
                    shared_gradient=SummedInside(),
                )
                >> (log("prediction") @ log("label"))
                >> drop()
            ),
            trained=(vae.weights, Fresh()),
            to_reset=VAE_CARRIED,
            prng=RESETS,
            own=frozenset({"image", "label", "prediction", RESETS}),
            prefix="codes_",
        ),
        streams=(
            DataStream(
                pool=Part(
                    split=Split(
                        of=pool,
                        parts={"codes_": samples},
                        cut=AnyRows(),
                        seed=42,
                    ),
                    name="codes_",
                ),
                prefix="codes_",
                shuffle=False,
                padding=padding,
                picking=(),
                seed=FromRun(),
            ),
        ),
        times_per_run=times_per_run,
        new_draws_each_time=False,
        reporter=DisentanglementReporter(
            title=title,
            points="codes_prediction",
            factors="codes_label",
            metrics=metrics,
        ),
    )


def vae_deformation_sampler(
    vae: Vae,
    per_axis: int,
    pool: Pool,
    label_names: tuple[str, str],
    padding: Mapping[str, float],
    times_per_run: int,
) -> Sampler:
    return Sampler(
        program=held_out_pass(
            body=(
                vae_labelled_code(vae=vae, label_shape=(2,)).batch(
                    to_map=frozenset({"image", "label"}),
                    size=per_axis**2,
                    shared_gradient=SummedInside(),
                )
                >> (log("prediction") @ log("label"))
                >> drop()
            ),
            trained=(vae.weights, Fresh()),
            to_reset=VAE_CARRIED,
            prng=RESETS,
            own=frozenset({"image", "label", "prediction", RESETS}),
            prefix="deform_",
        ),
        streams=(
            DataStream(
                pool=pool,
                prefix="deform_",
                shuffle=False,
                padding=padding,
                picking=(),
                seed=FromRun(),
            ),
        ),
        times_per_run=times_per_run,
        new_draws_each_time=False,
        reporter=GridDeformationReporter(
            title="vae_latent_grid",
            points="deform_prediction",
            labels="deform_label",
            per_axis=per_axis,
            x_label="z0",
            y_label="z1",
            label_names=label_names,
        ),
    )
