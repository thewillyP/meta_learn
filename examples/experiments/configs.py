import math
from dataclasses import replace

from meta_learn_lib.blocks.classifiers import *
from meta_learn_lib.blocks.data import *
from meta_learn_lib.blocks.evaluations import *
from meta_learn_lib.blocks.feedforward import *
from meta_learn_lib.blocks.inner_steps import *
from meta_learn_lib.blocks.inputs import *
from meta_learn_lib.blocks.labels import *
from meta_learn_lib.blocks.memscan import *
from meta_learn_lib.blocks.meta_gradients import *
from meta_learn_lib.blocks.names import *
from meta_learn_lib.blocks.readouts import *
from meta_learn_lib.blocks.rnn import *
from meta_learn_lib.blocks.setups import *
from meta_learn_lib.blocks.vae import *
from meta_learn_lib.choices.activations import *
from meta_learn_lib.choices.clips import *
from meta_learn_lib.choices.cuts import *
from meta_learn_lib.choices.influence_clips import *
from meta_learn_lib.choices.initializers import *
from meta_learn_lib.choices.momenta import *
from meta_learn_lib.choices.parametrizations import *
from meta_learn_lib.choices.priors import *
from meta_learn_lib.choices.products import *
from meta_learn_lib.choices.starters import *
from meta_learn_lib.choices.step_changes import *
from meta_learn_lib.choices.summaries import *
from meta_learn_lib.data.constants import *
from meta_learn_lib.data.datasets import *
from meta_learn_lib.data.streams import *
from meta_learn_lib.data.pools import *
from meta_learn_lib.environment.reset_schedule import *
from meta_learn_lib.environment.shared_gradient import *
from meta_learn_lib.library.layers import *
from meta_learn_lib.library.learning_rules import *
from meta_learn_lib.library.losses import *
from meta_learn_lib.library.optimizers import *
from meta_learn_lib.library.reparametrizations import *
from meta_learn_lib.library.wiring import *
from meta_learn_lib.logs.logs import *
from meta_learn_lib.logs.storage import Amazon, Disk, R2
from meta_learn_lib.reports.disentanglement import *
from meta_learn_lib.runner.run import *

LABEL_MASK = -1.0
UNLABELED_MASK = -100.0
SCRATCH = "${oc.env:SCRATCH}"
DATA_ROOT = "${SCRATCH}/datasets/data"
LOG_ROOT = "${SCRATCH}/offline_logs"
LOG_SERVER = Disk()
CHECKPOINT_ROOT = "${SCRATCH}/datasets/checkpoints"
CHECKPOINTS_PER_RUN = 0
PICTURES_PER_RUN = 5

RNN32_ROWS = 28
RNN32_COLUMNS = 28
RNN32_CLASSES = 10
RNN32_HIDDEN = 32
RNN32_TRAIN_BATCH = 100
RNN32_VALIDATION_BATCH = 100
RNN32_TRAIN_POOL = 50_000
RNN32_VALIDATION_POOL = 10_000
RNN32_TEST_POOL = 10_000
RNN32_TEST_BATCH = 100
RNN32_TRACE_SAMPLES = 8
RNN32_WEIGHTS = RNN_LAYER_WEIGHTS | READOUT_WEIGHTS
RNN32_CARRIED = RNN_LAYER_CARRIED
RNN32_MAPPED = RNN32_CARRIED | {"x", "tgt"}
RNN32_OWN = RNN32_MAPPED | PASS_OWN | {"clip"}
RNN32_META_TARGETS = frozenset({"lr"})

rnn32_layer = rnn_layer(
    n_in=RNN32_COLUMNS,
    hidden=RNN32_HIDDEN,
)
rnn32_readout = linear_readout(
    n_in=RNN32_HIDDEN,
    classes=RNN32_CLASSES,
)
rnn32_features = (
    row_states(
        layer=rnn32_layer,
        name="x",
        columns=RNN32_COLUMNS,
        rows=RNN32_ROWS,
    )
    >> last()
)
rnn32_example = classifier(
    features=rnn32_features,
    readout=rnn32_readout,
    target="tgt",
    label_mask=LABEL_MASK,
    labels=Integers(),
)
rnn32_training = batched_loss(
    example=rnn32_example,
    mapped=RNN32_MAPPED,
    size=RNN32_TRAIN_BATCH,
    shared_gradient=SummedInside(),
    reduce=log_accuracy() >> masked_mean(),
).reparam(
    gradient_clip(
        names=RNN32_WEIGHTS,
        kind=HardClip(1.0),
        memory="clip",
    )
)
rnn32_validation = batched_loss(
    example=rnn32_example,
    mapped=RNN32_MAPPED,
    size=RNN32_VALIDATION_BATCH,
    shared_gradient=SummedInside(),
    reduce=log_accuracy() >> masked_mean(),
).reparam(
    gradient_clip(
        names=RNN32_WEIGHTS,
        kind=HardClip(1.0),
        memory="clip",
    )
)
rnn32_test = batched_loss(
    example=rnn32_example,
    mapped=RNN32_MAPPED,
    size=RNN32_TEST_BATCH,
    shared_gradient=SummedInside(),
    reduce=log_accuracy() >> masked_mean(),
)
rnn32_inner = sgd(
    trained=(RNN32_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(0.001)),
    weight_decay=("wd", Constant(0.00001)),
    momentum=("mom", Constant(0.0)),
    optstate="opt",
)
rnn32_meta = projected(
    opt=gradient_logged(
        opt=adam(
            trained=(RNN32_META_TARGETS, Fresh()),
            learning_rate=("meta_lr", Constant(0.0001)),
            weight_decay=("meta_wd", Constant(0.0)),
            momentum=("meta_mom", Constant(0.95)),
            b2=0.9999,
            eps=1e-8,
            eps_root=0.0,
            optstate="meta_opt",
        ),
        logs=(("hypergradient", Values()),),
    ),
    names=RNN32_META_TARGETS,
    low=0.0,
    high=math.inf,
)
oho_rnn32 = oho(
    training=rnn32_training,
    validation=rnn32_validation,
    test=rnn32_test,
    weights=RNN32_WEIGHTS,
    train_to_reset=RNN32_CARRIED,
    validation_to_reset=RNN32_CARRIED,
    test_to_reset=RNN32_CARRIED,
    train_own=RNN32_OWN,
    validation_own=RNN32_OWN,
    test_own=RNN32_OWN,
    targets=RNN32_META_TARGETS,
    parametrization=Unchanged(),
    inner=rnn32_inner,
    inner_steps=Once(),
    rule=finite_difference(
        rule=changed(
            rule=rtrl(
                targets=RNN32_META_TARGETS,
                states=RNN32_WEIGHTS,
                influence="influence_of_lr",
            ),
            changes=(
                Damped(mu=1e-4),
                Mixed(beta=0.01),
            ),
        ),
        epsilon=1e-3,
        step=Relative(),
    ),
    after_step=influence_observed(
        influence="influence_of_lr",
        targets=RNN32_META_TARGETS,
        logs=(("influence_norm", L2()),),
    ),
    meta_gradient=PlainGradient(),
    meta=rnn32_meta,
)
rnn32_baseline = baseline(
    training=rnn32_training,
    validation=rnn32_validation,
    test=rnn32_test,
    weights=RNN32_WEIGHTS,
    train_to_reset=RNN32_CARRIED,
    validation_to_reset=RNN32_CARRIED,
    test_to_reset=RNN32_CARRIED,
    train_own=RNN32_OWN,
    validation_own=RNN32_OWN,
    test_own=RNN32_OWN,
    learner=rnn32_inner,
)
rnn32_train_data = Mnist(
    train=True,
    pixels=MNIST_NORMALIZED,
    cut=Patches(height=1, width=RNN32_COLUMNS),
    spurious_pixel=False,
)
rnn32_train_stream, rnn32_validation_stream, rnn32_test_stream = image_file_streams(
    dataset=rnn32_train_data,
    names=("x", "tgt"),
    sizes=(RNN32_TRAIN_POOL, RNN32_VALIDATION_POOL),
    test_size=RNN32_TEST_POOL,
    seed=1,
    padding={"x": UNLABELED_MASK, "tgt": LABEL_MASK},
    test_seed=Fixed(seed=0),
)
OHO_RNN32 = Experiment(
    program=oho_rnn32,
    streams=(rnn32_train_stream, rnn32_validation_stream, rnn32_test_stream),
    root=DATA_ROOT,
    steps_per_call=500,
    calls=100,
    global_seed=14,
    parameter_seed=1,
    loader_seed=1,
    prefetch_buffer_size=2,
    loader_workers=0,
    must_stay_finite=frozenset({TRAIN_LOSS}),
    checkpoints_per_run=CHECKPOINTS_PER_RUN,
    checkpoint_root=CHECKPOINT_ROOT,
    log_every=1,
    log_title="train",
    logs=(
        Hdf5Log(directory=LOG_ROOT, server=LOG_SERVER),
        PointsLog(directory=LOG_ROOT, server=LOG_SERVER),
    ),
    samplers=(
        row_trace_sampler(
            layer=rnn32_layer,
            readout=rnn32_readout,
            name="x",
            columns=RNN32_COLUMNS,
            rows=RNN32_ROWS,
            classes=RNN32_CLASSES,
            samples=RNN32_TRACE_SAMPLES,
            weights=RNN32_WEIGHTS,
            carried=RNN32_CARRIED,
            pool=Examples(dataset=rnn32_train_data, names=("x", "tgt")),
            padding={"x": UNLABELED_MASK, "tgt": LABEL_MASK},
            times_per_run=PICTURES_PER_RUN,
        ),
    ),
)
OHO_RNN32_EVALUATIONS = evaluated_once(
    training=OHO_RNN32,
    example=rnn32_example,
    mapped=RNN32_MAPPED,
    batch=RNN32_TEST_BATCH,
    reduce=log_accuracy() >> masked_mean(),
    to_reset=RNN32_CARRIED,
    own=RNN32_OWN,
    sets=(
        WholeSet(stream=rnn32_train_stream, size=RNN32_TRAIN_POOL),
        WholeSet(stream=rnn32_validation_stream, size=RNN32_VALIDATION_POOL),
        WholeSet(stream=rnn32_test_stream, size=RNN32_TEST_POOL),
    ),
)
OHO_RNN32_TRIAL = Trial(
    training=OHO_RNN32,
    evaluations=OHO_RNN32_EVALUATIONS,
)
RNN32_BASELINE_TRIAL = Trial(
    training=replace(
        OHO_RNN32,
        program=rnn32_baseline,
    ),
    evaluations=OHO_RNN32_EVALUATIONS,
)

BARE_WEIGHTS = RNN32_WEIGHTS
BARE_CARRIED = RNN32_CARRIED
BARE_OWN = RNN32_MAPPED | PASS_OWN | {"clip"}
BARE_META_TARGETS = frozenset({"lr"})

bare_clip = gradient_clip(
    names=BARE_WEIGHTS,
    kind=NoClip(),
    memory="clip",
)
bare_training = batched_loss(
    example=rnn32_example,
    mapped=RNN32_MAPPED,
    size=RNN32_TRAIN_BATCH,
    shared_gradient=SummedInside(),
    reduce=log_accuracy() >> masked_mean(),
).reparam(bare_clip)
bare_validation = batched_loss(
    example=rnn32_example,
    mapped=RNN32_MAPPED,
    size=RNN32_VALIDATION_BATCH,
    shared_gradient=SummedInside(),
    reduce=log_accuracy() >> masked_mean(),
).reparam(bare_clip)
bare_test = batched_loss(
    example=rnn32_example,
    mapped=RNN32_MAPPED,
    size=RNN32_TEST_BATCH,
    shared_gradient=SummedInside(),
    reduce=log_accuracy() >> masked_mean(),
)
bare_inner = sgd(
    trained=(BARE_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(0.01)),
    weight_decay=("wd", Constant(0.0)),
    momentum=("mom", Constant(0.0)),
    optstate="opt",
)
bare_meta = projected(
    opt=gradient_logged(
        opt=sgd(
            trained=(BARE_META_TARGETS, Fresh()),
            learning_rate=("meta_lr", Constant(0.00001)),
            weight_decay=("meta_wd", Constant(0.0)),
            momentum=("meta_mom", Constant(0.0)),
            optstate="meta_opt",
        ),
        logs=(("hypergradient", Values()),),
    ),
    names=BARE_META_TARGETS,
    low=0.0,
    high=math.inf,
)
oho_rnn_bare = oho(
    training=bare_training,
    validation=bare_validation,
    test=bare_test,
    weights=BARE_WEIGHTS,
    train_to_reset=BARE_CARRIED,
    validation_to_reset=BARE_CARRIED,
    test_to_reset=BARE_CARRIED,
    train_own=BARE_OWN,
    validation_own=BARE_OWN,
    test_own=BARE_OWN,
    targets=BARE_META_TARGETS,
    parametrization=Unchanged(),
    inner=bare_inner,
    inner_steps=Once(),
    rule=column_clipped(
        rule=rtrl(
            targets=BARE_META_TARGETS,
            states=BARE_WEIGHTS,
            influence="influence_of_lr",
        ),
        limit=0.9999,
        vectors=10,
    ),
    after_step=influence_observed(
        influence="influence_of_lr",
        targets=BARE_META_TARGETS,
        logs=(("influence_norm", L2()),),
    ),
    meta_gradient=PlainGradient(),
    meta=bare_meta,
)
OHO_RNN_BARE = Experiment(
    program=oho_rnn_bare,
    streams=(rnn32_train_stream, rnn32_validation_stream, rnn32_test_stream),
    root=DATA_ROOT,
    steps_per_call=500,
    calls=10,
    global_seed=14,
    parameter_seed=1,
    loader_seed=1,
    prefetch_buffer_size=2,
    loader_workers=0,
    must_stay_finite=frozenset({TRAIN_LOSS}),
    checkpoints_per_run=CHECKPOINTS_PER_RUN,
    checkpoint_root=CHECKPOINT_ROOT,
    log_every=1,
    log_title="oho_rnn_bare",
    logs=(
        Hdf5Log(directory=LOG_ROOT, server=LOG_SERVER),
        PointsLog(directory=LOG_ROOT, server=LOG_SERVER),
    ),
    samplers=(),
)
OHO_RNN_BARE_EVALUATIONS = evaluated_once(
    training=OHO_RNN_BARE,
    example=rnn32_example,
    mapped=RNN32_MAPPED,
    batch=RNN32_TEST_BATCH,
    reduce=log_accuracy() >> masked_mean(),
    to_reset=BARE_CARRIED,
    own=BARE_OWN,
    sets=(
        WholeSet(stream=rnn32_train_stream, size=RNN32_TRAIN_POOL),
        WholeSet(stream=rnn32_validation_stream, size=RNN32_VALIDATION_POOL),
        WholeSet(stream=rnn32_test_stream, size=RNN32_TEST_POOL),
    ),
)
OHO_RNN_BARE_TRIAL = Trial(
    training=OHO_RNN_BARE,
    evaluations=OHO_RNN_BARE_EVALUATIONS,
)
rnn_bare_baseline = baseline(
    training=bare_training,
    validation=bare_validation,
    test=bare_test,
    weights=BARE_WEIGHTS,
    train_to_reset=BARE_CARRIED,
    validation_to_reset=BARE_CARRIED,
    test_to_reset=BARE_CARRIED,
    train_own=BARE_OWN,
    validation_own=BARE_OWN,
    test_own=BARE_OWN,
    learner=bare_inner,
)
RNN_BARE_BASELINE_TRIAL = Trial(
    training=replace(
        OHO_RNN_BARE,
        program=rnn_bare_baseline,
    ),
    evaluations=OHO_RNN_BARE_EVALUATIONS,
)

bare_validation_outputs = classifier_outputs(
    features=rnn32_features,
    readout=rnn32_readout,
    target="tgt",
    labels=Integers(),
).batch(
    to_map=RNN32_MAPPED,
    size=RNN32_VALIDATION_BATCH,
    shared_gradient=SummedInside(),
)
bare_validation_loss = (
    classifier_scores(
        label_mask=LABEL_MASK,
        labels=Integers(),
    ).batch(
        to_map=frozenset(),
        size=RNN32_VALIDATION_BATCH,
        shared_gradient=SummedAfter(),
    )
    >> log_accuracy()
    >> masked_mean()
    >> log(LOSS)
)
bare_natural_meta = gradient_logged(
    opt=sgd(
        trained=(BARE_META_TARGETS, Fresh()),
        learning_rate=("meta_lr", Constant(0.001)),
        weight_decay=("meta_wd", Constant(0.0)),
        momentum=("meta_mom", Constant(0.0)),
        optstate="meta_opt",
    ),
    logs=(("natural_gradient", Values()),),
)
oho_rnn_bare_natural = oho(
    training=bare_training,
    validation=bare_validation_outputs.reparam(bare_clip) >> bare_validation_loss,
    test=bare_test,
    weights=BARE_WEIGHTS,
    train_to_reset=BARE_CARRIED,
    validation_to_reset=BARE_CARRIED,
    test_to_reset=BARE_CARRIED,
    train_own=BARE_OWN,
    validation_own=BARE_OWN,
    test_own=BARE_OWN,
    targets=BARE_META_TARGETS,
    parametrization=Exp(),
    inner=bare_inner,
    inner_steps=Once(),
    rule=column_clipped(
        rule=rtrl(
            targets=BARE_META_TARGETS,
            states=BARE_WEIGHTS,
            influence="influence_of_lr",
        ),
        limit=0.9999,
        vectors=10,
    ),
    after_step=influence_observed(
        influence="influence_of_lr",
        targets=BARE_META_TARGETS,
        logs=(("influence_norm", L2()),),
    ),
    meta_gradient=NaturalGradient(
        damping=0.00001,
        outputs=bare_validation_outputs,
        loss=bare_validation_loss,
    ),
    meta=bare_natural_meta,
)
OHO_RNN_BARE_NATURAL_TRIAL = Trial(
    training=replace(
        OHO_RNN_BARE,
        program=oho_rnn_bare_natural,
    ),
    evaluations=OHO_RNN_BARE_EVALUATIONS,
)

VAE_LATENT = 2
VAE_PRIOR = GaussianPrior(mu=0.0, log_var=0.0)
VAE_TRAIN_BATCH = 1000
VAE_VALIDATION_BATCH = 1000
VAE_TRAIN_POOL = 50_000
VAE_VALIDATION_POOL = 10_000
VAE_TEST_POOL = 10_000
VAE_TEST_BATCH = 1000
VAE_PRIOR_SAMPLES = 8
VAE_LATENT_SAMPLES = 512
VAE_GRID_PER_AXIS = 10
VAE_INTERPOLATION_PAIRS = 4
VAE_INTERPOLATION_STEPS = 10
VAE_DISENTANGLEMENT_SAMPLES = 10_000
VAE_META_TARGETS = frozenset({"beta", "lr", "wd"})
VAE_PADDING = {"image": UNLABELED_MASK, "label": LABEL_MASK}

vae_network = strided_vae(
    latent=VAE_LATENT,
    image_channels=1,
    image_size=28,
    encoder_channels=(32, 64, 128),
    decoder_channels=(64, 32),
)
VAE_WEIGHTS = vae_network.weights
vae_example = vae_reconstruction_and_kl(
    vae=vae_network,
    prior=VAE_PRIOR,
    unlabeled_mask=UNLABELED_MASK,
)
vae_elbo = weighted_elbo(beta=1.0)
vae_training = batched_loss(
    example=vae_example,
    mapped=VAE_MAPPED,
    size=VAE_TRAIN_BATCH,
    shared_gradient=SummedInside(),
    reduce=vae_elbo,
)
vae_validation = batched_loss(
    example=vae_example,
    mapped=VAE_MAPPED,
    size=VAE_VALIDATION_BATCH,
    shared_gradient=SummedInside(),
    reduce=vae_elbo,
)
vae_test = batched_loss(
    example=vae_example,
    mapped=VAE_MAPPED,
    size=VAE_TEST_BATCH,
    shared_gradient=SummedInside(),
    reduce=vae_elbo,
)
vae_learner = sgd(
    trained=(VAE_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(0.0003)),
    weight_decay=("wd", Constant(0.0)),
    momentum=("mom", Constant(0.0)),
    optstate="opt",
)
vae_baseline = baseline(
    training=vae_training,
    validation=vae_validation,
    test=vae_test,
    weights=VAE_WEIGHTS,
    train_to_reset=VAE_CARRIED,
    validation_to_reset=VAE_CARRIED,
    test_to_reset=VAE_CARRIED,
    train_own=VAE_OWN,
    validation_own=VAE_OWN,
    test_own=VAE_OWN,
    learner=vae_learner,
)
vae_train_data = Mnist(
    train=True,
    pixels=MNIST_NORMALIZED,
    cut=Whole(),
    spurious_pixel=False,
)
vae_train_stream, vae_validation_stream, vae_test_stream = image_file_streams(
    dataset=vae_train_data,
    names=("image", "label"),
    sizes=(VAE_TRAIN_POOL, VAE_VALIDATION_POOL),
    test_size=VAE_TEST_POOL,
    seed=1,
    padding={"image": UNLABELED_MASK, "label": LABEL_MASK},
    test_seed=Fixed(seed=0),
)
VAE_BASELINE = Experiment(
    program=vae_baseline,
    streams=(vae_train_stream, vae_validation_stream, vae_test_stream),
    root=DATA_ROOT,
    steps_per_call=50,
    calls=2_000,
    global_seed=42,
    parameter_seed=1,
    loader_seed=1,
    prefetch_buffer_size=2,
    loader_workers=0,
    must_stay_finite=frozenset({TRAIN_LOSS}),
    checkpoints_per_run=CHECKPOINTS_PER_RUN,
    checkpoint_root=CHECKPOINT_ROOT,
    log_every=1,
    log_title="vae_baseline",
    logs=(
        Hdf5Log(directory=LOG_ROOT, server=LOG_SERVER),
        PointsLog(directory=LOG_ROOT, server=LOG_SERVER),
    ),
    samplers=(
        vae_prior_sampler(
            vae=vae_network,
            prior=VAE_PRIOR,
            samples=VAE_PRIOR_SAMPLES,
            pixels=vae_train_data.pixels,
            unlabeled_mask=UNLABELED_MASK,
            times_per_run=PICTURES_PER_RUN,
        ),
        vae_latent_sampler(
            vae=vae_network,
            label_shape=(),
            samples=VAE_LATENT_SAMPLES,
            pool=vae_train_stream.pool,
            title="train_vae_latent",
            padding=VAE_PADDING,
            times_per_run=PICTURES_PER_RUN,
        ),
        vae_latent_sampler(
            vae=vae_network,
            label_shape=(),
            samples=VAE_LATENT_SAMPLES,
            pool=vae_validation_stream.pool,
            title="val_vae_latent",
            padding=VAE_PADDING,
            times_per_run=PICTURES_PER_RUN,
        ),
        vae_latent_sampler(
            vae=vae_network,
            label_shape=(),
            samples=VAE_LATENT_SAMPLES,
            pool=vae_test_stream.pool,
            title="test_vae_latent",
            padding=VAE_PADDING,
            times_per_run=PICTURES_PER_RUN,
        ),
        vae_grid_sampler(
            vae=vae_network,
            prior=VAE_PRIOR,
            per_axis=VAE_GRID_PER_AXIS,
            pixels=vae_train_data.pixels,
            unlabeled_mask=UNLABELED_MASK,
            times_per_run=PICTURES_PER_RUN,
        ),
        vae_interpolation_sampler(
            vae=vae_network,
            pairs=VAE_INTERPOLATION_PAIRS,
            steps=VAE_INTERPOLATION_STEPS,
            pool=Examples(dataset=vae_train_data, names=("image", "label")),
            pixels=vae_train_data.pixels,
            padding=VAE_PADDING,
            times_per_run=PICTURES_PER_RUN,
        ),
        vae_disentanglement_sampler(
            vae=vae_network,
            label_shape=(),
            samples=VAE_DISENTANGLEMENT_SAMPLES,
            pool=vae_train_stream.pool,
            title="train_disentanglement",
            metrics={"tc": GaussianTotalCorrelation()},
            padding=VAE_PADDING,
            times_per_run=200,
        ),
        vae_disentanglement_sampler(
            vae=vae_network,
            label_shape=(),
            samples=VAE_DISENTANGLEMENT_SAMPLES,
            pool=vae_validation_stream.pool,
            title="val_disentanglement",
            metrics={"tc": GaussianTotalCorrelation()},
            padding=VAE_PADDING,
            times_per_run=200,
        ),
        vae_disentanglement_sampler(
            vae=vae_network,
            label_shape=(),
            samples=VAE_DISENTANGLEMENT_SAMPLES,
            pool=vae_test_stream.pool,
            title="test_disentanglement",
            metrics={"tc": GaussianTotalCorrelation()},
            padding=VAE_PADDING,
            times_per_run=200,
        ),
    ),
)
VAE_BASELINE_EVALUATIONS = evaluated_once(
    training=VAE_BASELINE,
    example=vae_example,
    mapped=VAE_MAPPED,
    batch=VAE_TEST_BATCH,
    reduce=vae_elbo,
    to_reset=VAE_CARRIED,
    own=VAE_OWN,
    sets=(
        WholeSet(stream=vae_train_stream, size=VAE_TRAIN_POOL),
        WholeSet(stream=vae_validation_stream, size=VAE_VALIDATION_POOL),
        WholeSet(stream=vae_test_stream, size=VAE_TEST_POOL),
    ),
)
VAE_BASELINE_TRIAL = Trial(
    training=VAE_BASELINE,
    evaluations=VAE_BASELINE_EVALUATIONS,
)

vae_oho_elbo = weighted_elbo(beta=0.00001)
vae_oho_inner = sgd(
    trained=(VAE_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(0.00001)),
    weight_decay=("wd", Constant(0.00001)),
    momentum=("mom", Constant(0.0)),
    optstate="opt",
)
vae_oho_meta = projected(
    opt=gradient_logged(
        opt=exponentiated_gradient_descent(
            trained=(VAE_META_TARGETS, Fresh()),
            learning_rate=("meta_lr", Constant(0.001)),
            weight_decay=("meta_wd", Constant(0.0)),
            momentum=("meta_mom", Constant(0.9)),
            momentum_kind=AdamMoments(
                b2=0.999,
                eps=1e-8,
                eps_root=0.0,
            ),
            optstate="meta_opt",
        ),
        logs=(("hypergradient", Values()),),
    ),
    names=VAE_META_TARGETS,
    low=0.0,
    high=math.inf,
)
oho_vae = oho(
    training=batched_loss(
        example=vae_example,
        mapped=VAE_MAPPED,
        size=VAE_TRAIN_BATCH,
        shared_gradient=SummedInside(),
        reduce=vae_oho_elbo,
    ),
    validation=vae_validation,
    test=vae_test,
    weights=VAE_WEIGHTS,
    train_to_reset=VAE_CARRIED,
    validation_to_reset=VAE_CARRIED,
    test_to_reset=VAE_CARRIED,
    train_own=VAE_OWN,
    validation_own=VAE_HELD_OUT_OWN,
    test_own=VAE_HELD_OUT_OWN,
    targets=VAE_META_TARGETS,
    parametrization=Unchanged(),
    inner=vae_oho_inner,
    inner_steps=Once(),
    rule=finite_difference(
        rule=changed(
            rule=rtrl(
                targets=VAE_META_TARGETS,
                states=VAE_WEIGHTS,
                influence="influence_of_hyperparameters",
            ),
            changes=(
                Damped(mu=1e-3),
                Mixed(beta=0.1),
            ),
        ),
        epsilon=1e-3,
        step=Relative(),
    ),
    after_step=influence_observed(
        influence="influence_of_hyperparameters",
        targets=VAE_META_TARGETS,
        logs=(("influence_norm", L2()),),
    ),
    meta_gradient=PlainGradient(),
    meta=vae_oho_meta,
)
OHO_VAE = replace(
    VAE_BASELINE,
    program=oho_vae,
    log_title="oho_vae",
)
OHO_VAE_EVALUATIONS = evaluated_once(
    training=OHO_VAE,
    example=vae_example,
    mapped=VAE_MAPPED,
    batch=VAE_TEST_BATCH,
    reduce=vae_elbo,
    to_reset=VAE_CARRIED,
    own=VAE_HELD_OUT_OWN,
    sets=(
        WholeSet(stream=vae_train_stream, size=VAE_TRAIN_POOL),
        WholeSet(stream=vae_validation_stream, size=VAE_VALIDATION_POOL),
        WholeSet(stream=vae_test_stream, size=VAE_TEST_POOL),
    ),
)
OHO_VAE_TRIAL = Trial(
    training=OHO_VAE,
    evaluations=OHO_VAE_EVALUATIONS,
)

SOS_GRID_SIZE = 28
SOS_HOLE = Region(x_low=6.0, x_high=22.0, y_low=6.0, y_high=22.0)
SOS_WHOLE = Region(x_low=0.0, x_high=28.0, y_low=0.0, y_high=28.0)
SOS_PADDING = {"image": UNLABELED_MASK, "label": LABEL_MASK}
SOS_PRIOR_SAMPLES = 16
SOS_GRID_PER_AXIS = 10
SOS_DISENTANGLEMENT_METRICS = {
    "mig": MutualInformationGap(bins=20),
    "modularity": Modularity(bins=20),
    "tc": GaussianTotalCorrelation(),
}

sos_train_data = Sos(
    grid_size=SOS_GRID_SIZE,
    sigma_x=1.0,
    sigma_y=1.0,
    centers=Outside(region=SOS_HOLE, count=VAE_TRAIN_POOL),
    seed=0,
)
sos_validation_data = replace(
    sos_train_data,
    centers=Inside(region=SOS_HOLE, count=VAE_VALIDATION_POOL),
    seed=1,
)
sos_test_data = replace(
    sos_train_data,
    centers=Everywhere(count=VAE_TEST_POOL),
    seed=2,
)
sos_train_stream, sos_validation_stream, sos_test_stream = three_streams(
    train=Examples(dataset=sos_train_data, names=("image", "label")),
    validation=Examples(dataset=sos_validation_data, names=("image", "label")),
    test=Examples(dataset=sos_test_data, names=("image", "label")),
    shuffle=True,
    padding=SOS_PADDING,
    picking=(),
    test_seed=Fixed(seed=0),
)
sos_learner = sgd(
    trained=(VAE_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(0.1)),
    weight_decay=("wd", Constant(0.0)),
    momentum=("mom", Constant(0.0)),
    optstate="opt",
)
sos_baseline = baseline(
    training=vae_training.reparam(
        gradient_clip(
            names=VAE_WEIGHTS,
            kind=HardClip(1.0),
            memory="clip",
        )
    ),
    validation=vae_validation,
    test=vae_test,
    weights=VAE_WEIGHTS,
    train_to_reset=VAE_CARRIED,
    validation_to_reset=VAE_CARRIED,
    test_to_reset=VAE_CARRIED,
    train_own=VAE_OWN | {"clip"},
    validation_own=VAE_OWN,
    test_own=VAE_OWN,
    learner=sos_learner,
)
SOS_BASELINE = replace(
    VAE_BASELINE,
    program=sos_baseline,
    streams=(sos_train_stream, sos_validation_stream, sos_test_stream),
    calls=1_000,
    log_title="sos_baseline",
    samplers=(
        vae_prior_sampler(
            vae=vae_network,
            prior=VAE_PRIOR,
            samples=SOS_PRIOR_SAMPLES,
            pixels=Raw(),
            unlabeled_mask=UNLABELED_MASK,
            times_per_run=PICTURES_PER_RUN,
        ),
        vae_latent_sampler(
            vae=vae_network,
            label_shape=(2,),
            samples=VAE_LATENT_SAMPLES,
            pool=sos_train_stream.pool,
            title="train_vae_latent",
            padding=SOS_PADDING,
            times_per_run=PICTURES_PER_RUN,
        ),
        vae_latent_sampler(
            vae=vae_network,
            label_shape=(2,),
            samples=VAE_LATENT_SAMPLES,
            pool=sos_validation_stream.pool,
            title="val_vae_latent",
            padding=SOS_PADDING,
            times_per_run=PICTURES_PER_RUN,
        ),
        vae_latent_sampler(
            vae=vae_network,
            label_shape=(2,),
            samples=VAE_LATENT_SAMPLES,
            pool=sos_test_stream.pool,
            title="test_vae_latent",
            padding=SOS_PADDING,
            times_per_run=PICTURES_PER_RUN,
        ),
        vae_deformation_sampler(
            vae=vae_network,
            per_axis=SOS_GRID_PER_AXIS,
            pool=Examples(
                dataset=replace(
                    sos_train_data,
                    centers=OnGrid(region=SOS_WHOLE, per_axis=SOS_GRID_PER_AXIS),
                ),
                names=("image", "label"),
            ),
            label_names=("cx", "cy"),
            padding=SOS_PADDING,
            times_per_run=PICTURES_PER_RUN,
        ),
        vae_disentanglement_sampler(
            vae=vae_network,
            label_shape=(2,),
            samples=VAE_DISENTANGLEMENT_SAMPLES,
            pool=sos_train_stream.pool,
            title="train_disentanglement",
            metrics=SOS_DISENTANGLEMENT_METRICS,
            padding=SOS_PADDING,
            times_per_run=100,
        ),
        vae_disentanglement_sampler(
            vae=vae_network,
            label_shape=(2,),
            samples=VAE_DISENTANGLEMENT_SAMPLES,
            pool=sos_validation_stream.pool,
            title="val_disentanglement",
            metrics=SOS_DISENTANGLEMENT_METRICS,
            padding=SOS_PADDING,
            times_per_run=100,
        ),
        vae_disentanglement_sampler(
            vae=vae_network,
            label_shape=(2,),
            samples=VAE_DISENTANGLEMENT_SAMPLES,
            pool=sos_test_stream.pool,
            title="test_disentanglement",
            metrics=SOS_DISENTANGLEMENT_METRICS,
            padding=SOS_PADDING,
            times_per_run=100,
        ),
        vae_grid_sampler(
            vae=vae_network,
            prior=VAE_PRIOR,
            per_axis=VAE_GRID_PER_AXIS,
            pixels=Raw(),
            unlabeled_mask=UNLABELED_MASK,
            times_per_run=PICTURES_PER_RUN,
        ),
        vae_interpolation_sampler(
            vae=vae_network,
            pairs=VAE_INTERPOLATION_PAIRS,
            steps=VAE_INTERPOLATION_STEPS,
            pool=sos_train_stream.pool,
            pixels=Raw(),
            padding=SOS_PADDING,
            times_per_run=PICTURES_PER_RUN,
        ),
    ),
)
SOS_BASELINE_EVALUATIONS = evaluated_once(
    training=SOS_BASELINE,
    example=vae_example,
    mapped=VAE_MAPPED,
    batch=VAE_TEST_BATCH,
    reduce=vae_elbo,
    to_reset=VAE_CARRIED,
    own=VAE_OWN,
    sets=(
        WholeSet(stream=sos_train_stream, size=VAE_TRAIN_POOL),
        WholeSet(stream=sos_validation_stream, size=VAE_VALIDATION_POOL),
        WholeSet(stream=sos_test_stream, size=VAE_TEST_POOL),
    ),
)
SOS_BASELINE_TRIAL = Trial(
    training=SOS_BASELINE,
    evaluations=SOS_BASELINE_EVALUATIONS,
)
sos_oho_elbo = weighted_elbo(beta=1.0)
sos_oho_validation_elbo = weighted_elbo(beta=1.0)
sos_oho_inner = sgd(
    trained=(VAE_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(0.1)),
    weight_decay=("wd", Constant(0.000001)),
    momentum=("mom", Constant(0.0)),
    optstate="opt",
)
sos_oho_meta = projected(
    opt=gradient_logged(
        opt=adam(
            trained=(VAE_META_TARGETS, Fresh()),
            learning_rate=("meta_lr", Constant(0.0001)),
            weight_decay=("meta_wd", Constant(0.0)),
            momentum=("meta_mom", Constant(0.99)),
            b2=0.999,
            eps=1e-8,
            eps_root=0.0,
            optstate="meta_opt",
        ),
        logs=(("hypergradient", Values()),),
    ),
    names=VAE_META_TARGETS,
    low=0.0,
    high=math.inf,
)
oho_sos = oho(
    training=batched_loss(
        example=vae_example,
        mapped=VAE_MAPPED,
        size=VAE_TRAIN_BATCH,
        shared_gradient=SummedInside(),
        reduce=sos_oho_elbo,
    ).reparam(
        gradient_clip(
            names=VAE_WEIGHTS,
            kind=HardClip(1.0),
            memory="clip",
        )
    ),
    validation=batched_loss(
        example=vae_example,
        mapped=VAE_MAPPED,
        size=VAE_VALIDATION_BATCH,
        shared_gradient=SummedInside(),
        reduce=sos_oho_validation_elbo,
    ),
    test=vae_test,
    weights=VAE_WEIGHTS,
    train_to_reset=VAE_CARRIED,
    validation_to_reset=VAE_CARRIED,
    test_to_reset=VAE_CARRIED,
    train_own=VAE_OWN | {"clip"},
    validation_own=VAE_HELD_OUT_OWN,
    test_own=VAE_HELD_OUT_OWN,
    targets=VAE_META_TARGETS,
    parametrization=Unchanged(),
    inner=sos_oho_inner,
    inner_steps=Once(),
    rule=finite_difference(
        rule=changed(
            rule=rtrl(
                targets=VAE_META_TARGETS,
                states=VAE_WEIGHTS,
                influence="influence_of_hyperparameters",
            ),
            changes=(
                Damped(mu=1e-4),
                Mixed(beta=0.1),
            ),
        ),
        epsilon=1e-3,
        step=Relative(),
    ),
    after_step=influence_observed(
        influence="influence_of_hyperparameters",
        targets=VAE_META_TARGETS,
        logs=(("influence_norm", L2()),),
    ),
    meta_gradient=PlainGradient(),
    meta=sos_oho_meta,
)
OHO_SOS = replace(
    SOS_BASELINE,
    program=oho_sos,
    log_title="oho_sos",
)
OHO_SOS_EVALUATIONS = evaluated_once(
    training=OHO_SOS,
    example=vae_example,
    mapped=VAE_MAPPED,
    batch=VAE_TEST_BATCH,
    reduce=vae_elbo,
    to_reset=VAE_CARRIED,
    own=VAE_HELD_OUT_OWN,
    sets=(
        WholeSet(stream=sos_train_stream, size=VAE_TRAIN_POOL),
        WholeSet(stream=sos_validation_stream, size=VAE_VALIDATION_POOL),
        WholeSet(stream=sos_test_stream, size=VAE_TEST_POOL),
    ),
)
OHO_SOS_TRIAL = Trial(
    training=OHO_SOS,
    evaluations=OHO_SOS_EVALUATIONS,
)

LOWCAP_POOL = 50_000
LOWCAP_HOLE = Region(x_low=9.0, x_high=19.0, y_low=9.0, y_high=19.0)
LOWCAP_HOLE_LEFT = Region(x_low=9.0, x_high=14.0, y_low=9.0, y_high=19.0)
LOWCAP_HOLE_RIGHT = Region(x_low=14.0, x_high=19.0, y_low=9.0, y_high=19.0)

lowcap_train_stream, lowcap_validation_stream, lowcap_test_stream = three_streams(
    train=Examples(
        dataset=replace(sos_train_data, centers=Outside(region=LOWCAP_HOLE, count=LOWCAP_POOL)),
        names=("image", "label"),
    ),
    validation=Examples(
        dataset=replace(sos_validation_data, centers=Inside(region=LOWCAP_HOLE_LEFT, count=LOWCAP_POOL)),
        names=("image", "label"),
    ),
    test=Examples(
        dataset=replace(sos_test_data, centers=Inside(region=LOWCAP_HOLE_RIGHT, count=LOWCAP_POOL)),
        names=("image", "label"),
    ),
    shuffle=True,
    padding=SOS_PADDING,
    picking=(),
    test_seed=Fixed(seed=0),
)
lowcap_network = strided_vae(
    latent=VAE_LATENT,
    image_channels=1,
    image_size=28,
    encoder_channels=(64, 128, 256),
    decoder_channels=(16, 8),
)
LOWCAP_WEIGHTS = lowcap_network.weights
lowcap_example = vae_reconstruction_and_kl(
    vae=lowcap_network,
    prior=VAE_PRIOR,
    unlabeled_mask=UNLABELED_MASK,
)
lowcap_elbo = weighted_elbo(beta=1.0)
lowcap_held_out_elbo = weighted_elbo(beta=0.0)
lowcap_inner = sgd(
    trained=(LOWCAP_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(0.00001)),
    weight_decay=("wd", Constant(0.000001)),
    momentum=("mom", Constant(0.0)),
    optstate="opt",
)
lowcap_meta = projected(
    opt=gradient_logged(
        opt=adam(
            trained=(VAE_META_TARGETS, Fresh()),
            learning_rate=("meta_lr", Constant(0.0001)),
            weight_decay=("meta_wd", Constant(0.0)),
            momentum=("meta_mom", Constant(0.9)),
            b2=0.999,
            eps=1e-8,
            eps_root=0.0,
            optstate="meta_opt",
        ),
        logs=(("hypergradient", Values()),),
    ),
    names=VAE_META_TARGETS,
    low=0.0,
    high=math.inf,
)
sos_beta_oho_lowcap_dec = oho(
    training=batched_loss(
        example=lowcap_example,
        mapped=VAE_MAPPED,
        size=VAE_TRAIN_BATCH,
        shared_gradient=SummedInside(),
        reduce=lowcap_elbo,
    ).reparam(
        gradient_clip(
            names=LOWCAP_WEIGHTS,
            kind=HardClip(1.0),
            memory="clip",
        )
    ),
    validation=batched_loss(
        example=lowcap_example,
        mapped=VAE_MAPPED,
        size=VAE_VALIDATION_BATCH,
        shared_gradient=SummedInside(),
        reduce=lowcap_held_out_elbo,
    ),
    test=batched_loss(
        example=lowcap_example,
        mapped=VAE_MAPPED,
        size=VAE_TEST_BATCH,
        shared_gradient=SummedInside(),
        reduce=lowcap_held_out_elbo,
    ),
    weights=LOWCAP_WEIGHTS,
    train_to_reset=VAE_CARRIED,
    validation_to_reset=VAE_CARRIED,
    test_to_reset=VAE_CARRIED,
    train_own=VAE_OWN | {"clip"},
    validation_own=VAE_HELD_OUT_OWN,
    test_own=VAE_HELD_OUT_OWN,
    targets=VAE_META_TARGETS,
    parametrization=Unchanged(),
    inner=lowcap_inner,
    inner_steps=Once(),
    rule=changed(
        rule=rtrl(
            targets=VAE_META_TARGETS,
            states=LOWCAP_WEIGHTS,
            influence="influence_of_hyperparameters",
        ),
        changes=(
            Damped(mu=1e-4),
            Mixed(beta=0.1),
        ),
    ),
    after_step=influence_observed(
        influence="influence_of_hyperparameters",
        targets=VAE_META_TARGETS,
        logs=(("influence_norm", L2()),),
    ),
    meta_gradient=PlainGradient(),
    meta=lowcap_meta,
)
SOS_BETA_OHO_LOWCAP_DEC = replace(
    SOS_BASELINE,
    program=sos_beta_oho_lowcap_dec,
    streams=(lowcap_train_stream, lowcap_validation_stream, lowcap_test_stream),
    log_title="sos_beta_oho_lowcap_dec",
    samplers=(
        vae_prior_sampler(
            vae=lowcap_network,
            prior=VAE_PRIOR,
            samples=SOS_PRIOR_SAMPLES,
            pixels=Raw(),
            unlabeled_mask=UNLABELED_MASK,
            times_per_run=PICTURES_PER_RUN,
        ),
        vae_latent_sampler(
            vae=lowcap_network,
            label_shape=(2,),
            samples=VAE_LATENT_SAMPLES,
            pool=lowcap_train_stream.pool,
            title="train_vae_latent",
            padding=SOS_PADDING,
            times_per_run=PICTURES_PER_RUN,
        ),
        vae_latent_sampler(
            vae=lowcap_network,
            label_shape=(2,),
            samples=VAE_LATENT_SAMPLES,
            pool=lowcap_validation_stream.pool,
            title="val_vae_latent",
            padding=SOS_PADDING,
            times_per_run=PICTURES_PER_RUN,
        ),
        vae_latent_sampler(
            vae=lowcap_network,
            label_shape=(2,),
            samples=VAE_LATENT_SAMPLES,
            pool=lowcap_test_stream.pool,
            title="test_vae_latent",
            padding=SOS_PADDING,
            times_per_run=PICTURES_PER_RUN,
        ),
        vae_deformation_sampler(
            vae=lowcap_network,
            per_axis=SOS_GRID_PER_AXIS,
            pool=Examples(
                dataset=replace(
                    sos_train_data,
                    centers=OnGrid(region=SOS_WHOLE, per_axis=SOS_GRID_PER_AXIS),
                ),
                names=("image", "label"),
            ),
            label_names=("cx", "cy"),
            padding=SOS_PADDING,
            times_per_run=PICTURES_PER_RUN,
        ),
        vae_disentanglement_sampler(
            vae=lowcap_network,
            label_shape=(2,),
            samples=VAE_DISENTANGLEMENT_SAMPLES,
            pool=lowcap_train_stream.pool,
            title="train_disentanglement",
            metrics=SOS_DISENTANGLEMENT_METRICS,
            padding=SOS_PADDING,
            times_per_run=100,
        ),
        vae_disentanglement_sampler(
            vae=lowcap_network,
            label_shape=(2,),
            samples=VAE_DISENTANGLEMENT_SAMPLES,
            pool=lowcap_validation_stream.pool,
            title="val_disentanglement",
            metrics=SOS_DISENTANGLEMENT_METRICS,
            padding=SOS_PADDING,
            times_per_run=100,
        ),
        vae_disentanglement_sampler(
            vae=lowcap_network,
            label_shape=(2,),
            samples=VAE_DISENTANGLEMENT_SAMPLES,
            pool=lowcap_test_stream.pool,
            title="test_disentanglement",
            metrics=SOS_DISENTANGLEMENT_METRICS,
            padding=SOS_PADDING,
            times_per_run=100,
        ),
        vae_grid_sampler(
            vae=lowcap_network,
            prior=VAE_PRIOR,
            per_axis=VAE_GRID_PER_AXIS,
            pixels=Raw(),
            unlabeled_mask=UNLABELED_MASK,
            times_per_run=PICTURES_PER_RUN,
        ),
        vae_interpolation_sampler(
            vae=lowcap_network,
            pairs=VAE_INTERPOLATION_PAIRS,
            steps=VAE_INTERPOLATION_STEPS,
            pool=lowcap_train_stream.pool,
            pixels=Raw(),
            padding=SOS_PADDING,
            times_per_run=PICTURES_PER_RUN,
        ),
    ),
)
SOS_BETA_OHO_LOWCAP_DEC_EVALUATIONS = evaluated_once(
    training=SOS_BETA_OHO_LOWCAP_DEC,
    example=lowcap_example,
    mapped=VAE_MAPPED,
    batch=VAE_TEST_BATCH,
    reduce=lowcap_held_out_elbo,
    to_reset=VAE_CARRIED,
    own=VAE_HELD_OUT_OWN,
    sets=(
        WholeSet(stream=lowcap_train_stream, size=LOWCAP_POOL),
        WholeSet(stream=lowcap_validation_stream, size=LOWCAP_POOL),
        WholeSet(stream=lowcap_test_stream, size=LOWCAP_POOL),
    ),
)
SOS_BETA_OHO_LOWCAP_DEC_TRIAL = Trial(
    training=SOS_BETA_OHO_LOWCAP_DEC,
    evaluations=SOS_BETA_OHO_LOWCAP_DEC_EVALUATIONS,
)

MEMSCAN_PIXELS = 28 * 28
MEMSCAN_SLOTS = 32
MEMSCAN_CELL = 8
MEMSCAN_CLASSES = 10
MEMSCAN_TRAIN_BATCH = 100
MEMSCAN_VALIDATION_BATCH = 100
MEMSCAN_TRAIN_POOL = 50_000
MEMSCAN_VALIDATION_POOL = 10_000
MEMSCAN_TEST_POOL = 10_000
MEMSCAN_TEST_BATCH = 100
MEMSCAN_WEIGHTS = LSTM_LAYER_WEIGHTS | READOUT_WEIGHTS
MEMSCAN_CARRIED = LSTM_LAYER_CARRIED | MEMSCAN_MEMORY
MEMSCAN_MAPPED = MEMSCAN_CARRIED | {"x", "tgt"}
MEMSCAN_OWN = MEMSCAN_MAPPED | PASS_OWN | {"clip"}

memscan_example = classifier(
    features=memscan_features(
        inner=lstm_layer(
            n_in=MEMSCAN_PIXELS + MEMSCAN_CELL,
            hidden=MEMSCAN_CELL,
        ),
        inputs=flat_image(
            name="x",
            image_shape=(1, 28, 28),
            pixels=MEMSCAN_PIXELS,
        ),
        slots=MEMSCAN_SLOTS,
        cell=MEMSCAN_CELL,
    ),
    readout=linear_readout(
        n_in=MEMSCAN_CELL,
        classes=MEMSCAN_CLASSES,
    ),
    target="tgt",
    label_mask=LABEL_MASK,
    labels=Integers(),
)
memscan_training = batched_loss(
    example=memscan_example,
    mapped=MEMSCAN_MAPPED,
    size=MEMSCAN_TRAIN_BATCH,
    shared_gradient=SummedInside(),
    reduce=log_accuracy() >> masked_mean(),
)
memscan_validation = batched_loss(
    example=memscan_example,
    mapped=MEMSCAN_MAPPED,
    size=MEMSCAN_VALIDATION_BATCH,
    shared_gradient=SummedInside(),
    reduce=log_accuracy() >> masked_mean(),
)
memscan_test = batched_loss(
    example=memscan_example,
    mapped=MEMSCAN_MAPPED,
    size=MEMSCAN_TEST_BATCH,
    shared_gradient=SummedInside(),
    reduce=log_accuracy() >> masked_mean(),
)
memscan_learner = adam(
    trained=(MEMSCAN_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(0.001)),
    weight_decay=("wd", Constant(0.00001)),
    momentum=("mom", Constant(0.9)),
    b2=0.999,
    eps=1e-8,
    eps_root=0.0,
    optstate="opt",
)
memscan_tiny = baseline(
    training=memscan_training.reparam(
        gradient_clip(
            names=MEMSCAN_WEIGHTS,
            kind=HardClip(1.0),
            memory="clip",
        )
    ),
    validation=memscan_validation,
    test=memscan_test,
    weights=MEMSCAN_WEIGHTS,
    train_to_reset=MEMSCAN_CARRIED,
    validation_to_reset=MEMSCAN_CARRIED,
    test_to_reset=MEMSCAN_CARRIED,
    train_own=MEMSCAN_OWN,
    validation_own=MEMSCAN_OWN,
    test_own=MEMSCAN_OWN,
    learner=memscan_learner,
)
memscan_train_data = Mnist(
    train=True,
    pixels=MNIST_NORMALIZED,
    cut=Whole(),
    spurious_pixel=False,
)
memscan_train_stream, memscan_validation_stream, memscan_test_stream = image_file_streams(
    dataset=memscan_train_data,
    names=("x", "tgt"),
    sizes=(MEMSCAN_TRAIN_POOL, MEMSCAN_VALIDATION_POOL),
    test_size=MEMSCAN_TEST_POOL,
    seed=1,
    padding={"x": UNLABELED_MASK, "tgt": LABEL_MASK},
    test_seed=Fixed(seed=0),
)
MEMSCAN_TINY = Experiment(
    program=memscan_tiny,
    streams=(memscan_train_stream, memscan_validation_stream, memscan_test_stream),
    root=DATA_ROOT,
    steps_per_call=500,
    calls=15,
    global_seed=14,
    parameter_seed=1,
    loader_seed=1,
    prefetch_buffer_size=2,
    loader_workers=0,
    must_stay_finite=frozenset({TRAIN_LOSS}),
    checkpoints_per_run=CHECKPOINTS_PER_RUN,
    checkpoint_root=CHECKPOINT_ROOT,
    log_every=1,
    log_title="no_oho",
    logs=(Hdf5Log(directory=LOG_ROOT, server=LOG_SERVER),),
    samplers=(),
)
MEMSCAN_TINY_EVALUATIONS = evaluated_once(
    training=MEMSCAN_TINY,
    example=memscan_example,
    mapped=MEMSCAN_MAPPED,
    batch=MEMSCAN_TEST_BATCH,
    reduce=log_accuracy() >> masked_mean(),
    to_reset=MEMSCAN_CARRIED,
    own=MEMSCAN_OWN,
    sets=(
        WholeSet(stream=memscan_train_stream, size=MEMSCAN_TRAIN_POOL),
        WholeSet(stream=memscan_validation_stream, size=MEMSCAN_VALIDATION_POOL),
        WholeSet(stream=memscan_test_stream, size=MEMSCAN_TEST_POOL),
    ),
)
MEMSCAN_TINY_TRIAL = Trial(
    training=MEMSCAN_TINY,
    evaluations=MEMSCAN_TINY_EVALUATIONS,
)

DELAY_ADD_FIRST = 15
DELAY_ADD_SECOND = 17
DELAY_ADD_HIDDEN = 32
DELAY_ADD_WINDOW = 16
DELAY_ADD_WEIGHTS = RNN_LAYER_WEIGHTS | READOUT_WEIGHTS
DELAY_ADD_RECURRENT = RNN_LAYER_WEIGHTS
DELAY_ADD_CARRIED = RNN_LAYER_CARRIED | {"influence"}
DELAY_ADD_NEVER_RESET = frozenset[str]()
DELAY_ADD_TEST_OWN = RNN_LAYER_CARRIED | {"x", "y"} | PASS_OWN
DELAY_ADD_PADDING = {"x": 0.0, "y": LABEL_MASK, "starts": 0.0}

delay_add_cell = rnn_layer(
    n_in=2,
    hidden=DELAY_ADD_HIDDEN,
)
delay_add_readout = linear_readout(
    n_in=DELAY_ADD_HIDDEN,
    classes=2,
)
delay_add_tracked = delay_add_cell.gradient(
    rtrl(
        targets=DELAY_ADD_RECURRENT,
        states=RNN_LAYER_CARRIED,
        influence="influence",
    )
)
delay_add_learner = adam(
    trained=(DELAY_ADD_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(0.001)),
    weight_decay=("wd", Constant(0.0)),
    momentum=("mom", Constant(0.9)),
    b2=0.999,
    eps=1e-8,
    eps_root=0.0,
    optstate="opt",
)

DELAY_ADD_STREAM_STEPS = 100_000
DELAY_ADD_TEST_STREAM_STEPS = 5_000
DELAY_ADD_EVALUATION_WINDOW = 1_000
DELAY_ADD_ONLINE_OWN = DELAY_ADD_CARRIED | {"x", "y"} | PASS_OWN
DELAY_ADD_ONLINE_HELD_OUT_OWN = RNN_LAYER_CARRIED | {"x", "y"} | PASS_OWN

delay_add_online_training = windowed_loss(
    losses=classifier(
        features=source(name="x", shape=(2,)) >> delay_add_tracked,
        readout=delay_add_readout,
        target="y",
        label_mask=LABEL_MASK,
        labels=Probabilities(classes=2),
    ).scan(
        to_scan=frozenset({"x", "y"}),
        length=DELAY_ADD_WINDOW,
    )
    >> log_accuracy(),
)
delay_add_online_held_out = windowed_loss(
    losses=classifier(
        features=source(name="x", shape=(2,)) >> delay_add_cell,
        readout=delay_add_readout,
        target="y",
        label_mask=LABEL_MASK,
        labels=Probabilities(classes=2),
    ).scan(
        to_scan=frozenset({"x", "y"}),
        length=DELAY_ADD_WINDOW,
    )
    >> log_accuracy(),
)
delay_add_online = baseline(
    training=delay_add_online_training,
    validation=delay_add_online_held_out,
    test=delay_add_online_held_out,
    weights=DELAY_ADD_WEIGHTS,
    train_to_reset=DELAY_ADD_NEVER_RESET,
    validation_to_reset=DELAY_ADD_NEVER_RESET,
    test_to_reset=DELAY_ADD_NEVER_RESET,
    train_own=DELAY_ADD_ONLINE_OWN,
    validation_own=DELAY_ADD_ONLINE_HELD_OUT_OWN,
    test_own=DELAY_ADD_ONLINE_HELD_OUT_OWN,
    learner=delay_add_learner,
)
delay_add_online_data = DelayAdd(
    first_delay=DELAY_ADD_FIRST,
    second_delay=DELAY_ADD_SECOND,
    stretch=1,
    bits=DELAY_ADD_STREAM_STEPS,
    count=1,
    mask_value=LABEL_MASK,
    seed=0,
)
delay_add_online_train_stream, delay_add_online_validation_stream, delay_add_online_test_stream = three_streams(
    train=Examples(dataset=delay_add_online_data, names=("x", "y")),
    validation=Examples(dataset=replace(delay_add_online_data, seed=2), names=("x", "y")),
    test=Examples(dataset=replace(delay_add_online_data, seed=1), names=("x", "y")),
    shuffle=False,
    padding=DELAY_ADD_PADDING,
    picking=(),
    test_seed=Fixed(seed=0),
)
DELAY_ADD_ONLINE = Experiment(
    program=delay_add_online,
    streams=(delay_add_online_train_stream, delay_add_online_validation_stream, delay_add_online_test_stream),
    root=DATA_ROOT,
    steps_per_call=250,
    calls=25,
    global_seed=14,
    parameter_seed=1,
    loader_seed=1,
    prefetch_buffer_size=2,
    loader_workers=0,
    must_stay_finite=frozenset({TRAIN_LOSS}),
    checkpoints_per_run=CHECKPOINTS_PER_RUN,
    checkpoint_root=CHECKPOINT_ROOT,
    log_every=1,
    log_title="train",
    logs=(
        Hdf5Log(directory=LOG_ROOT, server=LOG_SERVER),
        PointsLog(directory=LOG_ROOT, server=LOG_SERVER),
    ),
    samplers=(),
)
DELAY_ADD_ONLINE_EVALUATIONS = evaluated_once(
    training=DELAY_ADD_ONLINE,
    example=classifier(
        features=source(name="x", shape=(2,)) >> delay_add_cell,
        readout=delay_add_readout,
        target="y",
        label_mask=LABEL_MASK,
        labels=Probabilities(classes=2),
    ).scan(
        to_scan=frozenset({"x", "y"}),
        length=DELAY_ADD_EVALUATION_WINDOW,
    ),
    mapped=RNN_LAYER_CARRIED | {"x", "y"},
    batch=1,
    reduce=log_accuracy() >> masked_mean(),
    to_reset=DELAY_ADD_NEVER_RESET,
    own=DELAY_ADD_TEST_OWN,
    sets=(
        WholeSet(
            stream=delay_add_online_train_stream,
            size=math.ceil(DELAY_ADD_STREAM_STEPS / DELAY_ADD_EVALUATION_WINDOW),
        ),
        WholeSet(
            stream=delay_add_online_validation_stream,
            size=math.ceil(DELAY_ADD_STREAM_STEPS / DELAY_ADD_EVALUATION_WINDOW),
        ),
        WholeSet(
            stream=DataStream(
                pool=Examples(
                    dataset=replace(
                        delay_add_online_data,
                        bits=DELAY_ADD_TEST_STREAM_STEPS,
                        seed=1,
                    ),
                    names=("x", "y"),
                ),
                prefix=TEST_PREFIX,
                shuffle=False,
                padding=DELAY_ADD_PADDING,
                picking=(),
                seed=Fixed(seed=0),
            ),
            size=math.ceil(DELAY_ADD_TEST_STREAM_STEPS / DELAY_ADD_EVALUATION_WINDOW),
        ),
    ),
)
DELAY_ADD_ONLINE_TRIAL = Trial(
    training=DELAY_ADD_ONLINE,
    evaluations=DELAY_ADD_ONLINE_EVALUATIONS,
)

DELAY_ADD_SEQUENCE_STEPS = 100
DELAY_ADD_TRAIN_SEQUENCES = 1_000
DELAY_ADD_VALIDATION_SEQUENCES = 100
DELAY_ADD_TEST_SEQUENCES = 100
DELAY_ADD_BATCH = 10
DELAY_ADD_SEQUENCE_OWN = DELAY_ADD_ONLINE_OWN | {"starts"}
DELAY_ADD_SEQUENCE_HELD_OUT_OWN = DELAY_ADD_ONLINE_HELD_OUT_OWN | {"starts"}

delay_add_sequences_training = windowed_loss(
    losses=classifier(
        features=source(name="x", shape=(2,))
        >> delay_add_tracked.reset(
            to_reset=DELAY_ADD_CARRIED,
            prng=RESETS,
            schedule=Flagged(name="starts"),
        ),
        readout=delay_add_readout,
        target="y",
        label_mask=LABEL_MASK,
        labels=Probabilities(classes=2),
    )
    .scan(
        to_scan=frozenset({"x", "y", "starts"}),
        length=DELAY_ADD_WINDOW,
    )
    .batch(
        to_map=DELAY_ADD_CARRIED | {"x", "y", "starts"},
        size=DELAY_ADD_BATCH,
        shared_gradient=SummedInside(),
    )
    >> log_accuracy(),
)
delay_add_sequences_held_out = windowed_loss(
    losses=classifier(
        features=source(name="x", shape=(2,))
        >> delay_add_cell.reset(
            to_reset=RNN_LAYER_CARRIED,
            prng=RESETS,
            schedule=Flagged(name="starts"),
        ),
        readout=delay_add_readout,
        target="y",
        label_mask=LABEL_MASK,
        labels=Probabilities(classes=2),
    )
    .scan(
        to_scan=frozenset({"x", "y", "starts"}),
        length=DELAY_ADD_WINDOW,
    )
    .batch(
        to_map=RNN_LAYER_CARRIED | {"x", "y", "starts"},
        size=DELAY_ADD_BATCH,
        shared_gradient=SummedInside(),
    )
    >> log_accuracy(),
)
delay_add_sequences = baseline(
    training=delay_add_sequences_training,
    validation=delay_add_sequences_held_out,
    test=delay_add_sequences_held_out,
    weights=DELAY_ADD_WEIGHTS,
    train_to_reset=DELAY_ADD_NEVER_RESET,
    validation_to_reset=DELAY_ADD_NEVER_RESET,
    test_to_reset=DELAY_ADD_NEVER_RESET,
    train_own=DELAY_ADD_SEQUENCE_OWN,
    validation_own=DELAY_ADD_SEQUENCE_HELD_OUT_OWN,
    test_own=DELAY_ADD_SEQUENCE_HELD_OUT_OWN,
    learner=delay_add_learner,
)
delay_add_sequence_data = replace(
    delay_add_online_data,
    bits=DELAY_ADD_SEQUENCE_STEPS,
    count=DELAY_ADD_TRAIN_SEQUENCES,
)
delay_add_sequence_validation_data = replace(
    delay_add_sequence_data,
    count=DELAY_ADD_VALIDATION_SEQUENCES,
    seed=2,
)
delay_add_sequence_test_data = replace(
    delay_add_sequence_data,
    count=DELAY_ADD_TEST_SEQUENCES,
    seed=1,
)
delay_add_sequences_train_stream, delay_add_sequences_validation_stream, delay_add_sequences_test_stream = (
    three_streams(
        train=WithStarts(
            of=Examples(dataset=delay_add_sequence_data, names=("x", "y")),
            along="x",
            name="starts",
        ),
        validation=WithStarts(
            of=Examples(dataset=delay_add_sequence_validation_data, names=("x", "y")),
            along="x",
            name="starts",
        ),
        test=WithStarts(
            of=Examples(dataset=delay_add_sequence_test_data, names=("x", "y")),
            along="x",
            name="starts",
        ),
        shuffle=True,
        padding=DELAY_ADD_PADDING,
        picking=(),
        test_seed=Fixed(seed=0),
    )
)
DELAY_ADD_SEQUENCES = Experiment(
    program=delay_add_sequences,
    streams=(delay_add_sequences_train_stream, delay_add_sequences_validation_stream, delay_add_sequences_test_stream),
    root=DATA_ROOT,
    steps_per_call=70,
    calls=100,
    global_seed=14,
    parameter_seed=1,
    loader_seed=1,
    prefetch_buffer_size=2,
    loader_workers=0,
    must_stay_finite=frozenset({TRAIN_LOSS}),
    checkpoints_per_run=CHECKPOINTS_PER_RUN,
    checkpoint_root=CHECKPOINT_ROOT,
    log_every=1,
    log_title="train",
    logs=(
        Hdf5Log(directory=LOG_ROOT, server=LOG_SERVER),
        PointsLog(directory=LOG_ROOT, server=LOG_SERVER),
    ),
    samplers=(),
)
DELAY_ADD_SEQUENCES_EVALUATIONS = evaluated_once(
    training=DELAY_ADD_SEQUENCES,
    example=classifier(
        features=source(name="x", shape=(2,)) >> delay_add_cell,
        readout=delay_add_readout,
        target="y",
        label_mask=LABEL_MASK,
        labels=Probabilities(classes=2),
    ).scan(
        to_scan=frozenset({"x", "y"}),
        length=DELAY_ADD_SEQUENCE_STEPS,
    ),
    mapped=RNN_LAYER_CARRIED | {"x", "y"},
    batch=DELAY_ADD_TEST_SEQUENCES,
    reduce=log_accuracy() >> masked_mean(),
    to_reset=RNN_LAYER_CARRIED,
    own=DELAY_ADD_TEST_OWN,
    sets=(
        WholeSet(stream=delay_add_sequences_train_stream, size=DELAY_ADD_TRAIN_SEQUENCES),
        WholeSet(stream=delay_add_sequences_validation_stream, size=DELAY_ADD_VALIDATION_SEQUENCES),
        WholeSet(stream=delay_add_sequences_test_stream, size=DELAY_ADD_TEST_SEQUENCES),
    ),
)
DELAY_ADD_SEQUENCES_TRIAL = Trial(
    training=DELAY_ADD_SEQUENCES,
    evaluations=DELAY_ADD_SEQUENCES_EVALUATIONS,
)

MLP_IMAGE = (1, 28, 28)
MLP_PIXELS = 28 * 28
MLP_HIDDEN = 128
MLP_CLASSES = 10
MLP_TRAIN_BATCH = 100
MLP_VALIDATION_BATCH = 100
MLP_TRAIN_POOL = 50_000
MLP_VALIDATION_POOL = 10_000
MLP_TEST_POOL = 10_000
MLP_TEST_BATCH = 100
MLP_WEIGHTS = TWO_LAYER_WEIGHTS | READOUT_WEIGHTS
MLP_CARRIED = FEEDFORWARD_CARRIED
MLP_MAPPED = MLP_CARRIED | {"x", "tgt"}
MLP_OWN = MLP_MAPPED | PASS_OWN

mlp_example = classifier(
    features=flat_image(
        name="x",
        image_shape=MLP_IMAGE,
        pixels=MLP_PIXELS,
    )
    >> two_layer_network(
        n_in=MLP_PIXELS,
        hidden=MLP_HIDDEN,
        act=Tanh(),
    ),
    readout=linear_readout(
        n_in=MLP_HIDDEN,
        classes=MLP_CLASSES,
    ),
    target="tgt",
    label_mask=LABEL_MASK,
    labels=Integers(),
)
mlp_training = batched_loss(
    example=mlp_example,
    mapped=MLP_MAPPED,
    size=MLP_TRAIN_BATCH,
    shared_gradient=SummedInside(),
    reduce=log_accuracy() >> masked_mean(),
)
mlp_validation = batched_loss(
    example=mlp_example,
    mapped=MLP_MAPPED,
    size=MLP_VALIDATION_BATCH,
    shared_gradient=SummedInside(),
    reduce=log_accuracy() >> masked_mean(),
)
mlp_test = batched_loss(
    example=mlp_example,
    mapped=MLP_MAPPED,
    size=MLP_TEST_BATCH,
    shared_gradient=SummedInside(),
    reduce=log_accuracy() >> masked_mean(),
)
mlp_learner = adam(
    trained=(MLP_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(0.001)),
    weight_decay=("wd", Constant(0.0)),
    momentum=("mom", Constant(0.9)),
    b2=0.999,
    eps=1e-8,
    eps_root=0.0,
    optstate="opt",
)
mlp_baseline = baseline(
    training=mlp_training,
    validation=mlp_validation,
    test=mlp_test,
    weights=MLP_WEIGHTS,
    train_to_reset=MLP_CARRIED,
    validation_to_reset=MLP_CARRIED,
    test_to_reset=MLP_CARRIED,
    train_own=MLP_OWN,
    validation_own=MLP_OWN,
    test_own=MLP_OWN,
    learner=mlp_learner,
)
mlp_train_data = Mnist(
    train=True,
    pixels=MNIST_NORMALIZED,
    cut=Whole(),
    spurious_pixel=False,
)
mlp_train_stream, mlp_validation_stream, mlp_test_stream = image_file_streams(
    dataset=mlp_train_data,
    names=("x", "tgt"),
    sizes=(MLP_TRAIN_POOL, MLP_VALIDATION_POOL),
    test_size=MLP_TEST_POOL,
    seed=1,
    padding={"x": UNLABELED_MASK, "tgt": LABEL_MASK},
    test_seed=Fixed(seed=0),
)
MLP_BASELINE = Experiment(
    program=mlp_baseline,
    streams=(mlp_train_stream, mlp_validation_stream, mlp_test_stream),
    root=DATA_ROOT,
    steps_per_call=500,
    calls=10,
    global_seed=14,
    parameter_seed=1,
    loader_seed=1,
    prefetch_buffer_size=2,
    loader_workers=0,
    must_stay_finite=frozenset({TRAIN_LOSS}),
    checkpoints_per_run=CHECKPOINTS_PER_RUN,
    checkpoint_root=CHECKPOINT_ROOT,
    log_every=1,
    log_title="mlp_baseline",
    logs=(
        Hdf5Log(directory=LOG_ROOT, server=LOG_SERVER),
        PointsLog(directory=LOG_ROOT, server=LOG_SERVER),
    ),
    samplers=(),
)
MLP_BASELINE_EVALUATIONS = evaluated_once(
    training=MLP_BASELINE,
    example=mlp_example,
    mapped=MLP_MAPPED,
    batch=MLP_TEST_BATCH,
    reduce=log_accuracy() >> masked_mean(),
    to_reset=MLP_CARRIED,
    own=MLP_OWN,
    sets=(
        WholeSet(stream=mlp_train_stream, size=MLP_TRAIN_POOL),
        WholeSet(stream=mlp_validation_stream, size=MLP_VALIDATION_POOL),
        WholeSet(stream=mlp_test_stream, size=MLP_TEST_POOL),
    ),
)
MLP_BASELINE_TRIAL = Trial(
    training=MLP_BASELINE,
    evaluations=MLP_BASELINE_EVALUATIONS,
)
