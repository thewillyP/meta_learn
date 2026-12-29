import hashlib
import itertools
import math
import os
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import overload
import filelock
import jax
import jax.numpy as jnp
import numpy as np
import torch
import torchvision
from plum import dispatch

from ..choices.cuts import Cut, cut
from ..choices.priors import Prior, draw_function, quantile_function
from ..lib_types import PRNG
from ..utility.util import fold_in


@dataclass(frozen=True)
class Pixels: ...


@dataclass(frozen=True)
class Normalize(Pixels):
    mean: tuple[float, ...]
    std: tuple[float, ...]


@dataclass(frozen=True)
class Binarize(Pixels):
    threshold: float


@dataclass(frozen=True)
class Raw(Pixels): ...


@dataclass(frozen=True)
class Region:
    x_low: float
    x_high: float
    y_low: float
    y_high: float


@dataclass(frozen=True)
class Centers: ...


@dataclass(frozen=True)
class Everywhere(Centers):
    count: int


@dataclass(frozen=True)
class Outside(Centers):
    region: Region
    count: int


@dataclass(frozen=True)
class Inside(Centers):
    region: Region
    count: int


@dataclass(frozen=True)
class OnGrid(Centers):
    region: Region
    per_axis: int


@dataclass(frozen=True)
class Dataset: ...


@dataclass(frozen=True)
class ImageFiles(Dataset):
    train: bool
    pixels: Pixels
    cut: Cut
    spurious_pixel: bool


@dataclass(frozen=True)
class Mnist(ImageFiles): ...


@dataclass(frozen=True)
class FashionMnist(ImageFiles): ...


@dataclass(frozen=True)
class Cifar10(ImageFiles): ...


@dataclass(frozen=True)
class Cifar100(ImageFiles): ...


@dataclass(frozen=True)
class ImageFolder(Dataset):
    directory: str
    height: int
    width: int
    pixels: Pixels
    cut: Cut


@dataclass(frozen=True)
class ArrayFiles(Dataset):
    files: tuple[str, ...]


@dataclass(frozen=True)
class OnDisk(Dataset):
    of: Dataset
    directory: str


@dataclass(frozen=True)
class PriorDraws(Dataset):
    prior: Prior
    shape: tuple[int, ...]
    count: int
    seed: int


@dataclass(frozen=True)
class Sos(Dataset):
    grid_size: int
    sigma_x: float
    sigma_y: float
    centers: Centers
    seed: int


@dataclass(frozen=True)
class NtmCopy(Dataset):
    min_length: int
    max_length: int
    bits_per_vector: int
    count: int
    mask_value: float
    seed: int


@dataclass(frozen=True)
class DelayAdd(Dataset):
    first_delay: int
    second_delay: int
    stretch: int
    bits: int
    count: int
    mask_value: float
    seed: int


@dataclass(frozen=True)
class Spacing: ...


@dataclass(frozen=True)
class Uniform(Spacing): ...


@dataclass(frozen=True)
class Quantile(Spacing):
    prior: Prior


@dataclass(frozen=True)
class Grid(Dataset):
    dimensions: int
    low: float
    high: float
    per_axis: int
    spacing: Spacing


@dataclass(frozen=True)
class Column:
    count: int
    shape: tuple[int, ...]
    dtype: np.dtype
    examples: Callable[[np.ndarray], np.ndarray]
    windows: Callable[[np.ndarray, np.ndarray], np.ndarray]
    pick: Callable[[np.ndarray], "Column"]


def in_ram(array: np.ndarray) -> Column:
    return Column(
        count=len(array),
        shape=array.shape[1:],
        dtype=array.dtype,
        examples=lambda rows: array[rows],
        windows=lambda rows, steps: array[rows[:, None], steps],
        pick=lambda numbers: in_ram(array[numbers]),
    )


def when_needed(
    count: int,
    shape: tuple[int, ...],
    dtype: np.dtype,
    examples: Callable[[np.ndarray], np.ndarray],
    windows: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> Column:
    return Column(
        count=count,
        shape=shape,
        dtype=dtype,
        examples=examples,
        windows=windows,
        pick=lambda numbers: when_needed(
            count=len(numbers),
            shape=shape,
            dtype=dtype,
            examples=lambda rows: examples(numbers[rows]),
            windows=lambda rows, steps: windows(numbers[rows], steps),
        ),
    )


def made_whole(
    count: int,
    shape: tuple[int, ...],
    dtype: np.dtype,
    examples: Callable[[np.ndarray], np.ndarray],
) -> Column:
    def windows(rows: np.ndarray, steps: np.ndarray) -> np.ndarray:
        wanted, where = np.unique(rows, return_inverse=True)
        return examples(wanted)[where[:, None], steps]

    return when_needed(count=count, shape=shape, dtype=dtype, examples=examples, windows=windows)


def compiled(make: Callable[..., jax.Array]) -> Callable[..., np.ndarray]:
    many = jax.jit(jax.vmap(make))

    def run(*numbers: np.ndarray) -> np.ndarray:
        asked = len(numbers[0])
        room = 2 ** math.ceil(math.log2(asked))
        return np.asarray(many(*(np.resize(each, (room, *each.shape[1:])) for each in numbers)))[:asked]

    return run


def made_by_example(
    example: Callable[[PRNG], tuple[jax.Array, ...]],
    key: PRNG,
    count: int,
) -> tuple[Column, ...]:
    def column(place: int, one: jax.ShapeDtypeStruct) -> Column:
        return made_whole(
            count=count,
            shape=one.shape,
            dtype=one.dtype,
            examples=compiled(lambda row: example(PRNG(jax.random.fold_in(key, row)))[place]),
        )

    return tuple(column(place, one) for place, one in enumerate(jax.eval_shape(example, key)))


def from_file(path: str) -> Column:
    array = np.load(path, mmap_mode="r")
    return when_needed(
        count=len(array),
        shape=array.shape[1:],
        dtype=array.dtype,
        examples=lambda rows: array[rows],
        windows=lambda rows, steps: array[rows[:, None], steps],
    )


@overload
def pixel_function(kind: Normalize) -> Callable[[torch.Tensor], torch.Tensor]:
    return torchvision.transforms.Normalize(kind.mean, kind.std)


@overload
def pixel_function(kind: Binarize) -> Callable[[torch.Tensor], torch.Tensor]:
    return lambda pixels: (pixels > kind.threshold).float()


@overload
def pixel_function(kind: Raw) -> Callable[[torch.Tensor], torch.Tensor]:
    return lambda pixels: pixels


@overload
def pixel_function(kind: Pixels) -> Callable[[torch.Tensor], torch.Tensor]:
    raise TypeError(f"no pixel function for {type(kind).__name__}")


@dispatch
def pixel_function(kind: Pixels) -> Callable[[torch.Tensor], torch.Tensor]:
    raise TypeError(f"no pixel function for {type(kind).__name__}")


@overload
def inverse_pixel_function(kind: Normalize) -> Callable[[np.ndarray], np.ndarray]:
    def undo(images: np.ndarray) -> np.ndarray:
        mean = np.asarray(kind.mean, dtype=images.dtype).reshape(-1, 1, 1)
        std = np.asarray(kind.std, dtype=images.dtype).reshape(-1, 1, 1)
        return images * std + mean

    return undo


@overload
def inverse_pixel_function(kind: Binarize) -> Callable[[np.ndarray], np.ndarray]:
    return lambda images: images


@overload
def inverse_pixel_function(kind: Raw) -> Callable[[np.ndarray], np.ndarray]:
    return lambda images: images


@overload
def inverse_pixel_function(kind: Pixels) -> Callable[[np.ndarray], np.ndarray]:
    raise TypeError(f"no inverse pixel function for {type(kind).__name__}")


@dispatch
def inverse_pixel_function(kind: Pixels) -> Callable[[np.ndarray], np.ndarray]:
    raise TypeError(f"no inverse pixel function for {type(kind).__name__}")


@overload
def center_points(kind: Everywhere, grid_size: int, rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(0.0, grid_size, (kind.count, 2))


@overload
def center_points(kind: Inside, grid_size: int, rng: np.random.Generator) -> np.ndarray:
    across = rng.uniform(kind.region.x_low, kind.region.x_high, kind.count)
    down = rng.uniform(kind.region.y_low, kind.region.y_high, kind.count)
    return np.stack([across, down], axis=1)


@overload
def center_points(kind: Outside, grid_size: int, rng: np.random.Generator) -> np.ndarray:
    def inside(points: np.ndarray) -> np.ndarray:
        across = (kind.region.x_low <= points[:, 0]) & (points[:, 0] <= kind.region.x_high)
        down = (kind.region.y_low <= points[:, 1]) & (points[:, 1] <= kind.region.y_high)
        return across & down

    kept = np.empty((0, 2))
    while len(kept) < kind.count:
        candidates = rng.uniform(0.0, grid_size, (2 * kind.count, 2))
        kept = np.concatenate([kept, candidates[~inside(candidates)]])
    return kept[: kind.count]


@overload
def center_points(kind: OnGrid, grid_size: int, rng: np.random.Generator) -> np.ndarray:
    across = np.linspace(kind.region.x_low, kind.region.x_high, kind.per_axis)
    down = np.linspace(kind.region.y_low, kind.region.y_high, kind.per_axis)
    return np.stack(np.meshgrid(across, down, indexing="ij"), axis=-1).reshape(-1, 2)


@overload
def center_points(kind: Centers, grid_size: int, rng: np.random.Generator) -> np.ndarray:
    raise TypeError(f"no center points for {type(kind).__name__}")


@dispatch
def center_points(kind: Centers, grid_size: int, rng: np.random.Generator) -> np.ndarray:
    raise TypeError(f"no center points for {type(kind).__name__}")


@overload
def image_files(kind: Mnist, root: str) -> torchvision.datasets.MNIST:
    return torchvision.datasets.MNIST(root=root, train=kind.train, download=True)


@overload
def image_files(kind: FashionMnist, root: str) -> torchvision.datasets.FashionMNIST:
    return torchvision.datasets.FashionMNIST(root=root, train=kind.train, download=True)


@overload
def image_files(kind: Cifar10, root: str) -> torchvision.datasets.CIFAR10:
    return torchvision.datasets.CIFAR10(root=root, train=kind.train, download=True)


@overload
def image_files(kind: Cifar100, root: str) -> torchvision.datasets.CIFAR100:
    return torchvision.datasets.CIFAR100(root=root, train=kind.train, download=True)


@overload
def image_files(kind: ImageFiles, root: str) -> torchvision.datasets.MNIST | torchvision.datasets.CIFAR10:
    raise TypeError(f"no image files for {type(kind).__name__}")


@dispatch
def image_files(kind: ImageFiles, root: str) -> torchvision.datasets.MNIST | torchvision.datasets.CIFAR10:
    raise TypeError(f"no image files for {type(kind).__name__}")


@overload
def axis_values(kind: Uniform, evenly_spaced: np.ndarray) -> np.ndarray:
    return evenly_spaced


@overload
def axis_values(kind: Quantile, evenly_spaced: np.ndarray) -> np.ndarray:
    return np.asarray(quantile_function(kind.prior)(jnp.asarray(evenly_spaced)))


@overload
def axis_values(kind: Spacing, evenly_spaced: np.ndarray) -> np.ndarray:
    raise TypeError(f"no axis values for {type(kind).__name__}")


@dispatch
def axis_values(kind: Spacing, evenly_spaced: np.ndarray) -> np.ndarray:
    raise TypeError(f"no axis values for {type(kind).__name__}")


@overload
def load(kind: ImageFiles, root: str, global_seed: int) -> tuple[Column, ...]:
    files = image_files(kind, root)
    labels = np.asarray(files.targets)
    stored = np.asarray(files.data)
    images = stored.reshape(*stored.shape[:3], -1)
    to_pixels = pixel_function(kind.pixels)

    def pixels(rows: np.ndarray) -> np.ndarray:
        found = images[rows]
        if kind.spurious_pixel:
            at = (labels[rows] * 10) % found.shape[1]
            found[np.arange(len(rows)), at, at] = 255
        channels_first = torch.from_numpy(found).permute(0, 3, 1, 2).contiguous()
        return np.stack([cut(kind.cut, image) for image in to_pixels(channels_first.float().div(255)).numpy()])

    one = pixels(np.arange(1))
    return (
        made_whole(count=len(images), shape=one.shape[1:], dtype=one.dtype, examples=pixels),
        in_ram(labels),
    )


@overload
def load(kind: ImageFolder, root: str, global_seed: int) -> tuple[Column, ...]:
    to_pixels = torchvision.transforms.Compose(
        [
            torchvision.transforms.Resize(max(kind.height, kind.width)),
            torchvision.transforms.CenterCrop((kind.height, kind.width)),
            torchvision.transforms.ToTensor(),
            pixel_function(kind.pixels),
        ]
    )
    files = torchvision.datasets.ImageFolder(root=os.path.join(root, kind.directory), transform=to_pixels)

    def pixels(rows: np.ndarray) -> np.ndarray:
        return np.stack([cut(kind.cut, files[row][0].numpy()) for row in rows.tolist()])

    one = pixels(np.arange(1))
    return (
        made_whole(count=len(files), shape=one.shape[1:], dtype=one.dtype, examples=pixels),
        in_ram(np.asarray(files.targets)),
    )


@overload
def load(kind: ArrayFiles, root: str, global_seed: int) -> tuple[Column, ...]:
    return tuple(from_file(os.path.join(root, file)) for file in kind.files)


@overload
def load(kind: OnDisk, root: str, global_seed: int) -> tuple[Column, ...]:
    recipe = hashlib.sha256(repr((kind.of, global_seed)).encode()).hexdigest()
    directory = os.path.join(root, kind.directory, recipe)
    os.makedirs(directory, exist_ok=True)
    at_once = 2**26

    def write(column: Column, path: str) -> None:
        bytes_of_one = column.dtype.itemsize * math.prod(column.shape)
        file = np.lib.format.open_memmap(path, mode="w+", dtype=column.dtype, shape=(column.count, *column.shape))
        for some_rows in itertools.batched(range(column.count), math.ceil(at_once / bytes_of_one)):
            rows = np.asarray(some_rows)
            if bytes_of_one <= at_once:
                file[rows] = column.examples(rows)
            else:
                length, *_ = column.shape
                for some_steps in itertools.batched(range(length), math.ceil(at_once * length / bytes_of_one)):
                    steps = np.asarray([some_steps])
                    file[rows[:, None], steps] = column.windows(rows, steps)
        file.flush()

    def written(place: int, column: Column) -> Column:
        path = os.path.join(directory, f"{place}.npy")
        unfinished = path + ".unfinished"
        with filelock.FileLock(path + ".lock"):
            if not os.path.exists(path):
                write(column, unfinished)
                os.replace(unfinished, path)
        return from_file(path)

    return tuple(written(place, column) for place, column in enumerate(load(kind.of, root, global_seed)))


@overload
def load(kind: PriorDraws, root: str, global_seed: int) -> tuple[Column, ...]:
    key = PRNG(jax.random.key(fold_in(global_seed, zlib.crc32(b"prior draws"), kind.seed)))
    draw = draw_function(kind.prior)
    return made_by_example(lambda row_key: (draw(row_key, kind.shape),), key, kind.count)


@overload
def load(kind: Grid, root: str, global_seed: int) -> tuple[Column, ...]:
    along_one_axis = axis_values(kind.spacing, np.linspace(kind.low, kind.high, kind.per_axis)).astype(np.float32)
    sides = (kind.per_axis,) * kind.dimensions

    def points(rows: np.ndarray) -> np.ndarray:
        return np.stack([along_one_axis[places] for places in np.unravel_index(rows, sides)], axis=1)

    return (
        made_whole(
            count=math.prod(sides),
            shape=(kind.dimensions,),
            dtype=along_one_axis.dtype,
            examples=points,
        ),
    )


@overload
def load(kind: Sos, root: str, global_seed: int) -> tuple[Column, ...]:
    rng = np.random.default_rng(fold_in(global_seed, zlib.crc32(b"sos"), kind.seed))
    centers = center_points(kind.centers, kind.grid_size, rng).astype(np.float32)
    across, down = np.meshgrid(np.arange(kind.grid_size), np.arange(kind.grid_size), indexing="xy")

    def cross(center: np.ndarray) -> np.ndarray:
        center_x, center_y = center
        vertical = 0.5 * np.exp(-((across - center_x) ** 2) / (4 * kind.sigma_x**2))
        horizontal = 0.5 * np.exp(-((down - center_y) ** 2) / (4 * kind.sigma_y**2))
        return (vertical + horizontal)[None].astype(np.float32)

    def images(rows: np.ndarray) -> np.ndarray:
        return np.stack([cross(center) for center in centers[rows]])

    one = images(np.arange(1))
    return (
        made_whole(count=len(centers), shape=one.shape[1:], dtype=one.dtype, examples=images),
        in_ram(centers),
    )


@overload
def load(kind: NtmCopy, root: str, global_seed: int) -> tuple[Column, ...]:
    def example(key: PRNG) -> tuple[jax.Array, jax.Array]:
        length_key, pattern_key = jax.random.split(key)
        length = jax.random.randint(length_key, (), kind.min_length, kind.max_length + 1)
        pattern = jax.random.bernoulli(pattern_key, 0.5, (kind.max_length, kind.bits_per_vector)).astype(jnp.float32)
        shown = jnp.concatenate([pattern, jnp.zeros((kind.max_length + 1, kind.bits_per_vector), jnp.float32)])
        step = jnp.arange(len(shown))
        reading = step < length
        marking = step == length
        writing = jnp.roll(reading, length + 1)
        recalled = jnp.roll(shown, length + 1, axis=0)
        bits_in = jnp.where(reading[:, None], shown, 0.0) + marking[:, None]
        end_channel = marking[:, None].astype(jnp.float32)
        inputs = jnp.concatenate([bits_in, end_channel], axis=1)
        targets = jnp.where(writing[:, None], recalled, kind.mask_value)
        return inputs, targets

    key = PRNG(jax.random.key(fold_in(global_seed, zlib.crc32(b"ntm copy"), kind.seed)))
    return made_by_example(example, key, kind.count)


@overload
def load(kind: DelayAdd, root: str, global_seed: int) -> tuple[Column, ...]:
    def one_step(row_key: PRNG, step: jax.Array) -> tuple[jax.Array, jax.Array]:
        def shown(bit: jax.Array) -> jax.Array:
            return jax.random.bernoulli(jax.random.fold_in(row_key, bit), 0.5).astype(jnp.float32)

        bit = jnp.floor_divide(step, kind.stretch)
        now = shown(bit)
        answer = 0.5 + 0.5 * shown(bit - kind.first_delay) - 0.25 * shown(bit - kind.second_delay)
        answerable = bit >= max(kind.first_delay, kind.second_delay)
        target = jnp.where(answerable, jnp.stack([answer, 1 - answer]), kind.mask_value)
        return jnp.stack([now, 1 - now]), target

    key = PRNG(jax.random.key(fold_in(global_seed, zlib.crc32(b"delay add"), kind.seed)))
    length = kind.bits * kind.stretch

    def column(place: int, one: jax.ShapeDtypeStruct) -> Column:
        def window(row: jax.Array, steps: jax.Array) -> jax.Array:
            row_key = PRNG(jax.random.fold_in(key, row))
            return jax.vmap(lambda step: one_step(row_key, step)[place])(steps)

        windows = compiled(window)
        return when_needed(
            count=kind.count,
            shape=(length, *one.shape),
            dtype=one.dtype,
            examples=lambda rows: windows(rows, np.tile(np.arange(length), (len(rows), 1))),
            windows=windows,
        )

    shapes = jax.eval_shape(one_step, key, jnp.zeros((), jnp.int32))
    return tuple(column(place, one) for place, one in enumerate(shapes))


@overload
def load(kind: Dataset, root: str, global_seed: int) -> tuple[Column, ...]:
    raise TypeError(f"no loader for {type(kind).__name__}")


@dispatch
def load(kind: Dataset, root: str, global_seed: int) -> tuple[Column, ...]:
    raise TypeError(f"no loader for {type(kind).__name__}")
