import functools
import math
import sys
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import absl.flags
import grain
import jax
import jax.numpy as jnp
import numpy as np
from pyrsistent import pmap

from ..environment.env import Env
from ..environment.layout import Axis, Layout, Mapped, Scanned
from ..lib_types import DATA
from ..utility.util import fold_in
from .pools import Branch, Leaf, Parts, Pool, Tree, count_of, tree_of


@dataclass(frozen=True)
class Shared:
    stay: int


@dataclass(frozen=True)
class Pinned: ...


type Picking = Shared | Pinned


@dataclass(frozen=True)
class FromRun: ...


@dataclass(frozen=True)
class Fixed:
    seed: int


@dataclass(frozen=True)
class DataStream:
    pool: Pool
    prefix: str
    shuffle: bool
    padding: Mapping[str, float]
    picking: tuple[Picking, ...]
    seed: FromRun | Fixed


type InputName = tuple[str, str]
type Arrays = dict[InputName, np.ndarray]
type ReadCall = Callable[[int], Arrays]


@dataclass(frozen=True)
class Reading:
    steps: tuple[int, ...]
    lanes: tuple[int, ...]
    time: tuple[int, ...]
    places: tuple[int, ...]


def reading_of(axes: tuple[Axis, ...], axes_of_time: int) -> Reading:
    scans: list[tuple[int, int]] = []
    batches: list[tuple[int, int]] = []
    for place, axis in enumerate(axes):
        match axis:
            case Scanned(length):
                scans.append((place, length))
            case Mapped(size):
                batches.append((place, size))
    if axes_of_time > len(scans):
        raise ValueError(f"an example has {axes_of_time} axes of time and the program scans {len(scans)} times")
    outer = len(scans) - axes_of_time
    steps, time = scans[:outer], scans[outer:]
    return Reading(
        steps=tuple(length for place, length in steps),
        lanes=tuple(size for place, size in batches),
        time=tuple(length for place, length in time),
        places=tuple(place for place, extent in (*steps, *batches, *time)),
    )


def in_program_order(block: np.ndarray, reading: Reading) -> np.ndarray:
    spread = block.reshape(*reading.steps, *reading.lanes, *block.shape[2:])
    return np.moveaxis(spread, tuple(range(len(reading.places))), reading.places)


def held_by_lanes(
    call: int,
    reading: Reading,
    count: int,
    stay: int,
    shuffle: bool,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    steps, lanes = math.prod(reading.steps), math.prod(reading.lanes)
    rounds_in_a_pass = math.ceil(count / lanes)

    def one_pass(number: int) -> np.ndarray:
        rng = np.random.default_rng(fold_in(seed, number))
        rounds = np.full((rounds_in_a_pass, lanes), count)
        rounds.flat[:count] = rng.permutation(count) if shuffle else np.arange(count)
        return rounds

    moves, inside = np.divmod(call * steps + np.arange(steps), stay)
    passes, rounds = np.divmod(moves, rounds_in_a_pass)
    orders = {number: one_pass(number) for number in set(passes.tolist())}
    places = np.stack([orders[number][place] for number, place in zip(passes.tolist(), rounds.tolist())])
    return passes, places, inside


@dataclass(frozen=True)
class CallData:
    layouts: Mapping[str, Layout]
    streams: tuple[DataStream, ...]
    root: str
    global_seed: int
    loader_seed: int

    def read_stream(self, stream: DataStream) -> Callable[[int], dict[str, np.ndarray]]:
        def first_leaf[T](tree: Tree[T]) -> T:
            match tree:
                case Leaf(value):
                    return value
                case Branch(member=member):
                    return first_leaf(member(0))

        match stream.seed:
            case FromRun():
                data_seed, order_seed = self.global_seed, self.loader_seed
            case Fixed(seed=fixed):
                data_seed, order_seed = fixed, fixed
        tree = tree_of(stream.pool, self.root, data_seed)
        asked = {
            (part, field): self.layouts[stream.prefix + part + field]
            for part, rows in first_leaf(tree).items()
            for field in rows
            if stream.prefix + part + field in self.layouts
        }

        def read_examples(parts: Parts, path: tuple[int, ...]) -> ReadCall:
            readings = {
                (part, field): reading_of(found.levels[-1], len(parts[part][field].shape) - len(found.shape))
                for (part, field), found in asked.items()
            }

            def read_together(part: str, steps: tuple[int, ...], lanes: tuple[int, ...]) -> ReadCall:
                rows = parts[part]
                count = count_of(rows)
                if count < 1:
                    raise ValueError(f"{stream.prefix}{part} has no examples to read")
                fields = {
                    field: reading
                    for (owner, field), reading in readings.items()
                    if (owner, reading.steps, reading.lanes) == (part, steps, lanes)
                }
                cuts = {
                    field: tuple(math.ceil(size / length) for size, length in zip(rows[field].shape, reading.time))
                    for field, reading in fields.items()
                }
                counts = {field: math.prod(cuts[field]) for field, reading in fields.items() if reading.time}
                if len(set(counts.values())) > 1:
                    raise ValueError(f"inputs read together cut into different numbers of windows: {counts}")
                windows = max(counts.values(), default=1)
                seed = fold_in(*path, zlib.crc32((stream.prefix + part).encode()))

                def from_whole_examples(field: str, places: np.ndarray, window: np.ndarray) -> np.ndarray:
                    reading = fields[field]
                    wanted, where = np.unique(places, return_inverse=True)
                    found = rows[field].examples(wanted[wanted < count])
                    fill = {
                        axis: (0, cut * length - size)
                        for axis, (cut, length, size) in enumerate(
                            zip(cuts[field], reading.time, found.shape[1:]),
                            start=1,
                        )
                    }
                    with_blank = np.pad(found, {0: (0, 1), **fill}, constant_values=stream.padding[field])
                    cut_shape = (len(with_blank), windows, *reading.time, *asked[part, field].shape)
                    match reading.time:
                        case ():
                            in_windows = np.broadcast_to(np.expand_dims(with_blank, axis=1), cut_shape)
                        case _:
                            in_windows = with_blank.reshape(cut_shape)
                    return in_windows[where, np.expand_dims(window, axis=1)]

                def from_their_windows(field: str, places: np.ndarray, window: np.ndarray) -> np.ndarray:
                    column = rows[field]
                    size, *_ = column.shape
                    length, *_ = fields[field].time
                    steps = np.expand_dims(window * length, axis=(1, 2)) + np.arange(length)
                    steps = np.broadcast_to(steps, (*places.shape, length))
                    real = places < count
                    found = np.full((*places.shape, length, *column.shape[1:]), stream.padding[field], column.dtype)
                    found[real] = column.windows(places[real], np.minimum(steps[real], size - 1))
                    found[steps >= size] = stream.padding[field]
                    fill = {
                        axis: (0, longest - inner)
                        for axis, (longest, inner) in enumerate(
                            zip(fields[field].time[1:], column.shape[1:]),
                            start=3,
                        )
                    }
                    return np.pad(found, fill, constant_values=stream.padding[field])

                def read_field(field: str, places: np.ndarray, window: np.ndarray) -> np.ndarray:
                    match cuts[field]:
                        case (several, *within) if several > 1 and math.prod(within) == 1:
                            return from_their_windows(field, places, window)
                        case _:
                            return from_whole_examples(field, places, window)

                def one_call(call: int) -> Arrays:
                    some_reading = next(iter(fields.values()))
                    _, places, window = held_by_lanes(call, some_reading, count, windows, stream.shuffle, seed)
                    return {
                        (part, field): in_program_order(read_field(field, places, window), reading)
                        for field, reading in fields.items()
                    }

                return one_call

            read_alike = [
                read_together(*alike)
                for alike in dict.fromkeys(
                    (part, reading.steps, reading.lanes) for (part, _), reading in readings.items()
                )
            ]
            return lambda call: {name: array for read in read_alike for name, array in read(call).items()}

        def read_tree(
            levels: Sequence[tuple[Axis, ...]],
            pickings: Sequence[Picking],
            tree: Tree[Parts],
            path: tuple[int, ...],
        ) -> ReadCall:
            match levels, pickings, tree:
                case [], [], Leaf(parts):
                    return read_examples(parts, path)
                case [axes, *inner], [picking, *rest], Branch(count, member):
                    reading = reading_of(axes, 0)
                    lanes = math.prod(reading.lanes)
                    seed = fold_in(*path, zlib.crc32(stream.prefix.encode()))
                    match picking:
                        case Pinned():
                            if count != lanes:
                                raise ValueError(
                                    f"{count} members pinned to {lanes} lanes; pinning needs one member per lane"
                                )
                            stay, shuffle = sys.maxsize, False
                        case Shared(stay):
                            if stay < 1:
                                raise ValueError(f"a lane stays on its task for at least one step; stay is {stay}")
                            shuffle = stream.shuffle

                    def one_call(call: int) -> Arrays:
                        passes, places, inside = held_by_lanes(call, reading, count, stay, shuffle, seed)
                        steps = [
                            [(number, place) for place in on_lanes if place < count]
                            for number, on_lanes in zip(passes.tolist(), places.tolist())
                        ]
                        tasks = {
                            (number, place): read_tree(inner, rest, member(place), (*path, number, place))
                            for held in steps
                            for number, place in held
                        }
                        found = [[tasks[task](step) for task in held] for held, step in zip(steps, inside.tolist())]

                        def together(name: InputName) -> np.ndarray:
                            part, field = name
                            on_lanes = [np.stack([arrays[name] for arrays in held]) for held in found]
                            whole = [
                                np.pad(arrays, {0: (0, lanes - len(arrays))}, constant_values=stream.padding[field])
                                for arrays in on_lanes
                            ]
                            return in_program_order(np.stack(whole), reading)

                        return {name: together(name) for name in asked}

                    return one_call
                case _:
                    raise ValueError(
                        f"{stream.prefix} data: the program's per_task marks, the stream's pickings"
                        " and the data's levels of tasks differ in number"
                    )

        match list({found.levels[:-1] for found in asked.values()}):
            case []:
                return lambda call: {}
            case [levels]:
                read = read_tree(levels, stream.picking, tree, (data_seed, zlib.crc32(b"loader"), order_seed))
                return lambda call: {stream.prefix + part + field: array for (part, field), array in read(call).items()}
            case _:
                raise ValueError(
                    f"{stream.prefix} inputs read the same tasks, so they need the same lanes and steps at every task level"
                )

    @functools.cached_property
    def reads(self) -> tuple[Callable[[int], dict[str, np.ndarray]], ...]:
        return tuple(self.read_stream(stream) for stream in self.streams)

    def __len__(self) -> int:
        return sys.maxsize

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        return {name: array for read in self.reads for name, array in read(index).items()}


def dataloader(
    layouts: Mapping[str, Layout],
    streams: tuple[DataStream, ...],
    root: str,
    global_seed: int,
    loader_seed: int,
    workers: int,
) -> grain.IterDataset[dict[str, np.ndarray]]:
    def without_accelerator(worker: int, workers: int) -> None:
        jax.config.update("jax_platforms", "cpu")

    absl.flags.FLAGS.mark_as_parsed()
    return (
        grain.MapDataset.source(
            CallData(
                layouts=layouts,
                streams=streams,
                root=root,
                global_seed=global_seed,
                loader_seed=loader_seed,
            )
        )
        .to_iter_dataset(grain.ReadOptions(num_threads=0, prefetch_buffer_size=0))
        .mp_prefetch(
            grain.MultiprocessingOptions(num_workers=workers, per_worker_buffer_size=1),
            worker_init_fn=without_accelerator,
        )
    )


def uploaded(arrays: dict[str, np.ndarray]) -> Env:
    return Env(data=pmap({name: DATA(jnp.asarray(array)) for name, array in arrays.items()}))
