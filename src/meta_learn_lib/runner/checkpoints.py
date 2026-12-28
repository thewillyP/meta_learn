import json
from dataclasses import dataclass, replace
from typing import overload
import clearml
import equinox as eqx
import jax
import jax.numpy as jnp
from plum import dispatch
from upath import UPath

from ..environment.env import Env
from ..environment.record import names, restrict_keys


@dataclass(frozen=True)
class Checkpoint:
    state: Env
    loader_position: dict[str, object]
    calls_done: int


@dataclass(frozen=True)
class Checkpoints: ...


@dataclass(frozen=True)
class NoCheckpoints(Checkpoints): ...


@dataclass(frozen=True)
class FileCheckpoints(Checkpoints):
    directory: str


@dataclass(frozen=True)
class StartingFrom(Checkpoints):
    state: Env


@dataclass(frozen=True)
class FromScratch: ...


@dataclass(frozen=True)
class FromTask:
    task: clearml.Task
    artifact: str


type FirstStart = FromScratch | FromTask


@dataclass(frozen=True)
class ClearmlCheckpoints(Checkpoints):
    files: FileCheckpoints
    task: clearml.Task
    artifact: str
    first_start: FirstStart


def keys_to_data(state: Env) -> Env:
    def convert(leaf: object) -> object:
        if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key):
            return jax.random.key_data(leaf)
        return leaf

    return jax.tree.map(convert, state)


def data_to_keys(state: Env, like: Env) -> Env:
    def convert(leaf: jax.Array, reference: object) -> jax.Array:
        if isinstance(reference, jax.ShapeDtypeStruct) and jnp.issubdtype(reference.dtype, jax.dtypes.prng_key):
            return jax.random.wrap_key_data(leaf)
        return leaf

    return jax.tree.map(convert, state, like)


def checkpoint_file(place: FileCheckpoints) -> UPath:
    return UPath(place.directory) / "checkpoint.eqx"


def loaded(file: UPath, start_shapes: Env) -> Checkpoint:
    with file.open("rb") as source:
        metadata = json.loads(source.readline())
        saved = eqx.tree_deserialise_leaves(source, like=eqx.filter_eval_shape(keys_to_data, start_shapes))
    return Checkpoint(
        state=data_to_keys(saved, start_shapes),
        loader_position=metadata["loader_position"],
        calls_done=metadata["calls_done"],
    )


@overload
def save(place: NoCheckpoints, checkpoint: Checkpoint) -> None:
    return None


@overload
def save(place: FileCheckpoints, checkpoint: Checkpoint) -> None:
    file = checkpoint_file(place)
    unfinished = file.with_name("checkpoint.eqx.tmp")
    metadata = {"calls_done": checkpoint.calls_done, "loader_position": checkpoint.loader_position}
    file.parent.mkdir(parents=True, exist_ok=True)
    with unfinished.open("wb") as target:
        target.write(json.dumps(metadata).encode() + b"\n")
        eqx.tree_serialise_leaves(target, keys_to_data(checkpoint.state))
    file.fs.mv(unfinished.path, file.path)


@overload
def save(place: StartingFrom, checkpoint: Checkpoint) -> None:
    return None


@overload
def save(place: ClearmlCheckpoints, checkpoint: Checkpoint) -> None:
    save(place.files, checkpoint)
    place.task.upload_artifact(
        name=place.artifact,
        artifact_object=str(checkpoint_file(place.files)),
        wait_on_upload=True,
    )


@overload
def save(place: Checkpoints, checkpoint: Checkpoint) -> None:
    raise TypeError(f"no way to save to {type(place).__name__}")


@dispatch
def save(place: Checkpoints, checkpoint: Checkpoint) -> None:
    raise TypeError(f"no way to save to {type(place).__name__}")


@overload
def latest(place: NoCheckpoints, start_shapes: Env, fresh: Checkpoint) -> Checkpoint:
    return fresh


@overload
def latest(place: FileCheckpoints, start_shapes: Env, fresh: Checkpoint) -> Checkpoint:
    file = checkpoint_file(place)
    return loaded(file, start_shapes) if file.exists() else fresh


@overload
def latest(place: StartingFrom, start_shapes: Env, fresh: Checkpoint) -> Checkpoint:
    return replace(fresh, state=restrict_keys(names(start_shapes))(place.state))


@overload
def latest(place: ClearmlCheckpoints, start_shapes: Env, fresh: Checkpoint) -> Checkpoint:
    def downloaded(task: clearml.Task, artifact: str) -> Checkpoint:
        copy = task.artifacts[artifact].get_local_copy(
            extract_archive=False,
            raise_on_error=True,
            force_download=True,
        )
        return loaded(UPath(copy), start_shapes)

    kept = latest(place.files, start_shapes, fresh)
    if kept is not fresh:
        return kept
    if place.artifact in place.task.artifacts:
        return downloaded(place.task, place.artifact)
    match place.first_start:
        case FromScratch():
            return fresh
        case FromTask(task, artifact):
            return replace(fresh, state=downloaded(task, artifact).state)


@overload
def latest(place: Checkpoints, start_shapes: Env, fresh: Checkpoint) -> Checkpoint:
    raise TypeError(f"no way to load from {type(place).__name__}")


@dispatch
def latest(place: Checkpoints, start_shapes: Env, fresh: Checkpoint) -> Checkpoint:
    raise TypeError(f"no way to load from {type(place).__name__}")
