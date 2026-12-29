import contextlib
import tracemalloc
import itertools
import json
import zlib
import numpy as np
import pytest
import torch
import torchvision
from PIL import Image

from meta_learn_lib.choices import cuts
from meta_learn_lib.choices.cuts import Patches, Whole
from meta_learn_lib.data.datasets import (
    ArrayFiles,
    Cifar10,
    Dataset,
    DelayAdd,
    ImageFolder,
    Mnist,
    Normalize,
    NtmCopy,
    OnDisk,
    Raw,
    load,
)
from meta_learn_lib.data import datasets, pools
from meta_learn_lib.data.pools import (
    AnyRows,
    Branch,
    EachClass,
    Episodes,
    Examples,
    ExamplesWhenNeeded,
    Given,
    Groups,
    Leaf,
    Listed,
    Part,
    Split,
    Tree,
    WithStarts,
)
from meta_learn_lib.data.streams import DataStream, FromRun, Pinned, Shared, dataloader
from meta_learn_lib.environment.shared_gradient import SummedInside
from meta_learn_lib.language.layout import layout
from meta_learn_lib.library.layers import source
from meta_learn_lib.library.wiring import paired
from meta_learn_lib.utility.util import fold_in

X = frozenset({"x"})
PARTS = frozenset({"support_x", "query_x"})
PADDING = {"x": -1.0, "y": -1.0, "z": -1.0}


def read(term, streams, count):
    with contextlib.closing(iter(dataloader(layout(term), streams, ".", 0, 0, 0))) as calls:
        return [
            {name: np.asarray(array) for name, array in call.data.items()} for call in itertools.islice(calls, count)
        ]


def tree_of(pool, root, global_seed):
    def every_row(parts):
        return {
            name: {field: column.examples(np.arange(column.count)) for field, column in rows.items()}
            for name, rows in parts.items()
        }

    return pools.mapped(pools.tree_of(pool, root, global_seed), every_row)


def stream(pool, picking, shuffle):
    return DataStream(pool=pool, prefix="", shuffle=shuffle, padding=PADDING, picking=picking, seed=FromRun())


def examples_of(node):
    match node:
        case Leaf(value=parts):
            return [example for arrays in parts.values() for example in arrays["x"].tolist()]
        case Branch(count=count, member=member):
            return [example for place in range(count) for example in examples_of(member(place))]


def parts_of[T](tree: Tree[T]) -> T:
    match tree:
        case Leaf(value=parts):
            return parts
        case Branch():
            pytest.fail("this pool holds tasks, only a single task has parts")


def member_of[T](tree: Tree[T], place: int) -> Tree[T]:
    match tree:
        case Branch(member=member):
            return member(place)
        case Leaf():
            pytest.fail("this pool is a single task, it has no members")


def owners(family):
    tree = tree_of(family, ".", 0)
    match tree:
        case Leaf():
            return {example: 0 for example in examples_of(tree)}
        case Branch(count=count, member=member):
            return {example: task for task in range(count) for example in examples_of(member(task))}


def forty_examples_in_eight_tasks():
    return Groups(of=Given({"x": np.arange(40, dtype=np.float32)}), count=8, seed=0)


def one_task_of_support_and_query():
    support = source(name="support_x", shape=()).batch(
        to_map=frozenset({"support_x"}), size=3, shared_gradient=SummedInside()
    )
    query = source(name="query_x", shape=()).batch(
        to_map=frozenset({"query_x"}), size=2, shared_gradient=SummedInside()
    )
    return paired(main=support, other=query).per_task()


def test_a_pool_is_read_pass_after_pass_one_example_per_lane_and_blanks_end_a_pass():
    term = source(name="x", shape=()).batch(to_map=X, size=4, shared_gradient=SummedInside()).scan(to_scan=X, length=3)
    pool = Given({"x": np.arange(10, dtype=np.float32)})
    first, second = read(term, (stream(pool, (), False),), 2)
    assert first["x"].tolist() == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, -1, -1]]
    assert second["x"].tolist() == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, -1, -1]]


def test_with_shuffle_every_pass_reads_every_example_once():
    term = source(name="x", shape=()).batch(to_map=X, size=5, shared_gradient=SummedInside()).scan(to_scan=X, length=2)
    pool = Given({"x": np.arange(10, dtype=np.float32)})
    for call in read(term, (stream(pool, (), True),), 3):
        assert sorted(call["x"].ravel().tolist()) == list(range(10))


def test_with_shuffle_each_pass_has_its_own_order():
    term = source(name="x", shape=()).batch(to_map=X, size=10, shared_gradient=SummedInside())
    pool = Given({"x": np.arange(10, dtype=np.float32)})
    first, second, third = read(term, (stream(pool, (), True),), 3)
    assert first["x"].tolist() != second["x"].tolist() and second["x"].tolist() != third["x"].tolist()


def test_a_sequence_longer_than_the_scan_is_read_window_by_window_on_its_lane():
    term = (
        source(name="x", shape=())
        .scan(to_scan=X, length=2)
        .batch(to_map=X, size=2, shared_gradient=SummedInside())
        .scan(to_scan=X, length=3)
    )
    pool = Given({"x": np.array([[0, 1, 2, 3, 4], [10, 11, 12, 13, 14]], np.float32)})
    (call,) = read(term, (stream(pool, (), False),), 1)
    assert call["x"].tolist() == [
        [[0, 1], [10, 11]],
        [[2, 3], [12, 13]],
        [[4, -1], [14, -1]],
    ]


def test_two_axes_of_time_with_a_batch_between_their_scans_keep_their_order():
    term = (
        source(name="x", shape=())
        .scan(to_scan=X, length=3)
        .batch(to_map=X, size=2, shared_gradient=SummedInside())
        .scan(to_scan=X, length=2)
    )
    pool = Given({"x": np.array([[[0, 1, 2], [3, 4, 5]], [[10, 11, 12], [13, 14, 15]]], np.float32)})
    (call,) = read(term, (stream(pool, (), False),), 1)
    assert call["x"].tolist() == [
        [[0, 1, 2], [10, 11, 12]],
        [[3, 4, 5], [13, 14, 15]],
    ]


def test_two_axes_of_time_inside_tasks_keep_their_order():
    values = np.array(
        [[[100 * example + 10 * row + step for step in range(3)] for row in range(2)] for example in range(8)],
        np.float32,
    )
    tasks = Groups(of=Given({"x": values}), count=2, seed=0)
    term = (
        source(name="x", shape=())
        .scan(to_scan=X, length=3)
        .batch(to_map=X, size=2, shared_gradient=SummedInside())
        .scan(to_scan=X, length=2)
        .per_task()
        .batch(to_map=X, size=2, shared_gradient=SummedInside())
    )
    (call,) = read(term, (stream(tasks, (Shared(stay=1),), False),), 1)
    assert call["x"].shape == (2, 2, 2, 3)
    rows_and_steps = np.array(
        [[[10 * row + step for step in range(3)] for lane in range(2)] for row in range(2)], np.float32
    )
    for task_lane in range(2):
        found = call["x"][task_lane]
        assert np.array_equal(found - 100 * np.floor(found / 100), rows_and_steps)
        assert all(len({float(value) for value in np.floor(found[:, lane] / 100).ravel()}) == 1 for lane in range(2))


def test_a_plain_input_next_to_a_time_input_is_read_once_per_window():
    pool = Given({"x": np.arange(20, dtype=np.float32).reshape(4, 5), "y": np.array([6, 7, 8, 9], np.float32)})
    term = (
        paired(main=source(name="x", shape=()).scan(to_scan=X, length=2), other=source(name="y", shape=()))
        .batch(to_map=frozenset({"x", "y"}), size=2, shared_gradient=SummedInside())
        .scan(to_scan=frozenset({"x", "y"}), length=6)
    )
    (call,) = read(term, (stream(pool, (), False),), 1)
    assert call["x"][:, 0].tolist() == [[0, 1], [2, 3], [4, -1], [10, 11], [12, 13], [14, -1]]
    assert call["y"].tolist() == [[6, 7], [6, 7], [6, 7], [8, 9], [8, 9], [8, 9]]


def test_two_batches_in_one_level_read_consecutive_examples_in_the_inner_batch():
    term = (
        source(name="x", shape=())
        .batch(to_map=X, size=2, shared_gradient=SummedInside())
        .batch(to_map=X, size=3, shared_gradient=SummedInside())
    )
    (call,) = read(term, (stream(Given({"x": np.arange(6, dtype=np.float32)}), (), False),), 1)
    assert call["x"].tolist() == [[0, 1], [2, 3], [4, 5]]


def test_time_inputs_read_together_must_cut_into_the_same_number_of_windows():
    pool = Given({"x": np.zeros((2, 5), np.float32), "z": np.zeros((2, 4), np.float32)})
    term = (
        paired(
            main=source(name="x", shape=()).scan(to_scan=X, length=2),
            other=source(name="z", shape=()).scan(to_scan=frozenset({"z"}), length=2),
        )
        .batch(to_map=frozenset({"x", "z"}), size=2, shared_gradient=SummedInside())
        .scan(to_scan=frozenset({"x", "z"}), length=3)
    )
    with pytest.raises(ValueError, match="different numbers of windows"):
        read(term, (stream(pool, (), False),), 1)


def test_a_plain_input_laid_out_unlike_the_time_input_is_not_held_for_its_windows():
    pool = Given({"x": np.zeros((4, 5), np.float32), "y": np.array([0, 1, 2, 3], np.float32)})
    term = (
        paired(
            main=source(name="x", shape=()).scan(to_scan=X, length=2),
            other=source(name="y", shape=()).scan(to_scan=frozenset({"y"}), length=2),
        )
        .batch(to_map=frozenset({"x", "y"}), size=2, shared_gradient=SummedInside())
        .scan(to_scan=frozenset({"x", "y"}), length=3)
    )
    (call,) = read(term, (stream(pool, (), False),), 1)
    assert call["y"].tolist() == [[[0, 2], [1, 3]], [[0, 2], [1, 3]], [[0, 2], [1, 3]]]


def test_a_lane_keeps_its_task_for_stay_steps_and_reads_only_that_tasks_examples():
    tasks = Groups(of=Given({"x": np.arange(24, dtype=np.float32)}), count=4, seed=0)
    term = (
        source(name="x", shape=())
        .batch(to_map=X, size=2, shared_gradient=SummedInside())
        .per_task()
        .batch(to_map=X, size=2, shared_gradient=SummedInside())
        .scan(to_scan=X, length=4)
    )
    (call,) = read(term, (stream(tasks, (Shared(stay=2),), True),), 1)
    owner = owners(tasks)
    held = [[{owner[example] for example in call["x"][step, lane].tolist()} for step in range(4)] for lane in range(2)]
    for steps in held:
        assert all(len(seen) == 1 for seen in steps)
        assert steps[0] == steps[1] and steps[2] == steps[3]
    assert set().union(*(seen for steps in held for seen in steps)) == {0, 1, 2, 3}


def order_within(task_values, read_values):
    return [task_values.index(value) for value in read_values]


def test_a_task_read_again_in_a_later_pass_reads_its_examples_in_a_new_order():
    tasks = Groups(of=Given({"x": np.arange(12, dtype=np.float32)}), count=2, seed=0)
    term = (
        source(name="x", shape=())
        .batch(to_map=X, size=6, shared_gradient=SummedInside())
        .per_task()
        .batch(to_map=X, size=1, shared_gradient=SummedInside())
        .scan(to_scan=X, length=4)
    )
    (call,) = read(term, (stream(tasks, (Shared(stay=1),), True),), 1)
    owner = owners(tasks)
    for task in range(2):
        steps = [step for step in range(4) if owner[call["x"][step, 0, 0].item()] == task]
        first_pass, second_pass = steps
        assert call["x"][first_pass, 0].tolist() != call["x"][second_pass, 0].tolist()


def test_tasks_read_in_one_pass_each_get_their_own_order():
    tasks = Groups(of=Given({"x": np.arange(12, dtype=np.float32)}), count=2, seed=0)
    term = (
        source(name="x", shape=())
        .batch(to_map=X, size=6, shared_gradient=SummedInside())
        .per_task()
        .batch(to_map=X, size=1, shared_gradient=SummedInside())
        .scan(to_scan=X, length=2)
    )
    (call,) = read(term, (stream(tasks, (Shared(stay=1),), True),), 1)
    tree = tree_of(tasks, ".", 0)
    owner = owners(tasks)
    orders = []
    for step in range(2):
        task = owner[call["x"][step, 0, 0].item()]
        orders.append(order_within(parts_of(member_of(tree, task))[""]["x"].tolist(), call["x"][step, 0].tolist()))
    assert orders[0] != orders[1]


def test_a_blank_task_fills_the_last_lanes_of_a_pass():
    tasks = Groups(of=Given({"x": np.arange(12, dtype=np.float32)}), count=3, seed=0)
    term = (
        source(name="x", shape=())
        .batch(to_map=X, size=2, shared_gradient=SummedInside())
        .per_task()
        .batch(to_map=X, size=2, shared_gradient=SummedInside())
        .scan(to_scan=X, length=2)
    )
    (call,) = read(term, (stream(tasks, (Shared(stay=1),), False),), 1)
    owner = owners(tasks)
    first_example = [call["x"][step, lane, 0].item() for step in range(2) for lane in range(2)]
    assert [owner.get(example, "blank") for example in first_example] == [0, 1, 2, "blank"]
    assert call["x"][1, 1].tolist() == [-1.0, -1.0]


def test_a_pinned_lane_walks_every_task_of_its_own_group_once_per_pass():
    first = Groups(of=Given({"x": np.arange(16, dtype=np.float32)}), count=8, seed=0)
    other = Groups(of=Given({"x": np.arange(16, 32, dtype=np.float32)}), count=8, seed=0)
    term = (
        source(name="x", shape=())
        .batch(to_map=X, size=2, shared_gradient=SummedInside())
        .per_task()
        .batch(to_map=X, size=1, shared_gradient=SummedInside())
        .per_task()
        .batch(to_map=X, size=2, shared_gradient=SummedInside())
        .scan(to_scan=X, length=16)
    )
    (call,) = read(term, (stream(Listed(members=(first, other)), (Pinned(), Shared(stay=1)), True),), 1)
    for lane, group in ((0, first), (1, other)):
        owner = owners(group)
        walked = [owner[call["x"][step, lane, 0, 0].item()] for step in range(16)]
        assert sorted(walked[:8]) == list(range(8)) and sorted(walked[8:]) == list(range(8))


def test_pinned_lane_i_holds_member_i_even_with_shuffle():
    groups = Groups(of=forty_examples_in_eight_tasks(), count=4, seed=0)
    term = (
        source(name="x", shape=())
        .batch(to_map=X, size=2, shared_gradient=SummedInside())
        .per_task()
        .batch(to_map=X, size=1, shared_gradient=SummedInside())
        .per_task()
        .batch(to_map=X, size=4, shared_gradient=SummedInside())
        .scan(to_scan=X, length=3)
    )
    (call,) = read(term, (stream(groups, (Pinned(), Shared(stay=1)), True),), 1)
    owner = owners(groups)
    assert [{owner[example] for example in call["x"][:, lane].ravel().tolist()} for lane in range(4)] == [
        {0},
        {1},
        {2},
        {3},
    ]


def test_pinning_needs_one_member_per_lane():
    groups = Listed(
        members=tuple(Groups(of=Given({"x": np.arange(8, dtype=np.float32)}), count=2, seed=0) for group in range(3))
    )
    term = (
        source(name="x", shape=())
        .batch(to_map=X, size=2, shared_gradient=SummedInside())
        .per_task()
        .batch(to_map=X, size=1, shared_gradient=SummedInside())
        .per_task()
        .batch(to_map=X, size=2, shared_gradient=SummedInside())
        .scan(to_scan=X, length=1)
    )
    with pytest.raises(ValueError, match="one member per lane"):
        read(term, (stream(groups, (Pinned(), Shared(stay=1)), True),), 1)


def test_the_parts_of_a_split_get_the_same_task_on_every_lane_at_every_step():
    tasks = forty_examples_in_eight_tasks()
    parts = DataStream(
        pool=Split(of=tasks, parts={"support_": 3, "query_": 2}, cut=AnyRows(), seed=0),
        prefix="",
        shuffle=True,
        padding=PADDING,
        picking=(Shared(stay=2),),
        seed=FromRun(),
    )
    term = (
        one_task_of_support_and_query()
        .batch(to_map=PARTS, size=4, shared_gradient=SummedInside())
        .scan(to_scan=PARTS, length=6)
    )
    (call,) = read(term, (parts,), 1)
    owner = owners(tasks)
    for step, lane in itertools.product(range(6), range(4)):
        support = {owner[example] for example in call["support_x"][step, lane].tolist()}
        query = {owner[example] for example in call["query_x"][step, lane].tolist()}
        assert len(support) == 1 and support == query
    assert not set(call["support_x"].ravel().tolist()) & set(call["query_x"].ravel().tolist())


def test_the_parts_of_a_split_must_be_read_with_the_same_task_lanes():
    parts = DataStream(
        pool=Split(of=forty_examples_in_eight_tasks(), parts={"support_": 3, "query_": 2}, cut=AnyRows(), seed=0),
        prefix="",
        shuffle=True,
        padding=PADDING,
        picking=(Shared(stay=1),),
        seed=FromRun(),
    )
    support = (
        source(name="support_x", shape=())
        .batch(to_map=frozenset({"support_x"}), size=3, shared_gradient=SummedInside())
        .per_task()
    )
    query = (
        source(name="query_x", shape=())
        .batch(to_map=frozenset({"query_x"}), size=2, shared_gradient=SummedInside())
        .per_task()
    )
    term = paired(
        main=support.batch(to_map=frozenset({"support_x"}), size=4, shared_gradient=SummedInside()),
        other=query.batch(to_map=frozenset({"query_x"}), size=2, shared_gradient=SummedInside()),
    ).scan(to_scan=PARTS, length=1)
    with pytest.raises(ValueError, match="read the same tasks"):
        read(term, (parts,), 1)


def test_one_part_of_a_split_of_tasks_read_alone_is_refused():
    split = Split(of=forty_examples_in_eight_tasks(), parts={"support_": 3, "query_": 2}, cut=AnyRows(), seed=0)
    query = DataStream(
        pool=Part(split=split, name="query_"),
        prefix="query_",
        shuffle=True,
        padding=PADDING,
        picking=(Shared(stay=1),),
        seed=FromRun(),
    )
    term = (
        source(name="query_x", shape=())
        .batch(to_map=frozenset({"query_x"}), size=2, shared_gradient=SummedInside())
        .per_task()
        .batch(to_map=frozenset({"query_x"}), size=4, shared_gradient=SummedInside())
        .scan(to_scan=frozenset({"query_x"}), length=1)
    )
    with pytest.raises(ValueError, match="read the split itself"):
        read(term, (query,), 1)


def test_one_part_of_a_split_of_a_pool_reads_its_own_examples():
    split = Split(
        of=Given({"x": np.arange(10, dtype=np.float32)}), parts={"train_": 6, "validation_": 4}, cut=AnyRows(), seed=0
    )
    term = source(name="x", shape=()).batch(to_map=X, size=2, shared_gradient=SummedInside()).scan(to_scan=X, length=5)
    (train,) = read(term, (stream(Part(split=split, name="train_"), (), True),), 1)
    (validation,) = read(term, (stream(Part(split=split, name="validation_"), (), True),), 1)
    whole_split = read(
        paired(main=source(name="train_x", shape=()), other=source(name="validation_x", shape=()))
        .batch(to_map=frozenset({"train_x", "validation_x"}), size=2, shared_gradient=SummedInside())
        .scan(to_scan=frozenset({"train_x", "validation_x"}), length=2),
        (stream(split, (), True),),
        1,
    )
    seen_train = {example for example in train["x"].ravel().tolist() if example != -1.0}
    seen_validation = {example for example in validation["x"].ravel().tolist() if example != -1.0}
    assert len(seen_train) == 6 and len(seen_validation) == 4 and not seen_train & seen_validation
    assert set(whole_split[0]["train_x"].ravel().tolist()) <= seen_train
    assert set(whole_split[0]["validation_x"].ravel().tolist()) - {-1.0} <= seen_validation


def test_the_parts_of_a_split_pool_read_whole_each_get_their_own_order():
    split = Split(of=Given({"x": np.arange(20, dtype=np.float32)}), parts={"a_": 10, "b_": 10}, cut=AnyRows(), seed=0)
    term = paired(main=source(name="a_x", shape=()), other=source(name="b_x", shape=())).batch(
        to_map=frozenset({"a_x", "b_x"}), size=10, shared_gradient=SummedInside()
    )
    (call,) = read(term, (stream(split, (), True),), 1)
    parts = parts_of(tree_of(split, ".", 0))
    a_order = order_within(parts["a_"]["x"].tolist(), call["a_x"].tolist())
    b_order = order_within(parts["b_"]["x"].tolist(), call["b_x"].tolist())
    assert a_order != b_order


def test_a_split_cuts_one_shuffle_of_the_rows_into_consecutive_parts():
    values = np.arange(10, dtype=np.float32)
    split = Split(of=Given({"x": values}), parts={"p_": 6, "q_": 4}, cut=AnyRows(), seed=3)
    parts = parts_of(tree_of(split, ".", 0))
    order = np.random.default_rng(fold_in(0, zlib.crc32(b"split"), 3)).permutation(10)
    assert parts["p_"]["x"].tolist() == values[order[:6]].tolist()
    assert parts["q_"]["x"].tolist() == values[order[6:]].tolist()


def test_a_split_by_class_takes_the_same_count_from_every_class():
    pool = Given({"x": np.arange(18, dtype=np.float32), "label": np.repeat(np.arange(3), 6)})
    split = Split(of=pool, parts={"p_": 2, "q_": 4}, cut=EachClass(label="label"), seed=0)
    parts = parts_of(tree_of(split, ".", 0))
    assert np.bincount(parts["p_"]["label"]).tolist() == [2, 2, 2]
    assert np.bincount(parts["q_"]["label"]).tolist() == [4, 4, 4]
    assert not set(parts["p_"]["x"].tolist()) & set(parts["q_"]["x"].tolist())


def test_a_split_of_tasks_cuts_every_task_with_its_own_seed():
    same = Given({"x": np.arange(12, dtype=np.float32)})
    tree = tree_of(Split(of=Listed(members=(same, same)), parts={"p_": 6, "q_": 6}, cut=AnyRows(), seed=0), ".", 0)
    first, second = parts_of(member_of(tree, 0)), parts_of(member_of(tree, 1))
    assert first["p_"]["x"].tolist() != second["p_"]["x"].tolist()


def test_starts_flag_the_first_step_of_every_sequence():
    tree = tree_of(WithStarts(of=Given({"x": np.zeros((3, 4), np.float32)}), along="x", name="starts"), ".", 0)
    assert parts_of(tree)[""]["starts"].tolist() == [[1, 0, 0, 0]] * 3


def test_groups_of_tasks_hold_every_task_once():
    tasks = forty_examples_in_eight_tasks()
    groups = tree_of(Groups(of=tasks, count=4, seed=0), ".", 0)
    owner = owners(tasks)
    held = [{owner[example] for example in examples_of(member_of(groups, group))} for group in range(4)]
    assert sorted(task for found in held for task in found) == list(range(8))


def resumed_like_straight(term, streams, before, after):
    loader = dataloader(layout(term), streams, ".", 0, 0, 0)
    first, again = iter(loader), iter(loader)
    for call in range(before):
        next(first)
    position = json.loads(json.dumps(first.get_state()))
    straight = [next(first) for call in range(after)]
    again.set_state(position)
    resumed = [next(again) for call in range(after)]
    return all(
        np.array_equal(np.asarray(a.data[name]), np.asarray(b.data[name]))
        for a, b in zip(straight, resumed)
        for name in a.data
    )


def test_a_pool_resumes_at_every_call():
    term = source(name="x", shape=()).batch(to_map=X, size=3, shared_gradient=SummedInside()).scan(to_scan=X, length=2)
    pool = Given({"x": np.arange(10, dtype=np.float32)})
    for before in range(6):
        assert resumed_like_straight(term, (stream(pool, (), True),), before, 5)


def test_tasks_resume_in_the_middle_of_a_stay_and_across_passes():
    term = (
        source(name="x", shape=())
        .batch(to_map=X, size=2, shared_gradient=SummedInside())
        .per_task()
        .batch(to_map=X, size=3, shared_gradient=SummedInside())
        .scan(to_scan=X, length=2)
    )
    for before in range(9):
        assert resumed_like_straight(
            term, (stream(forty_examples_in_eight_tasks(), (Shared(stay=3),), True),), before, 6
        )


def test_pinned_groups_of_tasks_resume():
    groups = Groups(of=forty_examples_in_eight_tasks(), count=2, seed=0)
    term = (
        source(name="x", shape=())
        .batch(to_map=X, size=2, shared_gradient=SummedInside())
        .per_task()
        .batch(to_map=X, size=1, shared_gradient=SummedInside())
        .per_task()
        .batch(to_map=X, size=2, shared_gradient=SummedInside())
        .scan(to_scan=X, length=3)
    )
    for before in range(5):
        assert resumed_like_straight(term, (stream(groups, (Pinned(), Shared(stay=2)), True),), before, 5)


def test_a_stay_below_one_step_is_refused():
    tasks = forty_examples_in_eight_tasks()
    term = (
        source(name="x", shape=())
        .batch(to_map=X, size=2, shared_gradient=SummedInside())
        .per_task()
        .batch(to_map=X, size=2, shared_gradient=SummedInside())
        .scan(to_scan=X, length=2)
    )
    with pytest.raises(ValueError, match="at least one step"):
        read(term, (stream(tasks, (Shared(stay=0),), True),), 1)


def test_inputs_of_one_task_stream_must_read_its_tasks_with_the_same_lanes():
    tasks = Groups(
        of=Given({"x": np.arange(24, dtype=np.float32), "y": np.arange(24, dtype=np.float32)}), count=4, seed=0
    )
    x = (
        source(name="x", shape=())
        .batch(to_map=X, size=2, shared_gradient=SummedInside())
        .per_task()
        .batch(to_map=X, size=2, shared_gradient=SummedInside())
    )
    y = (
        source(name="y", shape=())
        .batch(to_map=frozenset({"y"}), size=2, shared_gradient=SummedInside())
        .per_task()
        .batch(to_map=frozenset({"y"}), size=3, shared_gradient=SummedInside())
    )
    term = paired(main=x, other=y).scan(to_scan=frozenset({"x", "y"}), length=1)
    with pytest.raises(ValueError, match="read the same tasks"):
        read(term, (stream(tasks, (Shared(stay=1),), True),), 1)


def test_a_program_with_fewer_marks_than_the_data_has_levels_of_tasks_is_refused():
    term = source(name="x", shape=()).batch(to_map=X, size=3, shared_gradient=SummedInside())
    with pytest.raises(ValueError, match="differ in number"):
        read(term, (stream(forty_examples_in_eight_tasks(), (Shared(stay=1),), True),), 1)


def same_calls(one, other):
    return len(one) == len(other) and all(
        a.keys() == b.keys() and all(np.array_equal(a[name], b[name]) and a[name].dtype == b[name].dtype for name in a)
        for a, b in zip(one, other)
    )


def read_with(term, streams, root, workers, count):
    with contextlib.closing(iter(dataloader(layout(term), streams, root, 0, 0, workers))) as calls:
        return [
            {name: np.asarray(array) for name, array in call.data.items()} for call in itertools.islice(calls, count)
        ]


def sequences_and_labels(folder):
    rng = np.random.default_rng(0)
    np.save(folder / "x.npy", rng.normal(size=(30, 7)).astype(np.float32))
    np.save(folder / "y.npy", np.repeat(np.arange(3), 10).astype(np.int32))
    return ArrayFiles(files=("x.npy", "y.npy"))


BOTH = frozenset({"x", "y"})


def windows_term():
    x = source(name="x", shape=()).scan(to_scan=X, length=3)
    return (
        paired(main=x, other=source(name="y", shape=()))
        .batch(to_map=BOTH, size=4, shared_gradient=SummedInside())
        .scan(to_scan=BOTH, length=5)
    )


def tasks_term():
    x = source(name="x", shape=()).scan(to_scan=X, length=7)
    task = (
        paired(main=x, other=source(name="y", shape=()))
        .batch(to_map=BOTH, size=2, shared_gradient=SummedInside())
        .per_task()
    )
    return task.batch(to_map=BOTH, size=2, shared_gradient=SummedInside()).scan(to_scan=BOTH, length=3)


def test_examples_on_disk_read_the_same_as_in_memory(tmp_path):
    files = sequences_and_labels(tmp_path)
    in_memory, on_disk = (kind(dataset=files, names=("x", "y")) for kind in (Examples, ExamplesWhenNeeded))
    for term, picking, family in (
        (windows_term(), (), lambda pool: pool),
        (tasks_term(), (Shared(stay=2),), lambda pool: Groups(of=pool, count=5, seed=0)),
        (tasks_term(), (Shared(stay=2),), lambda pool: Episodes(of=pool, label="y", ways=2, shots=3, count=5, seed=0)),
    ):
        one, other = (
            read_with(term, (stream(family(pool), picking, True),), str(tmp_path), 0, 6)
            for pool in (in_memory, on_disk)
        )
        assert same_calls(one, other)


def test_workers_give_the_same_calls_in_the_same_order(tmp_path):
    pool = ExamplesWhenNeeded(dataset=sequences_and_labels(tmp_path), names=("x", "y"))
    alone = read_with(windows_term(), (stream(pool, (), True),), str(tmp_path), 0, 7)
    assert same_calls(alone, read_with(windows_term(), (stream(pool, (), True),), str(tmp_path), 2, 7))
    groups = stream(Groups(of=pool, count=5, seed=0), (Shared(stay=2),), True)
    alone = read_with(tasks_term(), (groups,), str(tmp_path), 0, 7)
    assert same_calls(alone, read_with(tasks_term(), (groups,), str(tmp_path), 3, 7))


def test_workers_resume_from_a_saved_position(tmp_path):
    pool = stream(ExamplesWhenNeeded(dataset=sequences_and_labels(tmp_path), names=("x", "y")), (), True)
    straight = read_with(windows_term(), (pool,), str(tmp_path), 0, 8)
    loader = dataloader(layout(windows_term()), (pool,), str(tmp_path), 0, 0, 2)
    with contextlib.closing(iter(loader)) as first:
        for call in range(3):
            next(first)
        position = json.loads(json.dumps(first.get_state()))
    with contextlib.closing(iter(loader)) as again:
        again.set_state(position)
        resumed = [{name: np.asarray(array) for name, array in next(again).data.items()} for call in range(5)]
    assert same_calls(resumed, straight[3:])


def test_a_folder_of_images_is_read_from_disk_at_one_size(tmp_path):
    for label, shade in enumerate((0, 255)):
        (tmp_path / "pictures" / f"class{label}").mkdir(parents=True)
        for number, size in enumerate(((20, 30), (40, 25), (16, 16))):
            Image.new("RGB", size, (shade, shade, shade)).save(
                tmp_path / "pictures" / f"class{label}" / f"{number}.png"
            )
    pictures = ImageFolder(directory="pictures", height=8, width=12, pixels=Raw(), cut=Whole())
    x = source(name="x", shape=(3, 8, 12))
    term = paired(main=x, other=source(name="y", shape=())).batch(to_map=BOTH, size=6, shared_gradient=SummedInside())
    (call,) = read_with(
        term, (stream(ExamplesWhenNeeded(dataset=pictures, names=("x", "y")), (), True),), str(tmp_path), 0, 1
    )
    assert sorted(call["y"].tolist()) == [0, 0, 0, 1, 1, 1]
    assert np.array_equal(
        call["x"], np.broadcast_to(call["y"][:, None, None, None], call["x"].shape).astype(np.float32)
    )


def everything(column):
    return column.examples(np.arange(column.count))


SEQUENCES = DelayAdd(first_delay=2, second_delay=5, stretch=2, bits=40, count=12, mask_value=-1.0, seed=3)
COPY = NtmCopy(min_length=2, max_length=6, bits_per_vector=3, count=12, mask_value=-1.0, seed=3)


def sequence_term(kind, length):
    (x, y) = load(kind, ".", 0)
    both = paired(main=source(name="x", shape=x.shape[1:]), other=source(name="y", shape=y.shape[1:]))
    return (
        both.scan(to_scan=BOTH, length=length)
        .batch(to_map=BOTH, size=4, shared_gradient=SummedInside())
        .scan(to_scan=BOTH, length=5)
    )


@pytest.mark.parametrize("kind", (SEQUENCES, COPY))
@pytest.mark.parametrize("length", (7, 100))
def test_made_data_is_the_same_in_memory_when_needed_and_on_disk(tmp_path, kind, length):
    term = sequence_term(kind, length)
    choices = (
        Examples(dataset=kind, names=("x", "y")),
        ExamplesWhenNeeded(dataset=kind, names=("x", "y")),
        ExamplesWhenNeeded(dataset=OnDisk(of=kind, directory="made"), names=("x", "y")),
        Examples(dataset=OnDisk(of=kind, directory="made"), names=("x", "y")),
    )
    calls = [read_with(term, (stream(pool, (), True),), str(tmp_path), 0, 5) for pool in choices]
    assert all(same_calls(calls[0], other) for other in calls[1:])


def test_delay_add_answers_from_the_bits_shown_before():
    x, y = (everything(column) for column in load(SEQUENCES, ".", 0))
    shown = x[:, ::2, 0]
    assert np.array_equal(x[:, ::2], x[:, 1::2]) and np.array_equal(y[:, ::2], y[:, 1::2])
    assert np.array_equal(x[..., 1], 1 - x[..., 0]) and set(np.unique(shown)) == {0.0, 1.0}
    assert np.all(y[:, :10] == -1.0)
    answers = 0.5 + 0.5 * shown[:, 3:-2] - 0.25 * shown[:, :-5]
    assert np.allclose(y[:, 10::2, 0], answers) and np.allclose(y[:, 10::2, 1], 1 - answers)
    assert len({row.tobytes() for row in shown}) == 12 and 0.4 < shown.mean() < 0.6


def test_one_sequence_far_longer_than_memory_is_read_window_by_window(tmp_path):
    steps = 4_000_000_000
    file = np.lib.format.open_memmap(tmp_path / "long.npy", mode="w+", dtype=np.float32, shape=(1, steps))
    file[0, :20] = np.arange(20)
    file.flush()
    del file
    term = (
        source(name="x", shape=())
        .scan(to_scan=X, length=5)
        .batch(to_map=X, size=1, shared_gradient=SummedInside())
        .scan(to_scan=X, length=4)
    )
    pool = ExamplesWhenNeeded(dataset=ArrayFiles(files=("long.npy",)), names=("x",))
    tracemalloc.start()
    (call,) = read_with(term, (stream(pool, (), False),), str(tmp_path), 0, 1)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert call["x"].ravel().tolist() == list(range(20))
    assert peak < 50_000_000


def test_one_endless_made_sequence_is_made_window_by_window():
    kind = DelayAdd(first_delay=2, second_delay=5, stretch=1, bits=2_000_000_000, count=1, mask_value=-1.0, seed=3)
    short = DelayAdd(first_delay=2, second_delay=5, stretch=1, bits=40, count=1, mask_value=-1.0, seed=3)
    calls = read_with(
        sequence_term_of_one(kind), (stream(ExamplesWhenNeeded(dataset=kind, names=("x", "y")), (), False),), ".", 0, 2
    )
    whole = [everything(column)[0] for column in load(short, ".", 0)]
    for name, expected in zip(("x", "y"), whole):
        assert np.array_equal(np.concatenate([call[name].reshape(20, 2) for call in calls]), expected)


def sequence_term_of_one(kind):
    both = paired(main=source(name="x", shape=(2,)), other=source(name="y", shape=(2,)))
    return (
        both.scan(to_scan=BOTH, length=5)
        .batch(to_map=BOTH, size=1, shared_gradient=SummedInside())
        .scan(to_scan=BOTH, length=4)
    )


@pytest.mark.parametrize("spurious", (False, True))
@pytest.mark.parametrize("cut", (Whole(), Patches(height=2, width=4)))
@pytest.mark.parametrize("channels", (1, 3))
def test_pictures_are_the_same_as_torchvision_makes_them_one_by_one(monkeypatch, spurious, cut, channels):
    rng = np.random.default_rng(0)
    side = (20, 28, 28) if channels == 1 else (20, 32, 32, 3)
    raw = rng.integers(0, 256, side, np.uint8)

    class Files:
        data = torch.from_numpy(raw) if channels == 1 else raw
        targets = torch.arange(20) % 10 if channels == 1 else [place % 10 for place in range(20)]

    monkeypatch.setattr(datasets, "image_files", lambda kind, root: Files)
    pixels = Normalize(mean=(0.3,) * channels, std=(0.7,) * channels)
    kind = (Mnist if channels == 1 else Cifar10)(train=True, pixels=pixels, cut=cut, spurious_pixel=spurious)
    x, y = load(kind, ".", 0)
    to_tensor = torchvision.transforms.ToTensor()
    normalize = torchvision.transforms.Normalize(pixels.mean, pixels.std)
    expected = []
    for place in range(20):
        image = raw[place].copy()
        at = ((place % 10) * 10) % image.shape[0]
        image[at, at] = 255 if spurious else image[at, at]
        expected.append(cuts.cut(cut, normalize(to_tensor(Image.fromarray(image))).numpy()))
    assert everything(x).tobytes() == np.stack(expected).tobytes() and x.shape == expected[0].shape
    assert everything(y).tolist() == [place % 10 for place in range(20)] and y.dtype == np.int64


def test_a_file_on_disk_is_written_once_and_again_for_another_seed(tmp_path):
    kind = OnDisk(of=SEQUENCES, directory="made")
    first = [everything(column) for column in load(kind, str(tmp_path), 0)]
    times = {path: path.stat().st_mtime_ns for path in tmp_path.rglob("*.npy")}
    again = [everything(column) for column in load(kind, str(tmp_path), 0)]
    assert {path: path.stat().st_mtime_ns for path in tmp_path.rglob("*.npy")} == times and len(times) == 2
    assert all(np.array_equal(a, b) for a, b in zip(first, again))
    other = [everything(column) for column in load(kind, str(tmp_path), 1)]
    assert len(list(tmp_path.rglob("*.npy"))) == 4 and not np.array_equal(first[0], other[0])


def test_workers_writing_the_same_file_together_give_the_same_calls(tmp_path):
    term = sequence_term(SEQUENCES, 7)
    pool = ExamplesWhenNeeded(dataset=OnDisk(of=SEQUENCES, directory="made"), names=("x", "y"))
    alone = read_with(term, (stream(Examples(dataset=SEQUENCES, names=("x", "y")), (), True),), str(tmp_path), 0, 6)
    assert same_calls(alone, read_with(term, (stream(pool, (), True),), str(tmp_path), 3, 6))
