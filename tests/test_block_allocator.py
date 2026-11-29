"""BlockAllocator tests. All values are integers, so every comparison is exact.

References: a dictionary of lengths with ceil(length / block_size) blocks per sequence,
and a shadow physical memory: each token writes a unique tag where locate() puts it, and
all live tags are read back after every operation (catches aliasing and moved tokens).
"""

import itertools
import math
import random

import pytest

from scripts import measure_fragmentation
from scripts.measure_fragmentation import can_admit, run_contiguous, run_paged
from src.engine.block_allocator import BlockAllocator, OutOfBlocks


def snapshot(allocator, ids):
    return allocator.stats(), {s: (allocator.length(s), allocator.block_table(s)) for s in ids}


def check(allocator, lengths, tags, memory):
    """Compare the allocator with the reference lengths and the shadow memory."""
    size, owned = allocator.block_size, []
    for seq, length in lengths.items():
        table = allocator.block_table(seq)
        assert allocator.length(seq) == length
        assert len(table) == math.ceil(length / size)
        owned += table
        for position in range(length):
            block, offset = allocator.locate(seq, position)
            assert block == table[position // size] and offset == position % size
            assert memory[block * size + offset] == tags[seq][position]
    assert len(owned) == len(set(owned)), "a block has two owners"
    assert all(0 <= b < allocator.num_blocks for b in owned)
    assert allocator.free_blocks == allocator.num_blocks - len(owned)
    stats = allocator.stats()
    live, assigned = sum(lengths.values()), len(owned) * size
    assert (stats.used_blocks, stats.live_tokens) == (len(owned), live)
    assert stats.wasted_slots == sum(-n % size for n in lengths.values())
    assert stats.utilisation == live / (allocator.num_blocks * size)
    assert stats.internal_fragmentation == ((assigned - live) / assigned if assigned else 0.0)


@pytest.mark.parametrize("num_blocks, block_size", [(1, 1), (7, 1), (16, 4), (13, 5), (4, 32)])
@pytest.mark.parametrize("seed", range(8))
def test_random_operations_against_reference(num_blocks, block_size, seed):
    rng = random.Random(f"{seed}-{num_blocks}-{block_size}")
    allocator = BlockAllocator(num_blocks, block_size)
    lengths, tags, memory = {}, {}, {}
    next_id = next_tag = refused = 0
    for _ in range(600):
        op = rng.choice(["allocate", "grow", "grow", "grow", "free"]) if lengths else "allocate"
        n = rng.randint(0, 2 * block_size + 1)
        seq = next_id if op == "allocate" else rng.choice(list(lengths))
        if op == "free":
            allocator.free(seq)
            del lengths[seq], tags[seq]
        else:
            old = lengths.get(seq, 0)
            needed = math.ceil((old + n) / block_size) - math.ceil(old / block_size)
            free_now = num_blocks - sum(math.ceil(v / block_size) for v in lengths.values())
            call = allocator.allocate if op == "allocate" else allocator.grow
            if needed > free_now:  # must refuse exactly then, and change nothing
                before = snapshot(allocator, lengths)
                pytest.raises(OutOfBlocks, call, seq, n)
                assert snapshot(allocator, lengths) == before
                if op == "allocate":
                    pytest.raises(KeyError, allocator.length, seq)
                refused += 1
            else:
                old_table = allocator.block_table(seq) if op == "grow" else ()
                new_blocks = call(seq, n)
                assert allocator.block_table(seq) == old_table + tuple(new_blocks)
                assert len(new_blocks) == needed
                lengths[seq] = old + n
                tags.setdefault(seq, [])
                for position in range(old, old + n):
                    block, offset = allocator.locate(seq, position)
                    memory[block * block_size + offset] = next_tag
                    tags[seq].append(next_tag)
                    next_tag += 1
                next_id += op == "allocate"
        check(allocator, lengths, tags, memory)
    assert refused > 0, "the run never exhausted the pool"
    for seq in list(lengths):
        allocator.free(seq)
    # Nothing leaked or duplicated: one sequence can take every block exactly once.
    assert sorted(allocator.allocate("all", num_blocks * block_size)) == list(range(num_blocks))


def test_growth_mapping_and_reuse_example():
    allocator = BlockAllocator(num_blocks=4, block_size=4)
    assert allocator.allocate("a", 3) == [0]
    assert allocator.allocate("b", 4) == [1]
    assert allocator.grow("a", 1) == []  # fits in the tail of block 0
    assert allocator.grow("a", 1) == [2]
    assert allocator.block_table("a") == (0, 2) and allocator.locate("a", 4) == (2, 0)
    allocator.free("b")
    assert allocator.grow("a", 4) == [1]  # reuses b's block: logical order != physical order
    assert allocator.block_table("a") == (0, 2, 1) and allocator.locate("a", 8) == (1, 0)


def test_empty_sequence_uses_no_block_and_zero_stats():
    allocator = BlockAllocator(2, 8)
    assert allocator.allocate("empty") == [] and allocator.free_blocks == 2
    stats = allocator.stats()
    assert (stats.utilisation, stats.internal_fragmentation, stats.wasted_slots) == (0.0, 0.0, 0)


@pytest.mark.parametrize("error, method, args", [
    (KeyError, "grow", ("missing", 1)), (KeyError, "free", ("missing",)),
    (KeyError, "length", ("missing",)), (KeyError, "block_table", ("missing",)),
    (KeyError, "locate", ("missing", 0)), (ValueError, "allocate", ("a", 1)),
    (ValueError, "allocate", ("new", -1)), (ValueError, "grow", ("a", -1)),
    (IndexError, "locate", ("a", -1)), (IndexError, "locate", ("a", 5)),
    (OutOfBlocks, "grow", ("a", 100)), (OutOfBlocks, "allocate", ("new", 100)),
])
def test_errors_leave_state_unchanged(error, method, args):
    allocator = BlockAllocator(4, 4)
    allocator.allocate("a", 5)
    before = snapshot(allocator, ["a"])
    pytest.raises(error, getattr(allocator, method), *args)
    assert snapshot(allocator, ["a"]) == before
    pytest.raises(KeyError, allocator.length, "new")


def test_double_free_is_rejected():
    allocator = BlockAllocator(2, 2)
    allocator.allocate("a", 2)
    allocator.free("a")
    pytest.raises(KeyError, allocator.free, "a")
    assert allocator.free_blocks == 2


@pytest.mark.parametrize("num_blocks, block_size", [(0, 4), (4, 0), (-1, 4), (4, -2)])
def test_rejects_non_positive_sizes(num_blocks, block_size):
    pytest.raises(ValueError, BlockAllocator, num_blocks, block_size)


def test_fragmentation_simulation_sanity():
    """Facts the measurements must satisfy whatever the workload does."""
    short = dict(steps=300, warmup=50)
    one = run_paged(1, seed=0, **short)
    assert one["internal_fragmentation"] == 0.0  # one-slot blocks can't waste a slot
    assert one == run_paged(1, seed=0, **short)  # repeatable
    coarse = run_paged(64, seed=0, **short)
    assert 0.0 < coarse["internal_fragmentation"] < 1.0 and 0.0 < coarse["utilisation"] <= 1.0
    for headroom, regions in ((0, 16), (5, 15), (10, 14), (20, 12)):
        baseline = run_contiguous(seed=0, headroom=headroom, **short)
        assert baseline["running"] == regions and baseline["evictions"] == 0


def test_admission_rule_boundary():
    # 5% of 4096 is 204.8 slots, so 205 free slots pass and 204 don't.
    assert can_admit(205, 5) and not can_admit(204, 5)
    assert can_admit(0, 0) and not can_admit(-1, 0)


@pytest.mark.parametrize("headroom", [0, 20])
def test_goodput_when_every_request_has_the_same_length(monkeypatch, headroom):
    # Each request is 10 + 10 tokens, so goodput must be completed * 20 / measured steps.
    monkeypatch.setattr(measure_fragmentation, "request_stream",
                        lambda seed: itertools.repeat((10, 20)))
    for result in (run_paged(8, 0, headroom, steps=100, warmup=20),
                   run_contiguous(0, headroom, steps=100, warmup=20)):
        assert result["completed"] > 0
        assert result["goodput"] == result["completed"] * 20 / 80
