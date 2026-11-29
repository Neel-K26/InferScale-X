"""Fragmentation and utilisation of the paged allocator on a SYNTHETIC workload.

Run from the repo root:  .venv/bin/python -m scripts.measure_fragmentation
These are slot counts from an invented workload: not speed, and not real traffic.

Workload: an endless queue of requests; prompt and output lengths are each uniform in
1..128. At each step, queued requests are admitted in order while their prompt fits,
then every running sequence grows by one token (oldest first) and finishes at its
target length. If growth finds no free block, that sequence is evicted, loses its
progress and goes to the front of the queue.
Baseline: each request reserves one contiguous region of 256 slots until it finishes.

Read utilisation together with completed requests. Greedy admission keeps no room for
growth, so the paged runs evict often, and utilisation counts tokens that an eviction
later throws away. High utilisation here does not mean more work finished.
"""

import platform
import random
from collections import deque
from statistics import fmean

from src.engine.block_allocator import BlockAllocator, OutOfBlocks

POOL_SLOTS, MAX_LENGTH, MAX_PART = 4096, 256, 128
STEPS, WARMUP, SEEDS = 4000, 500, range(5)
BLOCK_SIZES = [1, 4, 8, 16, 32, 64, 128]
METRICS = ["utilisation", "internal_fragmentation", "running", "completed", "evictions"]


def request_stream(seed):
    """Endless (prompt_length, final_length) pairs; the same seed gives the same pairs."""
    rng = random.Random(seed)
    while True:
        prompt = rng.randint(1, MAX_PART)
        yield prompt, prompt + rng.randint(1, MAX_PART)


def run_paged(block_size, seed, steps=STEPS, warmup=WARMUP):
    allocator = BlockAllocator(POOL_SLOTS // block_size, block_size)
    stream, queue, running = request_stream(seed), deque(), {}  # id -> (prompt, final)
    next_id = completed = evictions = 0
    samples = []
    for step in range(steps):
        while True:  # admit in order while the next prompt fits
            if not queue:
                queue.append(next(stream))
            try:
                allocator.allocate(next_id, queue[0][0])
            except OutOfBlocks:
                break
            running[next_id] = queue.popleft()
            next_id += 1
        for seq, request in list(running.items()):
            try:
                allocator.grow(seq, 1)
            except OutOfBlocks:
                allocator.free(seq)
                queue.appendleft(running.pop(seq))
                evictions += step >= warmup
        if step >= warmup:  # measured while finished sequences still hold their blocks
            stats = allocator.stats()
            samples.append((stats.utilisation, stats.internal_fragmentation, len(running)))
        for seq, (_, final) in list(running.items()):
            if allocator.length(seq) == final:
                allocator.free(seq)
                del running[seq]
                completed += step >= warmup
    utilisation, fragmentation, count = (fmean(column) for column in zip(*samples))
    return dict(zip(METRICS, (utilisation, fragmentation, count, completed, evictions)))


def run_contiguous(seed, steps=STEPS, warmup=WARMUP):
    """Reserve MAX_LENGTH slots per request. Equal regions, so never any eviction."""
    stream, regions = request_stream(seed), POOL_SLOTS // MAX_LENGTH
    running, completed, samples = [], 0, []  # each entry: [length, final]
    for step in range(steps):
        while len(running) < regions:
            running.append(list(next(stream)))
        for entry in running:
            entry[0] += 1
        if step >= warmup:
            live = sum(length for length, _ in running)
            reserved = len(running) * MAX_LENGTH
            samples.append((live / POOL_SLOTS, (reserved - live) / reserved, len(running)))
            completed += sum(length == final for length, final in running)
        running = [entry for entry in running if entry[0] < entry[1]]
    utilisation, fragmentation, count = (fmean(column) for column in zip(*samples))
    return dict(zip(METRICS, (utilisation, fragmentation, count, completed, 0)))


def averaged(run):
    results = [run(seed) for seed in SEEDS]
    return {metric: fmean(r[metric] for r in results) for metric in METRICS}


def measure():
    """[(label, metrics)], each averaged over SEEDS."""
    rows = [(f"paged, block {size}", averaged(lambda s, size=size: run_paged(size, s)))
            for size in BLOCK_SIZES]
    return rows + [("contiguous, 256 reserved", averaged(run_contiguous))]


def environment():
    return f"Python {platform.python_version()} on {platform.system()} {platform.machine()}"


def main():
    print(f"Synthetic workload; {environment()}; pool {POOL_SLOTS} slots; {STEPS} steps, "
          f"first {WARMUP} discarded; means over seeds {list(SEEDS)}\n")
    print("| Allocator | Utilisation | Internal fragmentation | Running | Completed | Evictions |")
    print("|---|---|---|---|---|---|")
    for label, m in measure():
        print(f"| {label} | {m['utilisation']:.1%} | {m['internal_fragmentation']:.1%} | "
              f"{m['running']:.1f} | {m['completed']:.0f} | {m['evictions']:.0f} |")


if __name__ == "__main__":
    main()
