"""Fragmentation and utilisation of the paged allocator on a SYNTHETIC workload.

Run from the repo root:  .venv/bin/python -m scripts.measure_fragmentation
These are slot counts from an invented workload: not speed, and not real traffic.

Workload: an endless queue of requests; prompt and output lengths are each uniform in
1..128. At each step, queued requests are admitted in order while their prompt fits,
then every running sequence grows by one token (oldest first) and finishes at its
target length. If growth finds no free block, that sequence is evicted, loses its
progress and goes to the front of the queue.
Baseline: each request reserves one contiguous region of 256 slots until it finishes.

Admission headroom (0, 5, 10 or 20% of the pool, fixed before the first headroom run)
uses one rule for both: admit only if, after taking the request's initial memory (paged:
the prompt in whole blocks; baseline: 256 slots), the free slots are still at least
that share of the pool. Running sequences may grow into the headroom. The baseline
reserves the full length up front, so headroom can only leave its capacity idle.

Goodput: prompt + output tokens of requests that finish in the measured steps, divided
by the number of measured steps. Work repeated after an eviction counts only once.

Read utilisation together with completed requests. Greedy admission keeps no room for
growth, so the paged runs evict often, and utilisation counts tokens that an eviction
later throws away. High utilisation here does not mean more work finished.
"""

import platform
import random
from collections import deque
from functools import partial
from statistics import fmean

from src.engine.block_allocator import BlockAllocator, OutOfBlocks

POOL_SLOTS, MAX_LENGTH, MAX_PART = 4096, 256, 128
STEPS, WARMUP, SEEDS = 4000, 500, range(5)
BLOCK_SIZES = [1, 4, 8, 16, 32, 64, 128]
HEADROOMS = [0, 5, 10, 20]  # percent of the pool; chosen before running, not tuned
METRICS = ["utilisation", "internal_fragmentation", "running", "completed", "goodput",
           "evictions"]


def request_stream(seed):
    """Endless (prompt_length, final_length) pairs; the same seed gives the same pairs."""
    rng = random.Random(seed)
    while True:
        prompt = rng.randint(1, MAX_PART)
        yield prompt, prompt + rng.randint(1, MAX_PART)


def can_admit(free_slots_after, headroom):
    """The one admission rule for both allocators. Integer arithmetic, no rounding."""
    return free_slots_after >= 0 and free_slots_after * 100 >= headroom * POOL_SLOTS


def run_paged(block_size, seed, headroom=0, steps=STEPS, warmup=WARMUP):
    allocator = BlockAllocator(POOL_SLOTS // block_size, block_size)
    stream, queue, running = request_stream(seed), deque(), {}  # id -> (prompt, final)
    next_id = completed = completed_tokens = evictions = 0
    samples = []
    for step in range(steps):
        while True:  # admit in order while the next prompt fits
            if not queue:
                queue.append(next(stream))
            prompt_blocks = -(-queue[0][0] // block_size)  # ceiling division
            free_after = (allocator.free_blocks - prompt_blocks) * block_size
            if not can_admit(free_after, headroom):
                break
            allocator.allocate(next_id, queue[0][0])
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
                completed_tokens += final if step >= warmup else 0
    utilisation, fragmentation, count = (fmean(column) for column in zip(*samples))
    goodput = completed_tokens / len(samples)
    return dict(zip(METRICS, (utilisation, fragmentation, count, completed, goodput, evictions)))


def run_contiguous(seed, headroom=0, steps=STEPS, warmup=WARMUP):
    """Reserve MAX_LENGTH slots per request. Equal regions, so never any eviction."""
    stream = request_stream(seed)
    running, samples = [], []  # each running entry: [length, final]
    completed = completed_tokens = 0
    for step in range(steps):
        while can_admit(POOL_SLOTS - (len(running) + 1) * MAX_LENGTH, headroom):
            running.append(list(next(stream)))
        for entry in running:
            entry[0] += 1
        if step >= warmup:
            live = sum(length for length, _ in running)
            reserved = len(running) * MAX_LENGTH
            samples.append((live / POOL_SLOTS, (reserved - live) / reserved, len(running)))
            finished = [final for length, final in running if length == final]
            completed += len(finished)
            completed_tokens += sum(finished)
        running = [entry for entry in running if entry[0] < entry[1]]
    utilisation, fragmentation, count = (fmean(column) for column in zip(*samples))
    goodput = completed_tokens / len(samples)
    return dict(zip(METRICS, (utilisation, fragmentation, count, completed, goodput, 0)))


def averaged(run):
    results = [run(seed) for seed in SEEDS]
    return {metric: fmean(r[metric] for r in results) for metric in METRICS}


def measure():
    """[(headroom, label, metrics)] for every setting, each averaged over SEEDS."""
    rows = []
    for headroom in HEADROOMS:
        for size in BLOCK_SIZES:
            run = partial(run_paged, size, headroom=headroom)
            rows.append((headroom, f"paged, block {size}", averaged(run)))
        run = partial(run_contiguous, headroom=headroom)
        rows.append((headroom, "contiguous, 256 reserved", averaged(run)))
    return rows


def environment():
    return f"Python {platform.python_version()} on {platform.system()} {platform.machine()}"


def main():
    print(f"Synthetic workload; {environment()}; pool {POOL_SLOTS} slots; {STEPS} steps, "
          f"first {WARMUP} discarded; means over seeds {list(SEEDS)}\n")
    print("| Headroom | Allocator | Completed | Goodput (tokens/step) | Evictions | "
          "Internal fragmentation | Utilisation | Running |")
    print("|---|---|---|---|---|---|---|---|")
    for headroom, label, m in measure():
        print(f"| {headroom}% | {label} | {m['completed']:.1f} | {m['goodput']:.2f} | "
              f"{m['evictions']:.1f} | {m['internal_fragmentation']:.1%} | "
              f"{m['utilisation']:.1%} | {m['running']:.1f} |")


if __name__ == "__main__":
    main()
