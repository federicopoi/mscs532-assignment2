"""
divide_and_conquer_benchmark.py

MSCS-532 Assignment 2: Analyzing and Implementing Divide-and-Conquer Algorithms

Implements Merge Sort and Quick Sort, then benchmarks both on sorted,
reverse-sorted, and random integer arrays across a range of input sizes.
Records execution time (via time.perf_counter) and peak auxiliary memory
(via tracemalloc), writes the results to a CSV file, and saves two PNG
figures (timing and memory) for inclusion in the written report.

Run:  python divide_and_conquer_benchmark.py
"""

import time
import random
import csv
import tracemalloc

import matplotlib
matplotlib.use("Agg")           # save figures to files; no display window needed
import matplotlib.pyplot as plt


# Fixed seed so the "random" arrays are identical every run (reproducibility).
random.seed(42)


# ----------------------------------------------------------------------
# Merge Sort  --  stable, guaranteed O(n log n), needs O(n) extra memory
# Recurrence: T(n) = 2T(n/2) + Theta(n)
# ----------------------------------------------------------------------
def merge_sort(arr):
    """Return a new sorted list. Splits the list in half, sorts each half
    recursively, then merges the two sorted halves back together."""
    if len(arr) <= 1:                       # base case: 0 or 1 element is sorted
        return arr
    mid = len(arr) // 2                      # divide
    left = merge_sort(arr[:mid])             # conquer left half
    right = merge_sort(arr[mid:])            # conquer right half
    return _merge(left, right)               # combine


def _merge(left, right):
    """Merge two already-sorted lists into one sorted list."""
    merged = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:              # <= keeps equal elements in order (stable)
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
    merged.extend(left[i:])                  # append whatever is left over
    merged.extend(right[j:])
    return merged


# ----------------------------------------------------------------------
# Quick Sort  --  in-place, O(n log n) average, O(n^2) worst case
# Uses a LAST-element pivot (Lomuto partition) on purpose: this makes
# sorted and reverse-sorted input the worst case, which is the whole
# point of the theory-vs-practice comparison.
# Average recurrence: T(n) = 2T(n/2) + Theta(n)
# Worst-case recurrence: T(n) = T(n-1) + Theta(n)  ->  Theta(n^2)
# ----------------------------------------------------------------------
def quick_sort(arr, low, high):
    """Sort arr[low..high] in place.

    After each partition we recurse into the SMALLER partition and loop on the
    larger one (tail-call elimination). This bounds the recursion depth to
    O(log n) even in the worst case, so a naive-pivot quadratic run shows up as
    slow runtime rather than a stack overflow. The time complexity is
    unchanged; only the stack usage is."""
    while low < high:
        p = _partition(arr, low, high)       # divide around the pivot
        if p - low < high - p:               # left side is smaller
            quick_sort(arr, low, p - 1)      # recurse on the small side
            low = p + 1                       # loop on the large side
        else:                                # right side is smaller
            quick_sort(arr, p + 1, high)     # recurse on the small side
            high = p - 1                      # loop on the large side
    # combine step is trivial: partitioning already places the pivot correctly


def _partition(arr, low, high):
    """Lomuto partition using the last element as the pivot. Returns the
    final index of the pivot."""
    pivot = arr[high]
    i = low - 1                              # boundary of elements < pivot
    for j in range(low, high):
        if arr[j] <= pivot:
            i += 1
            arr[i], arr[j] = arr[j], arr[i]  # swap smaller element left
    arr[i + 1], arr[high] = arr[high], arr[i + 1]   # put pivot in place
    return i + 1


# ----------------------------------------------------------------------
# Dataset generators
# ----------------------------------------------------------------------
def make_dataset(kind, n):
    if kind == "sorted":
        return list(range(n))
    if kind == "reverse":
        return list(range(n, 0, -1))
    if kind == "random":
        return [random.randint(0, n) for _ in range(n)]
    raise ValueError(kind)


# ----------------------------------------------------------------------
# Measurement helpers
# ----------------------------------------------------------------------
TRIALS = 3          # repeat timing runs and keep the best (least noisy) time


def time_sort(algo, data):
    """Return the best wall-clock time (seconds) over TRIALS runs, each on a
    FRESH copy of the data. Returns None if the run exceeds the recursion
    limit (Quick Sort worst case)."""
    best = None
    for _ in range(TRIALS):
        work = data.copy()                   # fresh copy so each trial is identical
        try:
            start = time.perf_counter()
            if algo == "merge":
                merge_sort(work)
            else:
                quick_sort(work, 0, len(work) - 1)
            elapsed = time.perf_counter() - start
        except RecursionError:
            return None                      # worst-case depth exceeded the limit
        if best is None or elapsed < best:
            best = elapsed
    return best


def memory_sort(algo, data):
    """Return peak auxiliary memory (in KB) allocated by the sort. The working
    copy is created BEFORE tracing starts, so we measure only what the sort
    itself allocates on top of the existing list."""
    work = data.copy()
    tracemalloc.start()
    try:
        if algo == "merge":
            merge_sort(work)
        else:
            quick_sort(work, 0, len(work) - 1)
    except RecursionError:
        tracemalloc.stop()
        return None
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / 1024.0                     # bytes -> KB


# ----------------------------------------------------------------------
# Run the benchmark
# ----------------------------------------------------------------------
SIZES = [100, 500, 1000, 2000, 5000]
KINDS = ["sorted", "reverse", "random"]
ALGOS = [("merge", "Merge Sort"), ("quick", "Quick Sort")]

rows = []
print(f"{'Algorithm':<12}{'Distribution':<14}{'n':>8}{'Time (s)':>14}{'Peak (KB)':>14}")
print("-" * 62)

for kind in KINDS:
    for n in SIZES:
        data = make_dataset(kind, n)
        for algo_key, algo_name in ALGOS:
            t = time_sort(algo_key, data)
            m = memory_sort(algo_key, data)
            rows.append({
                "algorithm": algo_name,
                "distribution": kind,
                "n": n,
                "time_s": t,
                "peak_kb": m,
            })
            t_str = "RecursionErr" if t is None else f"{t:.6f}"
            m_str = "n/a" if m is None else f"{m:.1f}"
            print(f"{algo_name:<12}{kind:<14}{n:>8}{t_str:>14}{m_str:>14}")
    print("-" * 62)


# ----------------------------------------------------------------------
# Write results to CSV
# ----------------------------------------------------------------------
with open("results.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["algorithm", "distribution", "n", "time_s", "peak_kb"])
    writer.writeheader()
    writer.writerows(rows)
print("\nWrote results.csv")


# ----------------------------------------------------------------------
# Figure 1: execution time vs n, one panel per distribution
# ----------------------------------------------------------------------
def series(algo_name, kind, field):
    xs, ys = [], []
    for r in rows:
        if r["algorithm"] == algo_name and r["distribution"] == kind and r[field] is not None:
            xs.append(r["n"])
            ys.append(r[field])
    return xs, ys


fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, kind in zip(axes, KINDS):
    for algo_key, algo_name in ALGOS:
        xs, ys = series(algo_name, kind, "time_s")
        ax.plot(xs, ys, marker="o", label=algo_name)
    ax.set_title(f"{kind.capitalize()} input")
    ax.set_xlabel("Input size (n)")
    ax.set_ylabel("Execution time (seconds)")
    ax.grid(True, alpha=0.3)
    ax.legend()
fig.suptitle("Merge Sort vs Quick Sort — Execution Time by Input Distribution")
fig.tight_layout()
fig.savefig("timing.png", dpi=120)
print("Saved timing.png")


# ----------------------------------------------------------------------
# Figure 2: peak memory vs n (random input is representative)
# ----------------------------------------------------------------------
fig2, ax2 = plt.subplots(figsize=(7, 4.5))
for algo_key, algo_name in ALGOS:
    xs, ys = series(algo_name, "random", "peak_kb")
    ax2.plot(xs, ys, marker="s", label=algo_name)
ax2.set_title("Peak Auxiliary Memory vs Input Size (random input)")
ax2.set_xlabel("Input size (n)")
ax2.set_ylabel("Peak memory (KB)")
ax2.grid(True, alpha=0.3)
ax2.legend()
fig2.tight_layout()
fig2.savefig("memory.png", dpi=120)
print("Saved memory.png")
