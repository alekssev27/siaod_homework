"""Четырёхшаговая верификация исходной и исправленной сортировок."""

import random
import sys
from collections import Counter

from dz01.original import quicksort
from siaod.experiment import benchmark, parser, write_csv, write_json

SIZES = (64, 128, 256, 512, 896, 1536, 3072, 6144)


def inspect(sort, data):
    expected = sorted(data)
    original = list(data)
    result = sort(original)
    return {
        "ordered": all(a <= b for a, b in zip(result, result[1:])),
        "permutation": Counter(result) == Counter(data),
        "matches_sorted": result == expected,
        "input_preserved": original == data,
    }


def verify(sort, seed):
    rng = random.Random(seed)
    examples = {
        "empty": [], "singleton": [8], "two": [2, -1], "two_equal": [0, 0],
        "equal": [7] * 30, "ordered": list(range(-20, 20)),
        "reversed": list(range(19, -21, -1)),
        "random_mixed": rng.choices(range(-5, 6), k=40),
    }
    checks = {name: inspect(sort, data) for name, data in examples.items()}
    failures = Counter()
    mismatches = 0
    for _ in range(500):
        n = rng.randrange(257)
        data = rng.choices(range(-35, 36), k=n)
        results = inspect(sort, data)
        failures.update(key for key, passed in results.items() if not passed)
        mismatches += not all(results.values())
    example = [0, 0]
    return {
        "examples": checks,
        "random_cases": 500,
        "random_failed": mismatches,
        "random_failure_counts": dict(sorted(failures.items())),
        "counterexample": {"input": example, "output": sort(example), "expected": example},
    }


def run_benchmarks(sorters, seed):
    rng = random.Random(seed)
    for n in SIZES:
        ordered = list(range(n))
        shuffled = rng.sample(ordered, n)
        for label, data in (("random", shuffled), ("ordered", ordered),
                            ("reversed", ordered[::-1])):
            for version, sort in sorters:
                try:
                    seconds = benchmark(lambda: sort(data))
                except RecursionError:
                    yield (version, label, n, "", "RecursionError")
                else:
                    yield (version, label, n, seconds * 1000, "OK")


def main():
    cli = parser(__doc__, "dz01")
    cli.add_argument("--original-only", action="store_true")
    args = cli.parse_args()
    seed = 30 + args.variant
    sorters = [("original", quicksort)]
    if not args.original_only:
        from dz01.fixed import merge_sort
        sorters.append(("fixed", merge_sort))

    results = {version: verify(sort, seed) for version, sort in sorters}
    if "fixed" in results:
        fixed = results["fixed"]
        assert fixed["random_failed"] == 0
        assert all(all(case.values()) for case in fixed["examples"].values())
        for data in (list(range(10_000)), list(range(10_000, 0, -1)), [3] * 10_000):
            assert all(inspect(merge_sort, data).values())

    for version, result in results.items():
        print(f"{version}: расхождений {result['random_failed']} из 500")
    if not args.check_only:
        rows = list(run_benchmarks(sorters, seed))
        if "fixed" in results:
            assert all(row[-1] == "OK" for row in rows if row[0] == "fixed")
        write_csv(args.out / "benchmark.csv", ("version", "input", "n", "ms", "status"), rows)
        write_json(args.out / "verification.json", {
            "variant": args.variant, "seed": seed, "recursion_limit": sys.getrecursionlimit(),
            "results": results,
        })


if __name__ == "__main__":
    main()
