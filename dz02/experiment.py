"""Высота BST на случайной перестановке и на возрастающей последовательности."""

import math
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dz02.bst import BST
from siaod.experiment import benchmark, parser, write_csv

SIZES = (100, 300, 1_000, 3_000, 10_000)


def build(keys):
    tree = BST()
    for key in keys:
        tree.insert(key)
    return tree


def measurements(root):
    """Вернуть высоту в рёбрах, число узлов и среднюю глубину."""
    if root is None:
        return -1, 0, 0.0
    stack = [(root, 0)]
    height, count, depth_sum = 0, 0, 0
    while stack:
        node, depth = stack.pop()
        count += 1
        depth_sum += depth
        height = max(height, depth)
        if node.right is not None:
            stack.append((node.right, depth + 1))
        if node.left is not None:
            stack.append((node.left, depth + 1))
    return height, count, depth_sum / count


def inorder(root):
    keys, stack = [], []
    while stack or root is not None:
        while root is not None:
            stack.append(root)
            root = root.left
        root = stack.pop()
        keys.append(root.key)
        root = root.right
    return keys


def self_check(seed):
    assert measurements(build([]).root) == (-1, 0, 0.0)
    assert measurements(build([42, 42]).root) == (0, 1, 0.0)
    assert measurements(build([4, 2, 6, 1, 3, 5, 7]).root) == (2, 7, 10 / 7)
    for keys in (range(2048), range(2047, -1, -1)):
        root = build(keys).root
        assert measurements(root) == (2047, 2048, 1023.5)
        assert inorder(root) == sorted(keys)

    rng = random.Random(seed)
    for _ in range(300):
        keys = rng.choices(range(-80, 81), k=rng.randrange(101))
        tree = build(keys)
        expected = sorted(set(keys))
        assert inorder(tree.root) == expected
        assert measurements(tree.root)[1] == len(expected)
        assert tree.search(81) is False
        assert all(tree.search(key) for key in expected)


def run_experiment(seed):
    rng = random.Random(seed)
    rows = []
    for n in SIZES:
        ordered = list(range(1, n + 1))
        shuffled = rng.sample(ordered, n)
        hits = rng.choices(ordered, k=256)
        misses = [n + 1] * 256
        for stream, keys in (("random", shuffled), ("ordered", ordered)):
            tree = build(keys)
            height, count, depth = measurements(tree.root)
            assert count == n and inorder(tree.root) == ordered
            if stream == "ordered":
                assert (height, depth) == (n - 1, (n - 1) / 2)
            hit_us = benchmark(lambda: [tree.search(key) for key in hits]) * 1e6 / len(hits)
            miss_us = benchmark(lambda: [tree.search(key) for key in misses]) * 1e6 / len(misses)
            rows.append((stream, n, height, depth, hit_us, miss_us))
    return rows


def plot_results(path, rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for metric, ax in enumerate(axes, start=2):
        for stream, label in (("random", "Случайный"), ("ordered", "По возрастанию")):
            points = [row for row in rows if row[0] == stream]
            ax.loglog([row[1] for row in points], [row[metric] for row in points],
                      marker="o", label=label)
        ax.loglog(SIZES, [math.log2(n) for n in SIZES], ":", color="#657388", label="log₂(n)")
        ax.loglog(SIZES, SIZES, "--", color="#3a4351", label="n")
        ax.set(xlabel="Число ключей n", ylabel="Число рёбер",
               title=("Высота BST", "Средняя глубина узла")[metric - 2])
        ax.grid(True, which="major", alpha=0.25)
    axes[0].legend()
    fig.savefig(path, dpi=145)
    plt.close(fig)


def main():
    args = parser(__doc__, "dz02").parse_args()
    seed = 30 + args.variant
    self_check(seed)
    print("BST: граничные деревья, цепи длиной 2048 и 300 случайных тестов прошли.")
    if not args.check_only:
        rows = run_experiment(seed)
        write_csv(args.out / "benchmark.csv",
                  ("stream", "n", "height", "mean_depth", "hit_us", "miss_us"), rows)
        plot_results(args.out / "bst.png", rows)


if __name__ == "__main__":
    main()
