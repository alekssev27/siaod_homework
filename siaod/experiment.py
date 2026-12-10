"""Общие операции для воспроизводимых экспериментов."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
REPEATS = 5


def parser(description, folder, dataset=None):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--variant", type=int, default=17)
    cli.add_argument("--out", type=Path, default=ROOT / folder / "results")
    cli.add_argument("--check-only", action="store_true")
    if dataset:
        cli.add_argument("--data", type=Path, default=ROOT / "data" / "generated")
    return cli


def check_data(path, variant, dataset):
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["variant"] != variant or manifest["seed"] != 30 + variant:
        raise ValueError(f"{path}: паспорт не соответствует варианту {variant}")
    if dataset not in manifest["sets"]:
        raise ValueError(f"{path}: набор {dataset} не сгенерирован")


def benchmark(run, repeats=REPEATS):
    run()
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        run()
        samples.append(perf_counter() - start)
    return median(samples)


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
