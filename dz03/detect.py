"""Частоты, всплески и сигнатуры в синтетическом журнале событий."""

import csv
import json
import math
import random
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import NamedTuple

from scripts.generate_data import SIGNATURES
from siaod.experiment import benchmark, check_data, parser, write_csv, write_json
from siaod.hash_table import HashTable

WINDOW = 10.0
EVENT_TYPES = ("login", "net_conn", "exec")
THRESHOLD = 10
PATTERNS = tuple(pattern for signature in SIGNATURES for _, pattern in signature["steps"])
EPOCH = datetime(1970, 1, 1)


class Record(NamedTuple):
    time: float
    process: str
    event_type: str
    details: str


class Burst(NamedTuple):
    event_type: str
    anchor_line: int
    start: float
    end: float
    count: int


def parse_log(path):
    records = []
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=";")
        if reader.fieldnames != ["timestamp", "process", "event_type", "details"]:
            raise ValueError(f"{path}: неверный заголовок CSV")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num}: неверное число полей")
            value = row["timestamp"]
            try:
                time = float(value)
            except ValueError:
                date = datetime.fromisoformat(value)
                time = ((date - EPOCH).total_seconds() if date.tzinfo is None
                        else date.timestamp())
            if not math.isfinite(time) or (records and time < records[-1].time):
                raise ValueError(f"{path}:{reader.line_num}: время должно не убывать")
            records.append(Record(time, row["process"], row["event_type"], row["details"]))
    return records


def hash_event(key):
    value = 2166136261
    for field in key:
        for character in field:
            value = ((value ^ ord(character)) * 16777619) & 0xFFFFFFFF
        value = ((value ^ 0x110000) * 16777619) & 0xFFFFFFFF
    return value


def event_frequencies(records):
    frequencies = HashTable(hash_event)
    for record in records:
        key = (record.process, record.event_type)
        frequencies.put(key, frequencies.get(key, 0) + 1)
    return frequencies


def burst_windows(records, event_types, window, threshold):
    """Вернуть окна и объединение меток строк нужного типа внутри этих окон."""
    if window <= 0 or threshold < 0:
        raise ValueError("Требуются window > 0 и threshold >= 0")
    selected = {event_type: [] for event_type in event_types}
    for line, record in enumerate(records):
        if record.event_type in selected:
            selected[record.event_type].append((line, record.time))

    windows, lines = [], set()
    for event_type, events in selected.items():
        left = right = covered = 0
        for anchor, (line, start) in enumerate(events):
            if events[left][1] != start:
                left = anchor
            end = start + window
            while right < len(events) and events[right][1] < end:
                right += 1
            count = right - left
            if count > threshold:
                windows.append(Burst(event_type, line, start, end, count))
                for index in range(max(covered, left), right):
                    lines.add(events[index][0])
                covered = right
    return windows, lines


def prefix_function(pattern):
    prefix = [0] * len(pattern)
    matched = 0
    for i in range(1, len(pattern)):
        while matched and pattern[i] != pattern[matched]:
            matched = prefix[matched - 1]
        if pattern[i] == pattern[matched]:
            matched += 1
        prefix[i] = matched
    return prefix


def find_all(text, pattern, prefix):
    if not pattern:
        return list(range(len(text) + 1))
    found, matched = [], 0
    for i, character in enumerate(text):
        while matched and character != pattern[matched]:
            matched = prefix[matched - 1]
        if character == pattern[matched]:
            matched += 1
        if matched == len(pattern):
            found.append(i - len(pattern) + 1)
            matched = prefix[matched - 1]
    return found


def find_signatures(records, patterns):
    prepared = [(pattern, prefix_function(pattern)) for pattern in patterns]
    return [
        (line, pattern, offset)
        for line, record in enumerate(records)
        for pattern, prefix in prepared
        for offset in find_all(record.details, pattern, prefix)
    ]


def naive_bursts(records, types, window, threshold):
    windows, found = [], set()
    for event_type in types:
        for anchor, record in enumerate(records):
            if record.event_type != event_type:
                continue
            start = record.time
            end = start + window
            matching = {line for line, item in enumerate(records)
                        if item.event_type == event_type and start <= item.time < end}
            if len(matching) > threshold:
                windows.append(Burst(event_type, anchor, start, end, len(matching)))
                found.update(matching)
    return windows, found


def reference_positions(text, pattern):
    offsets = []
    position = text.find(pattern)
    while position != -1:
        offsets.append(position)
        position = text.find(pattern, position + 1)
    return offsets


def self_check(seed):
    collisions = HashTable(lambda key: 0, capacity=2)
    for number in range(50):
        collisions.put(number, number)
    collisions.put(5, 500)
    collisions.check_invariant()
    assert collisions.size == 50 and collisions.get(5) == 500
    assert collisions.get(-1) is None and collisions.get(49) == 49
    assert burst_windows([], EVENT_TYPES, 10, 0) == ([], set())
    edge = [Record(t, "p", "login", "aaaa") for t in (0, 0, 9.5, 10)]
    assert burst_windows(edge, ("login",), 10, 2) == (
        [Burst("login", 0, 0, 10, 3), Burst("login", 1, 0, 10, 3)], {0, 1, 2})
    assert find_all("aaaa", "aa", prefix_function("aa")) == [0, 1, 2]
    assert find_all("", "", []) == [0]
    assert find_all("", "x", [0]) == []
    assert detector_metrics(set(), {1})["recall"] == 0
    assert detector_metrics({1}, set())["precision"] == 0

    rng = random.Random(seed)
    alphabet = "abéя🙂"
    for _ in range(300):
        timestamps = sorted(rng.choices(range(45), k=rng.randrange(45)))
        records = [Record(t, rng.choice("pq"), rng.choice(EVENT_TYPES), "ab")
                   for t in timestamps]
        threshold = rng.randrange(8)
        table = event_frequencies(records)
        table.check_invariant()
        assert dict(table.items()) == Counter((r.process, r.event_type) for r in records)
        assert burst_windows(records, EVENT_TYPES, WINDOW, threshold) == naive_bursts(
            records, EVENT_TYPES, WINDOW, threshold)
        text = "".join(rng.choices(alphabet, k=rng.randrange(65)))
        pattern = "".join(rng.choices(alphabet, k=rng.randrange(8)))
        assert find_all(text, pattern, prefix_function(pattern)) == reference_positions(text, pattern)


def detector_metrics(found, expected):
    true = found & expected
    return {
        "tp": len(true), "fp": len(found - expected), "fn": len(expected - found),
        "precision": len(true) / len(found) if found else 0.0,
        "recall": len(true) / len(expected) if expected else 0.0,
    }


def evaluate(found_bursts, found_signatures, path):
    """Файл-ответ читается после получения предсказаний."""
    expected = json.loads(path.read_text(encoding="utf-8"))
    burst_lines = {
        index for burst in expected["bursts"]
        for index in range(burst["start_index"], burst["end_index"] + 1)
    }
    signature_lines = {index for sig in expected["signatures"] for index in sig["indices"]}
    actual = found_bursts | found_signatures
    correct = burst_lines | signature_lines
    return {
        "combined": detector_metrics(actual, correct),
        "bursts": detector_metrics(found_bursts, burst_lines),
        "signatures": detector_metrics(found_signatures, signature_lines),
        "false_positives": sorted(actual - correct),
        "false_negatives": sorted(correct - actual),
    }


def iso(time):
    return (EPOCH + timedelta(seconds=time)).isoformat()


def main():
    cli = parser(__doc__, "dz03", dataset="logs")
    cli.add_argument("--event-types", nargs="+", default=EVENT_TYPES)
    cli.add_argument("--threshold", type=int, default=THRESHOLD)
    cli.add_argument("--signature", action="append", help="сигнатура, ключ можно повторять")
    cli.add_argument("--log", type=Path)
    cli.add_argument("--answers", type=Path, help="опциональная итоговая сверка")
    args = cli.parse_args()
    self_check(30 + args.variant)
    print("Детектор: проверены коллизии, границы окон, перекрытия и 300 случайных наборов.")
    if args.check_only:
        return
    if args.log is None:
        check_data(args.data, args.variant, "logs")
    records = parse_log(args.log or args.data / "logs_events.csv")
    patterns = args.signature or PATTERNS
    frequencies = event_frequencies(records)
    frequencies.check_invariant()
    assert dict(frequencies.items()) == Counter((r.process, r.event_type) for r in records)
    windows, bursts = burst_windows(records, args.event_types, WINDOW, args.threshold)
    hits = find_signatures(records, patterns)
    signatures = {line for line, _, _ in hits}
    write_csv(args.out / "frequencies.csv", ("process", "event_type", "count"),
              ((proc, event, count) for (proc, event), count in sorted(frequencies.items())))
    write_csv(args.out / "burst_windows.csv", ("event_type", "anchor_line", "start", "end", "count"),
              ((w.event_type, w.anchor_line, iso(w.start), iso(w.end), w.count) for w in windows))
    write_csv(args.out / "signature_hits.csv", ("line", "pattern", "offset"), hits)
    write_csv(args.out / "detected_lines.csv", ("line", "burst", "signature"),
              ((line, int(line in bursts), int(line in signatures)) for line in sorted(bursts | signatures)))
    sizes = [size for size in (1_000, 3_000, 10_000, 30_000, 100_000) if size < len(records)]
    sizes.append(len(records))
    rows = []
    for size in sizes:
        prefix = records[:size]
        rows.append((
            size,
            benchmark(lambda: event_frequencies(prefix)) * 1000,
            benchmark(lambda: burst_windows(prefix, args.event_types, WINDOW, args.threshold)) * 1000,
            benchmark(lambda: find_signatures(prefix, patterns)) * 1000,
        ))
    write_csv(args.out / "benchmark.csv", ("n", "frequency_ms", "burst_ms", "signature_ms"), rows)
    print(f"Строк: {len(records)}, окон: {len(windows)}, совпадений сигнатур: {len(hits)}")
    if args.answers:
        metrics = evaluate(bursts, signatures, args.answers)
        metrics["false_positive_records"] = [
            {"line": line, "timestamp": iso(records[line].time),
             "process": records[line].process, "event_type": records[line].event_type,
             "details": records[line].details}
            for line in metrics["false_positives"]
        ]
        write_json(args.out / "metrics.json", metrics)
        print(metrics["combined"])


if __name__ == "__main__":
    main()
