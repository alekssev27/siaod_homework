"""Точный косинусный поиск и LSH по случайным гиперплоскостям."""

import csv
import heapq
import json
import math
from statistics import mean

import numpy as np

from siaod.experiment import benchmark, check_data, parser, write_csv, write_json
from siaod.hash_table import HashTable

K = 10
BITS = (4, 8, 12, 16)


def unit_vectors(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if np.any(~np.isfinite(norms) | (norms == 0)):
        raise ValueError("Косинусная близость определена для конечных ненулевых векторов")
    return vectors / norms


def load_vectors(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        if not header or header[0] != "id" or len(header) < 2:
            raise ValueError(f"{path}: ожидался заголовок id и координаты")
        ids, vectors = [], []
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"{path}:{reader.line_num}: неверная размерность")
            ids.append(row[0])
            vectors.append([float(value) for value in row[1:]])
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: идентификаторы должны быть уникальны")
    return ids, unit_vectors(np.asarray(vectors).reshape(len(ids), len(header) - 1))


def exact_top_k(query, base, k, candidates=None):
    """Сканировать единичные векторы. При равной близости первым идёт меньший индекс."""
    count = len(base) if candidates is None else len(candidates)
    if k <= 0 or count == 0:
        return []
    if candidates is None:
        indices, vectors = range(count), base
    else:
        indices, vectors = candidates, base[np.asarray(candidates)]
    scores = np.einsum("ij,j->i", vectors, query)
    best = heapq.nlargest(min(k, count), ((score, -index) for score, index in zip(scores, indices)))
    return [-index for _, index in best]


def signature(vector, planes):
    signs = np.einsum("ij,j->i", planes, vector) >= 0
    code = 0
    for bit in signs:
        code = (code << 1) | int(bit)
    return code


class LSH:
    def __init__(self, base, planes):
        self.base = base
        self.planes = planes
        self.table = HashTable(int)
        for index, vector in enumerate(base):
            code = signature(vector, planes)
            group = self.table.get(code)
            if group is None:
                self.table.put(code, [index])
            else:
                group.append(index)

    def candidates(self, query):
        return self.table.get(signature(query, self.planes), ())

    def search(self, query, k):
        return exact_top_k(query, self.base, k, self.candidates(query))


def recall_at_k(exact, approximate):
    return len(set(exact).intersection(approximate)) / len(exact) if exact else 1.0


def reference_top_k(query, base, k, candidates=None):
    indices = range(len(base)) if candidates is None else candidates
    return sorted(
        indices, key=lambda index: (
            -math.fsum(float(a) * float(b) for a, b in zip(base[index], query)), index)
    )[:k]


def check_index(index):
    index.table.check_invariant()
    stored = []
    for code, candidates in index.table.items():
        assert all(signature(index.base[row], index.planes) == code for row in candidates)
        stored.extend(candidates)
    assert sorted(stored) == list(range(len(index.base)))


def self_check(seed):
    query = np.array([1.0, 0.0])
    base = unit_vectors([[2, 0], [1, 0], [0, 1], [-1, 0]])
    assert exact_top_k(query, base, 10) == [0, 1, 2, 3]
    assert exact_top_k(query, base[:1], 10) == [0]
    assert exact_top_k(query, base[:0], 10) == []
    assert exact_top_k(query, base, 0) == []
    assert signature(query, np.eye(2)) == 3
    assert LSH(base[3:], np.eye(2)).search(query, 10) == []
    assert recall_at_k([0, 1], [1, 4]) == 0.5
    assert recall_at_k([0, 1], []) == 0
    try:
        unit_vectors([0, 0])
    except ValueError:
        pass
    else:
        raise AssertionError("Нулевой вектор должен отклоняться")

    rng = np.random.default_rng(seed)
    for _ in range(300):
        size, dim, k = (int(rng.integers(1, hi)) for hi in (50, 25, 30))
        base = unit_vectors(rng.normal(size=(size, dim)))
        query = unit_vectors(rng.normal(size=dim))
        index = LSH(base, rng.normal(size=(3, dim)))
        check_index(index)
        assert exact_top_k(query, base, k) == reference_top_k(query, base, k)
        expected_candidates = [
            row for row, vector in enumerate(base)
            if signature(vector, index.planes) == signature(query, index.planes)]
        assert list(index.candidates(query)) == expected_candidates
        assert index.search(query, k) == reference_top_k(query, base, k, expected_candidates)


def run_experiment(resumes, vacancies, ground_truth, k, seed):
    resume_ids, queries = resumes
    vacancy_ids, base = vacancies
    if not len(base) or not len(queries) or base.shape[1] != queries.shape[1]:
        raise ValueError("Оба набора должны быть непустыми и иметь одинаковую размерность")
    if set(resume_ids) != set(ground_truth):
        raise ValueError("Эталон должен содержать соответствия для каждого резюме")
    known_ids = set(vacancy_ids)
    relevant = [set(ground_truth[resume_id]) for resume_id in resume_ids]
    if any(not ids or not ids <= known_ids for ids in relevant):
        raise ValueError("Эталон содержит пустой список или неизвестные ID вакансий")

    def exact_batch():
        return [exact_top_k(query, base, k) for query in queries]

    exact = exact_batch()
    for query_num in np.linspace(0, len(queries) - 1, 20, dtype=int):
        assert exact[query_num] == reference_top_k(queries[query_num], base, k)
    returned = sum(map(len, exact))
    relevant_count = sum(len({vacancy_ids[j] for j in top} & truth)
                         for top, truth in zip(exact, relevant))
    exact_us = benchmark(exact_batch) * 1e6 / len(queries)
    rows = [("exact", "", exact_us, 1.0, len(base), 0.0, 0, "")]
    planes = np.random.default_rng(seed).normal(size=(max(BITS), base.shape[1]))
    for bits in BITS:
        index = LSH(base, planes[:bits])
        check_index(index)

        def approximate_batch():
            return [index.search(query, k) for query in queries]

        ranked = approximate_batch()
        for exact_ids, approx_ids in zip(exact, ranked):
            assert [row for row in approx_ids if row in exact_ids] == [
                row for row in exact_ids if row in approx_ids]
        recall = mean(recall_at_k(a, b) for a, b in zip(exact, ranked))
        candidates = [len(index.candidates(query)) for query in queries]
        query_us = benchmark(approximate_batch) * 1e6 / len(queries)
        build_ms = benchmark(lambda: LSH(base, planes[:bits])) * 1000
        rows.append(("lsh", bits, query_us, recall, mean(candidates),
                     mean(count == 0 for count in candidates), build_ms, index.table.size))

    summary = {
        "resumes": len(queries), "vacancies": len(base), "dimensions": base.shape[1],
        "k": k, "exact_relevant_returned": relevant_count, "exact_returned": returned,
        "exact_precision_against_clusters": relevant_count / returned,
        "mean_ground_truth_cluster_size": mean(map(len, relevant)),
        "reference_ranking_sample": 20,
    }
    return rows, summary


def main():
    cli = parser(__doc__, "dz04", dataset="embeddings")
    cli.add_argument("--k", type=int, default=K)
    args = cli.parse_args()
    if args.k < 1:
        cli.error("--k должен быть положительным")
    seed = 30 + args.variant
    self_check(seed)
    print("Поиск: граничные случаи, бакеты и 300 случайных сверок с эталоном прошли.")
    if args.check_only:
        return
    check_data(args.data, args.variant, "embeddings")
    resumes = load_vectors(args.data / "embeddings_resumes.csv")
    vacancies = load_vectors(args.data / "embeddings_vacancies.csv")
    ground_truth = json.loads((args.data / "embeddings_ground_truth.json").read_text(
        encoding="utf-8"))["matches"]
    rows, summary = run_experiment(resumes, vacancies, ground_truth, args.k, seed)
    write_csv(args.out / "benchmark.csv",
              ("method", "m", "query_us", "recall_at_k", "mean_candidates",
               "empty_share", "build_ms", "buckets"), rows)
    write_json(args.out / "summary.json", summary)
    for method, bits, query_us, recall, *_ in rows:
        print(f"{method} {bits}: {query_us:.2f} мкс/запрос, recall@{args.k}={recall:.4f}")


if __name__ == "__main__":
    main()
