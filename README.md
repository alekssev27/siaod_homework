# Домашние работы по СиАОД

Вариант **17**, seed **47**. Решения четырёх заданий из раздела [Cases курса](https://github.com/alekssev27/siaod_labs/tree/c0399f8149fd11e2c3d14e314f2fbf486128f962/data-structures-and-algorithms/Cases).

| Работа | Что проверено | Материалы |
| --- | --- | --- |
| ДЗ 1. Верификация сортировки | Дубликаты, предел рекурсии и повторная проверка сортировки слиянием | [Отчёт](dz01/README.md) · [Код](dz01/verify.py) |
| ДЗ 2. Высота BST | Случайные и упорядоченные вставки до 10 000 ключей | [Отчёт](dz02/README.md) · [Код](dz02/experiment.py) |
| ДЗ 3. Аномалии в журнале ОС | Частоты, всплески, сигнатуры, precision и recall | [Отчёт](dz03/README.md) · [Код](dz03/detect.py) |
| ДЗ 4. Подбор вакансий | Точный косинусный поиск и LSH, время запроса и recall@10 | [Отчёт](dz04/README.md) · [Код](dz04/match.py) |

## Воспроизведение

Из корня репозитория на Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/generate_data.py --variant 17 --only logs
python scripts/generate_data.py --variant 17 --only embeddings
python -m dz01.verify --variant 17
python -m dz02.experiment --variant 17
python -m dz03.detect --variant 17 --answers data/generated/logs_answers.json
python -m dz04.match --variant 17
```

Команды запускают встроенные проверки и записывают результаты в каталоги `results/`. Флаги `--check-only` и `--out <каталог>` запускают только проверки и меняют место записи соответственно. Для ДЗ 3 и 4 флаг `--data <каталог>` задаёт путь к данным с паспортом соответствующего варианта. Синтетические наборы генерируются локально.

## Условия измерений

Apple M2, macOS 15.7.3, CPython 3.14.6, NumPy 2.5.5, Matplotlib 3.11.2. Замеры шли последовательно, на одной машине от батареи. Питание от сети указано в [методике курса](https://github.com/alekssev27/siaod_labs/blob/c0399f8149fd11e2c3d14e314f2fbf486128f962/data-structures-and-algorithms/docs/reproducibility.md). В каждом замере один прогрев и медиана пяти повторов по `time.perf_counter()`. Для NumPy переменные `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS` и `VECLIB_MAXIMUM_THREADS` выставлены в `1`. Абсолютное время зависит от среды.

При подготовке решений использован ИИ. Проверки, исходные результаты экспериментов и разбор ограничений приведены в каждом отчёте. [Происхождение материалов и лицензия](LICENSE.md).
