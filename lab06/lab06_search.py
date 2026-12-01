#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 6. Линейный, бинарный и интерполяционный поиск: сравнение (решение).

КИМ-06, вариант задаётся флагом ``--variant``; seed — ``30 + вариант``
(см. ``docs/reproducibility.md``).

Каждая функция поиска работает с отсортированным по неубыванию массивом и
возвращает пару ``(индекс найденного элемента или -1, число сравнений ключей)``.
Сравнением считается любое сопоставление искомого ключа с элементом массива,
включая проверки границ диапазона у интерполяционного поиска.

Запуск:
    python lab06_search.py --variant 23
    python lab06_search.py --variant 23 --out M4-search-and-hashing/attachments
"""
from __future__ import annotations

import argparse
import bisect
import math
import random
import statistics
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Параметры эксперимента (docs/reproducibility.md, п. 4)
# ---------------------------------------------------------------------------

SIZES = (1_000, 3_000, 10_000, 30_000, 100_000)
N_KEYS = 200                 # ключей в одной серии поисков
REPEATS = 5
DISTRIBUTIONS = ("uniform", "exponential")

# Худший случай интерполяционного поиска: плотная часть и один огромный выброс.
WORST_CASE_N = 30_000
WORST_CASE_KEYS = 100


# ---------------------------------------------------------------------------
# 1. Алгоритмы поиска (реализуются вручную; in/index/bisect — только эталон)
# ---------------------------------------------------------------------------


def linear_search(a: list[int], key: int) -> tuple[int, int]:
    """Линейный поиск первого вхождения key.

    Проход слева направо с досрочным выходом: в отсортированном массиве, как
    только встретился элемент больше key, дальнейший просмотр бесполезен.
    Возвращает (индекс первого вхождения или -1, число сравнений).
    Сложность: O(n) в худшем случае (ключ в конце или отсутствует справа),
    O(1) — в лучшем; среднее число сравнений ≈ n/2.
    """
    comparisons = 0
    for i, value in enumerate(a):
        comparisons += 1
        if value == key:
            return i, comparisons
        if value > key:
            return -1, comparisons
    return -1, comparisons


def binary_search(a: list[int], key: int) -> tuple[int, int]:
    """Бинарный поиск key в отсортированном массиве.

    Инвариант границ: если key присутствует, его индекс лежит в [lo, hi];
    изначально lo = 0, hi = n − 1, а после каждого шага отрезок строго
    уменьшается (lo = mid + 1 либо hi = mid − 1), поэтому цикл завершается.
    Возвращает (индекс любого вхождения или -1, число сравнений).
    Сложность: O(log n) — не более 2·⌈log₂(n+1)⌉ сравнений.
    """
    lo, hi = 0, len(a) - 1
    comparisons = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        comparisons += 1
        if a[mid] == key:
            return mid, comparisons
        comparisons += 1
        if a[mid] < key:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1, comparisons


def interpolation_search(a: list[int], key: int) -> tuple[int, int]:
    """Интерполяционный поиск key в отсортированном массиве.

    Позиция зонда оценивается по линейной модели значений:
    ``pos = lo + (key - a[lo]) * (hi - lo) // (a[hi] - a[lo])``.

    Защита от вырождения:
    * ключ вне [a[lo], a[hi]] — поиск сразу завершается (это и есть выход за
      пределы диапазона, а не деление на ноль);
    * ``a[hi] == a[lo]`` — весь отрезок состоит из равных значений, деление
      невозможно, ключ гарантированно совпадает с a[lo];
    * страховка от округления вниз — зонд зажимается в [lo, hi].

    Возвращает (индекс любого вхождения или -1, число сравнений).
    Сложность: O(log log n) в среднем на равномерно распределённых ключах,
    O(n) в худшем случае (сильно неравномерные данные).
    """
    lo, hi = 0, len(a) - 1
    comparisons = 0
    while lo <= hi:
        comparisons += 1
        if key < a[lo]:
            return -1, comparisons
        comparisons += 1
        if key > a[hi]:
            return -1, comparisons
        if a[lo] == a[hi]:
            comparisons += 1
            return lo, comparisons          # отрезок из равных значений, key совпал
        span = a[hi] - a[lo]
        pos = lo + (key - a[lo]) * (hi - lo) // span
        if pos < lo:                        # страховка от округления
            pos = lo
        elif pos > hi:
            pos = hi
        comparisons += 1
        if a[pos] == key:
            return pos, comparisons
        comparisons += 1
        if a[pos] < key:
            lo = pos + 1
        else:
            hi = pos - 1
    return -1, comparisons


# ---------------------------------------------------------------------------
# 2. Данные по варианту: два распределения, присутствующие/отсутствующие ключи
# ---------------------------------------------------------------------------


def make_dataset(n: int, distribution: str, rng: random.Random) -> list[int]:
    """Отсортированный массив n ключей.

    * ``uniform`` — равномерное распределение в [0, 10n);
    * ``exponential`` — экспоненциальное (значения сгущаются у нуля). Масштаб
      привязан к n: диапазон значений ≈ 50·n, поэтому различных значений много
      больше n и внутри диапазона остаются свободные целые для отсутствующих
      ключей. При фиксированном масштабе (например, expovariate(1/1000)) на
      n = 10⁵ массив покрывал бы все целые диапазона и «отсутствующих внутри
      диапазона» ключей просто не существовало бы.
    """
    if distribution == "uniform":
        return sorted(rng.randint(0, 10 * n) for _ in range(n))
    if distribution == "exponential":
        return sorted(int(rng.expovariate(1.0 / (50.0 * n))) for _ in range(n))
    raise ValueError(f"неизвестное распределение: {distribution!r}")


def pick_keys(a: list[int], rng: random.Random, count: int,
              present: bool) -> list[int]:
    """count ключей для серии поисков.

    Присутствующие берутся из массива (с повторами — это нормально: дубликаты
    ключей тоже проверяются). Отсутствующие — случайные целые внутри диапазона
    значений, которых нет в массиве; если свободных внутри не хватило, добор
    идёт за верхней границей.
    """
    if present:
        return [a[rng.randrange(len(a))] for _ in range(count)]
    have = set(a)
    low, high = a[0], a[-1]
    keys: list[int] = []
    attempts = 0
    limit = 200 * count
    while len(keys) < count and attempts < limit:
        attempts += 1
        candidate = rng.randint(low, high)
        if candidate not in have:
            keys.append(candidate)
    extra = high + 1
    while len(keys) < count:
        keys.append(extra)
        extra += 1
    return keys


# ---------------------------------------------------------------------------
# 3. Верификация: граничные случаи и сверка с эталоном (docs/ai-verification.md)
# ---------------------------------------------------------------------------


class SelfCheckError(Exception):
    """Нарушен контракт или инвариант реализации."""


def expect(condition: bool, message: str) -> None:
    """Явная проверка вместо assert: assert-ы исчезают при запуске python -O."""
    if not condition:
        raise SelfCheckError(message)


ALGORITHMS = [
    ("linear", linear_search),
    ("binary", binary_search),
    ("interpolation", interpolation_search),
]


def check_boundary() -> None:
    """Пустой массив, один элемент, первый/последний/отсутствующий ключ."""
    for name, fn in ALGORITHMS:
        expect(fn([], 1) == (-1, 0), f"{name}: пустой массив")
        expect(fn([7], 7)[0] == 0, f"{name}: один элемент, ключ найден")
        expect(fn([7], 3)[0] == -1, f"{name}: один элемент, ключ отсутствует")
        a = [1, 3, 3, 5, 8, 13, 21]
        expect(fn(a, 1)[0] == 0, f"{name}: первый элемент")
        expect(fn(a, 21)[0] == len(a) - 1, f"{name}: последний элемент")
        expect(fn(a, 4)[0] == -1, f"{name}: отсутствующий ключ внутри диапазона")
        expect(fn(a, 100)[0] == -1, f"{name}: ключ выше диапазона")
        expect(fn(a, -5)[0] == -1, f"{name}: ключ ниже диапазона")
        # Все элементы равны: зонд интерполяции делить не должен.
        expect(fn([5, 5, 5, 5], 5)[0] in (0, 1, 2, 3), f"{name}: все элементы равны")


def check_reference() -> None:
    """Сверка с эталоном: bisect_left, оператор in, list.index."""
    rng = random.Random(0)
    for _ in range(300):
        a = sorted(rng.randint(0, 60) for _ in range(rng.randint(1, 40)))
        key = rng.randint(-5, 65)
        j = bisect.bisect_left(a, key)
        present = j < len(a) and a[j] == key
        expect(present == (key in a), "эталон bisect_left расходится с оператором in")

        for name, fn in ALGORITHMS:
            idx, comparisons = fn(a, key)
            expect(comparisons >= 1, f"{name}: счётчик сравнений не ведётся")
            if present:
                expect(idx != -1, f"{name}: не нашёл присутствующий ключ {key}")
                expect(a[idx] == key, f"{name}: индекс {idx} указывает на {a[idx]}")
            else:
                expect(idx == -1, f"{name}: нашёл отсутствующий ключ {key}")

        # Линейный поиск обязан вернуть первое вхождение — эталон list.index.
        if present:
            expect(linear_search(a, key)[0] == a.index(key),
                   "linear_search вернул не первое вхождение")


def check_counters() -> None:
    """Счётчики согласуются с теорией: границы числа сравнений."""
    rng = random.Random(1)
    for n in (1, 2, 3, 10, 100, 1_000):
        a = sorted(rng.randint(0, 10_000) for _ in range(n))
        bound = 2 * math.ceil(math.log2(n + 1))
        for key in (a[0], a[-1], a[n // 2], a[0] - 1, a[-1] + 1):
            _, cmp_linear = linear_search(a, key)
            _, cmp_binary = binary_search(a, key)
            _, cmp_interp = interpolation_search(a, key)
            expect(1 <= cmp_linear <= n, f"linear: сравнений {cmp_linear} при n={n}")
            expect(1 <= cmp_binary <= bound, f"binary: сравнений {cmp_binary} > {bound} при n={n}")
            # Интерполяция: не более 5 сравнений на итерацию (2 проверки границ,
            # проверка равных краёв, сравнение с зондом, сравнение <) и не более
            # n итераций — отрезок каждый раз уменьшается хотя бы на 1.
            expect(1 <= cmp_interp <= 5 * n + 2,
                   f"interpolation: сравнений {cmp_interp} при n={n}")

    # Точное число сравнений линейного поиска: совпадение на позиции i — i+1.
    a = list(range(100))
    for i in (0, 1, 50, 99):
        expect(linear_search(a, i)[1] == i + 1, "linear: счётчик не равен i+1")
    expect(linear_search(a, 100)[1] == 100, "linear: отсутствующий ключ справа")


def check_worst_case() -> None:
    """Худший случай интерполяционного поиска: плотная часть и выброс в конце.

    Массив [0, 1, …, n−2] + [n²]: для ключей из плотной части линейная модель
    значений даёт зонд, который сдвигается всего на несколько позиций, поэтому
    поиск вырождается в почти полный просмотр — Θ(n) итераций. Тест требует,
    чтобы деградация действительно наблюдалась (иначе демонстрация в отчёте
    была бы пустой) и чтобы на таком входе интерполяция оказалась хуже даже
    линейного поиска.
    """
    n = 20_000
    a = list(range(n - 1)) + [n * n]
    keys = [n // 4, n // 2, n - 2]

    interp = statistics.mean(interpolation_search(a, k)[1] for k in keys)
    binary = statistics.mean(binary_search(a, k)[1] for k in keys)
    linear = statistics.mean(linear_search(a, k)[1] for k in keys)
    expect(interp > 10 * binary,
           f"интерполяционный поиск не деградировал: {interp:.0f} против {binary:.0f} "
           f"сравнений (ожидалось не менее чем в 10 раз больше)")
    expect(interp > 2 * linear,
           f"на худшем входе интерполяция ({interp:.0f}) должна быть хуже линейного "
           f"поиска ({linear:.0f})")
    for k in keys:
        expect(interpolation_search(a, k)[0] == k, "худший случай: неверный индекс")


def self_check() -> None:
    """Все проверки по разделам; при любой ошибке замеры не выполняются."""
    checks = [
        ("граничные случаи", check_boundary),
        ("сверка с bisect/in/list.index", check_reference),
        ("границы счётчиков сравнений", check_counters),
        ("худший случай интерполяционного поиска", check_worst_case),
    ]
    failed = 0
    print("self_check:")
    for name, check in checks:
        try:
            check()
        except SelfCheckError as err:
            print(f"  {name}: ОШИБКА — {err}")
            failed += 1
        except Exception:  # noqa: BLE001 — падение реализации тоже результат проверки
            print(f"  {name}: ИСКЛЮЧЕНИЕ")
            raise
        else:
            print(f"  {name}: OK")
    if failed:
        raise SystemExit(f"self_check: не пройдено разделов — {failed}; "
                         f"замеры выполняются только после всех проверок.")
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 4. Бенчмарк: сравнения и время от n (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------


def bench(fn, a: list[int], keys: list[int]) -> float:
    """Медиана времени одной серии поисков по REPEATS запускам, с прогревом."""
    for key in keys:                      # прогрев — не учитывается
        fn(a, key)
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        for key in keys:
            fn(a, key)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def mean_comparisons(fn, a: list[int], keys: list[int]) -> float:
    """Среднее число сравнений ключей на один поиск."""
    return statistics.mean(fn(a, key)[1] for key in keys)


def collect(seed: int) -> dict[str, dict[str, dict[str, list[dict[str, float]]]]]:
    """Все замеры: распределение -> вид ключей -> алгоритм -> строки по n."""
    rng = random.Random(seed)
    results: dict[str, dict[str, dict[str, list[dict[str, float]]]]] = {}
    for distribution in DISTRIBUTIONS:
        results[distribution] = {"present": {}, "absent": {}}
        for mode in ("present", "absent"):
            for name, _ in ALGORITHMS:
                results[distribution][mode][name] = []
        for n in SIZES:
            a = make_dataset(n, distribution, rng)
            for mode, present in (("present", True), ("absent", False)):
                keys = pick_keys(a, rng, N_KEYS, present)
                for name, fn in ALGORITHMS:
                    results[distribution][mode][name].append({
                        "n": n,
                        "cmp": mean_comparisons(fn, a, keys),
                        "t": bench(fn, a, keys),
                    })
    return results


def print_tables(results) -> None:
    """Таблицы сравнений и времени по распределениям и видам ключей."""
    for distribution in DISTRIBUTIONS:
        for mode, title in (("present", "присутствующие ключи"),
                            ("absent", "отсутствующие ключи")):
            print(f"\n### Распределение `{distribution}`, {title}\n")
            print("| n | сравнений linear | сравнений binary | сравнений interpolation "
                  "| t linear, с | t binary, с | t interpolation, с |")
            print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            data = results[distribution][mode]
            for i, row in enumerate(data["linear"]):
                n = int(row["n"])
                print(f"| {_num(n)} | {data['linear'][i]['cmp']:.1f} | "
                      f"{data['binary'][i]['cmp']:.1f} | "
                      f"{data['interpolation'][i]['cmp']:.1f} | "
                      f"{data['linear'][i]['t']:.4f} | {data['binary'][i]['t']:.6f} | "
                      f"{data['interpolation'][i]['t']:.6f} |")


def print_asymptotics(results) -> None:
    """Нормировка сравнений на n, log₂ n и log₂ log₂ n — прямая проверка оценок."""
    print("\n### Нормированные сравнения: проверка оценок O(n), O(log n), O(log log n)\n")
    for distribution in DISTRIBUTIONS:
        print(f"`{distribution}`, присутствующие ключи:\n")
        print("| n | linear / n | binary / log₂ n | interpolation / log₂ log₂ n |")
        print("| ---: | ---: | ---: | ---: |")
        data = results[distribution]["present"]
        for i, row in enumerate(data["linear"]):
            n = int(row["n"])
            cmp_binary = data["binary"][i]["cmp"]
            cmp_interp = data["interpolation"][i]["cmp"]
            print(f"| {_num(n)} | {row['cmp'] / n:.3f} | "
                  f"{cmp_binary / math.log2(n):.2f} | "
                  f"{cmp_interp / math.log2(math.log2(n)):.2f} |")
        print()


def run_worst_case(seed: int) -> None:
    """Худший случай интерполяционного поиска: плотная часть плюс выброс."""
    n = WORST_CASE_N
    a = list(range(n - 1)) + [n * n]
    rng = random.Random(seed)
    keys = [rng.randrange(n - 1) for _ in range(WORST_CASE_KEYS)]   # ключи плотной части

    print("\n## Худший случай интерполяционного поиска\n")
    print(f"Массив n = {_num(n)}: 0…{_num(n - 2)} и один выброс {_num(n * n)} в конце; "
          f"ищутся {WORST_CASE_KEYS} случайных ключей плотной части. "
          f"Линейная модель значений ошибается, зонд сдвигается на единицы — "
          f"поиск вырождается в почти полный просмотр.\n")
    print("| Алгоритм | сравнений на поиск | время серии, с |")
    print("| --- | ---: | ---: |")
    for name, fn in ALGORITHMS:
        print(f"| `{name}` | {mean_comparisons(fn, a, keys):.1f} | "
              f"{bench(fn, a, keys):.4f} |")
    print("\nДля сравнения те же измерения на равномерном массиве того же размера:")
    uniform = make_dataset(n, "uniform", rng)
    print("| Алгоритм | сравнений на поиск | время серии, с |")
    print("| --- | ---: | ---: |")
    for name, fn in ALGORITHMS:
        print(f"| `{name}` | {mean_comparisons(fn, uniform, keys):.1f} | "
              f"{bench(fn, uniform, keys):.4f} |")


def _num(value: int) -> str:
    """Число с пробелами между разрядами для читаемости таблиц (12 345)."""
    return f"{value:,}".replace(",", " ")


def plot_results(results, out_dir: Path) -> None:
    """Графики сравнений и времени для обоих распределений."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib не установлен — графики пропущены.")
        return

    styles = {
        "linear": ("o", "#e76f51"),
        "binary": ("s", "#264653"),
        "interpolation": ("^", "#2a9d8f"),
    }
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for row_index, distribution in enumerate(DISTRIBUTIONS):
        for col_index, metric in enumerate(("cmp", "t")):
            ax = axes[row_index][col_index]
            for name, _ in ALGORITHMS:
                marker, color = styles[name]
                for mode, linestyle in (("present", "-"), ("absent", "--")):
                    rows = results[distribution][mode][name]
                    ax.plot([row["n"] for row in rows], [row[metric] for row in rows],
                            marker=marker, markersize=4, linewidth=1.1, color=color,
                            linestyle=linestyle, label=f"{name}, {mode}")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("размер массива n")
            ax.set_ylabel("сравнений на поиск" if metric == "cmp" else "время серии, с")
            ax.set_title(f"{distribution}: "
                         + ("сравнения" if metric == "cmp" else "время"))
            ax.grid(True, which="both", linewidth=0.3)
            if col_index == 0:
                ref_n = [row["n"] for row in results[distribution]["present"]["linear"]]
                if metric == "cmp":
                    ax.plot(ref_n, [math.log2(n) for n in ref_n], color="grey",
                            linewidth=0.8, linestyle=":", label="log₂ n")
                    ax.plot(ref_n, [math.log2(math.log2(n)) for n in ref_n], color="#8d0801",
                            linewidth=0.8, linestyle=":", label="log₂ log₂ n")
            ax.legend(fontsize=7, ncol=2)
    fig.suptitle("Поиск в отсортированном массиве: O(n), O(log n) и O(log log n)")
    fig.tight_layout()
    fig.savefig(out_dir / "lab06_search.png", dpi=150)
    plt.close(fig)
    print(f"\nГрафики сохранены в {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта (seed = 30 + N)")
    ap.add_argument("--out", type=Path, default=Path.cwd(), help="каталог для графиков")
    args = ap.parse_args()

    seed = 30 + args.variant
    random.seed(seed)
    args.out.mkdir(parents=True, exist_ok=True)

    self_check()
    print("\n## Параметры\n")
    print(f"- seed = 30 + вариант = {seed}")
    print(f"- размеры: {', '.join(_num(n) for n in SIZES)}")
    print(f"- ключей в серии: {N_KEYS}; повторов на точку: {REPEATS}, медиана")
    print(f"- распределения: {', '.join(DISTRIBUTIONS)}")

    results = collect(seed)
    print_tables(results)
    print_asymptotics(results)
    run_worst_case(seed)
    plot_results(results, args.out)


if __name__ == "__main__":
    main()
