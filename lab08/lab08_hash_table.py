#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 8. Хеш-таблица с отдельным цепочечным хешированием (решение).

КИМ-08, вариант задаётся флагом ``--variant``; seed — ``30 + вариант``
(см. ``docs/reproducibility.md``).

Запуск:
    python lab08_hash_table.py --variant 23
    python lab08_hash_table.py --variant 23 --out M4-search-and-hashing/attachments

Состав:
  1) полиномиальная и заведомо плохая хеш-функции;
  2) класс HashTable: отдельные цепочки, put/get/delete/__len__, rehash при
     α > 0.75;
  3) верификация инвариантов и сверка с dict на случайных операциях;
  4) эксперимент с длинами цепочек (2 хеш-функции, один набор ключей);
  5) замеры времени get/put от α и сравнение с dict;
  6) графики и таблицы.
"""
from __future__ import annotations

import argparse
import random
import statistics
import string
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Параметры эксперимента (docs/reproducibility.md, п. 4)
# ---------------------------------------------------------------------------

ALPHAS = (0.1, 0.25, 0.5, 0.75, 1.0, 2.0, 4.0)
CAPACITY = 4096                 # фиксированная ёмкость: α регулируется числом ключей
N_PROBES = 1000                 # операций get в одном замере
N_PUT_NEW = 200                 # новых ключей в замере put (Δα ≈ 0.05)
REPEATS = 5

CHAIN_KEYS = 2000
CHAIN_CAPACITY = 512
KEY_LENGTH = 8


# ---------------------------------------------------------------------------
# 1. Хеш-функции для строковых ключей
# ---------------------------------------------------------------------------

P = 31  # основание полинома (простое число, близкое к размеру алфавита)


def poly_hash(key: str, mod: int) -> int:
    """Полиномиальный хеш строки по модулю mod.

    h(s) = (s[0]·P^(k−1) + s[1]·P^(k−2) + … + s[k−1]) mod mod,
    где s[i] — код символа (ord); схема Горнера, остаток на каждом шаге.

    Свойства: лавинообразно зависит от всех символов и их позиций (перестановка
    символов меняет хеш), для случайных ключей распределение близко к
    равномерному; при P = 31 и mod = число бакетов даёт разные остатки для
    разных строк. Строится за O(|key|).
    """
    value = 0
    for char in key:
        value = (value * P + ord(char)) % mod
    return value


def bad_hash(key: str, mod: int) -> int:
    """Заведомо плохая хеш-функция: только первый символ ключа.

    Все ключи с общим первым символом попадают в один бакет — используется
    в эксперименте с гистограммой длин цепочек как контрпример.
    """
    return (ord(key[0]) if key else 0) % mod


# ---------------------------------------------------------------------------
# 2. Хеш-таблица с отдельными цепочками
# ---------------------------------------------------------------------------


class HashTable:
    """Хеш-таблица: бакеты — списки пар (ключ, значение) (отдельные цепочки).

    Инварианты (проверяются в check_invariants):
      1) каждая пара лежит в бакете с индексом hash_fn(ключ, число бакетов);
      2) сумма длин всех цепочек равна len(таблицы);
      3) ключи внутри таблицы не повторяются.
    """

    INITIAL_CAPACITY = 8

    def __init__(self, capacity: int = INITIAL_CAPACITY, hash_fn=poly_hash,
                 max_load_factor: float = 0.75) -> None:
        self._buckets: list[list[tuple[str, object]]] = [[] for _ in range(capacity)]
        self._size = 0
        self._hash_fn = hash_fn
        # счётчик просмотренных элементов цепочек — для эксперимента с пробaми
        self.comparisons = 0
        # max_load_factor=float("inf") отключает rehash — нужно в эксперименте,
        # где коэффициент загрузки задаётся вручную
        self._max_load_factor = max_load_factor

    def _bucket_index(self, key: str) -> int:
        """Индекс бакета для ключа при текущем числе бакетов."""
        return self._hash_fn(key, len(self._buckets))

    @property
    def load_factor(self) -> float:
        """Коэффициент загрузки α = размер / число бакетов."""
        return self._size / len(self._buckets)

    def put(self, key: str, value: object) -> None:
        """Вставить пару или обновить значение существующего ключа.

        Средняя сложность O(1 + α): поиск в своей цепочке; при вставке нового
        ключа размер растёт, и если α > max_load_factor, таблица удваивается
        (rehash). Амортизированная стоимость вставки O(1) — редкое удвоение
        оплачивается за счёт предыдущих вставок.
        """
        bucket = self._buckets[self._bucket_index(key)]
        for index, (existing_key, _value) in enumerate(bucket):
            self.comparisons += 1
            if existing_key == key:
                bucket[index] = (key, value)       # обновление значения
                return
        bucket.append((key, value))
        self._size += 1
        if self.load_factor > self._max_load_factor:
            self._rehash()

    def get(self, key: str, default: object = None) -> object:
        """Вернуть значение по ключу или default, если ключа нет.

        Средняя сложность O(1 + α): вычисление хеша O(|key|) плюс просмотр
        цепочки бакета.
        """
        bucket = self._buckets[self._bucket_index(key)]
        for existing_key, value in bucket:
            self.comparisons += 1
            if existing_key == key:
                return value
        return default

    def delete(self, key: str) -> None:
        """Удалить ключ; если ключа нет — возбудить KeyError.

        Средняя сложность O(1 + α). Размер уменьшается, но число бакетов не
        меняется (обратное rehash при уменьшении не делаем — это допустимо).
        """
        bucket = self._buckets[self._bucket_index(key)]
        for index, (existing_key, _value) in enumerate(bucket):
            self.comparisons += 1
            if existing_key == key:
                del bucket[index]
                self._size -= 1
                return
        raise KeyError(key)

    def __len__(self) -> int:
        return self._size

    def __contains__(self, key: str) -> bool:
        return self.get(key, _MISSING) is not _MISSING

    def _rehash(self) -> None:
        """Удвоить число бакетов и заново распределить все пары.

        Старые цепочки перебираются, каждая пара кладётся в новый бакет по
        новому остатку hash_fn(key, 2·capacity). Стоимость O(n): амортизируется
        по вставкам. Размер таблицы не меняется.
        """
        new_capacity = len(self._buckets) * 2
        new_buckets: list[list[tuple[str, object]]] = [[] for _ in range(new_capacity)]
        for bucket in self._buckets:
            for key, value in bucket:
                new_buckets[self._hash_fn(key, new_capacity)].append((key, value))
        self._buckets = new_buckets

    def chain_lengths(self) -> list[int]:
        """Длины всех цепочек — сырьё для гистограммы."""
        return [len(bucket) for bucket in self._buckets]

    def keys(self) -> list[str]:
        """Все ключи таблицы (в порядке бакетов) — для верификации."""
        return [key for bucket in self._buckets for key, _value in bucket]


_MISSING = object()


# ---------------------------------------------------------------------------
# 3. Верификация: инварианты, граничные случаи, сверка с dict
# ---------------------------------------------------------------------------


class SelfCheckError(Exception):
    """Нарушен контракт или инвариант реализации."""


def expect(condition: bool, message: str) -> None:
    """Явная проверка вместо assert: assert-ы исчезают при запуске python -O."""
    if not condition:
        raise SelfCheckError(message)


def check_invariants(table: HashTable) -> None:
    """Программная проверка инвариантов таблицы (см. docstring HashTable)."""
    n_buckets = len(table._buckets)
    seen: set[str] = set()
    for i, bucket in enumerate(table._buckets):
        for key, _value in bucket:
            expect(table._hash_fn(key, n_buckets) == i,
                   f"ключ {key!r} лежит не в своём бакете")
            expect(key not in seen, f"ключ {key!r} встречается дважды")
            seen.add(key)
    expect(sum(table.chain_lengths()) == len(table),
           "сумма длин цепочек не равна размеру таблицы")
    expect(len(seen) == len(table), "число ключей не равно размеру таблицы")


def random_keys(rng: random.Random, n: int, length: int = KEY_LENGTH) -> list[str]:
    """n различных случайных строковых ключей фиксированной длины."""
    keys: set[str] = set()
    while len(keys) < n:
        keys.add("".join(rng.choice(string.ascii_lowercase) for _ in range(length)))
    return list(keys)


def check_boundaries() -> None:
    """Пустая таблица, один ключ, обновление, удаление, KeyError, Юникод."""
    t = HashTable()
    expect(len(t) == 0, "пустая таблица: len != 0")
    expect(t.get("нет") is None, "отсутствующий ключ -> default None")
    expect(t.get("нет", -1) == -1, "отсутствующий ключ -> default")
    expect(t.load_factor == 0.0, "пустая таблица: α != 0")
    expect(t.chain_lengths() == [0] * 8, "пустая таблица: цепочки не пусты")
    try:
        t.delete("нет")
    except KeyError:
        pass
    else:
        raise SelfCheckError("delete отсутствующего ключа обязан дать KeyError")

    t.put("a", 1)
    t.put("a", 2)                       # обновление, а не дубликат
    expect(len(t) == 1 and t.get("a") == 2, "обновление существующего ключа")
    expect("a" in t and "b" not in t, "__contains__")
    t.delete("a")
    expect(len(t) == 0 and t.get("a") is None, "удаление единственного ключа")
    t.put("", 5)                        # пустая строка как ключ
    expect(t.get("") == 5 and len(t) == 1, "пустой строковый ключ")
    t.put("ключ", "значение")           # Юникод
    expect(t.get("ключ") == "значение", "Юникод-ключ")
    check_invariants(t)


def check_rehash() -> None:
    """Rehash срабатывает при α > 0.75 и не теряет ключи и значения."""
    rng = random.Random(0)
    t = HashTable()
    keys = random_keys(rng, 100)
    capacity_before = len(t._buckets)
    rehashed = False
    for index, key in enumerate(keys):
        t.put(key, index)
        if len(t._buckets) > capacity_before:
            rehashed = True
        expect(t.load_factor <= t._max_load_factor + 1e-12,
               f"α = {t.load_factor} превысил порог после вставки {index}-го ключа")
    expect(rehashed, "rehash не сработал при 100 вставках")
    expect(len(t) == 100, "после rehash потеряны ключи")
    expect(all(t.get(key) == index for index, key in enumerate(keys)),
           "после rehash потеряны значения")
    check_invariants(t)

    # Rehash на пустой таблице и таблица с max_load_factor=inf не растёт
    e = HashTable()
    e._rehash()
    expect(len(e._buckets) == 16 and len(e) == 0, "rehash пустой таблицы")
    fixed = HashTable(max_load_factor=float("inf"))
    for key in keys[:50]:
        fixed.put(key, 0)
    expect(len(fixed._buckets) == 8, "при max_load_factor=inf таблица выросла")


def check_against_dict() -> None:
    """Сверка с dict на случайной последовательности операций."""
    rng = random.Random(4)
    table, etalon = HashTable(), {}
    keys = random_keys(rng, 60)
    for step in range(5000):
        key = rng.choice(keys)
        roll = rng.random()
        if roll < 0.45:
            value = rng.randint(0, 999)
            table.put(key, value)
            etalon[key] = value
        elif roll < 0.75:
            expect(table.get(key, -1) == etalon.get(key, -1),
                   f"шаг {step}: get({key!r}) расходится с dict")
        else:
            if key in etalon:
                table.delete(key)
                del etalon[key]
            elif rng.random() < 0.2:
                try:
                    table.delete(key)
                except KeyError:
                    pass
                else:
                    raise SelfCheckError(f"шаг {step}: delete отсутствующего ключа")
        expect(len(table) == len(etalon), f"шаг {step}: len расходится с dict")
        if step % 100 == 0:
            check_invariants(table)
    check_invariants(table)
    expect(sorted(table.keys()) == sorted(etalon), "итоговые ключи расходятся с dict")
    expect(all(table.get(key, -1) == etalon.get(key, -1) for key in keys),
           "итоговые значения расходятся с dict")


def check_hash_properties() -> None:
    """Свойства полиномиального хеша: детерминизм, диапазон, зависимость от позиций."""
    expect(poly_hash("abc", 1000) == ((ord("a") * P + ord("b")) * P + ord("c")) % 1000,
           "poly_hash: не совпал с формулой")
    expect(poly_hash("abc", 97) == poly_hash("abc", 97), "poly_hash не детерминирован")
    expect(poly_hash("ab", 97) != poly_hash("ba", 97), "poly_hash не различает перестановку")
    rng = random.Random(1)
    for _ in range(200):
        s = "".join(rng.choice(string.ascii_lowercase) for _ in range(8))
        h = poly_hash(s, 512)
        expect(0 <= h < 512, "poly_hash вне диапазона [0, mod)")
    # Плохая функция действительно склеивает ключи с общим первым символом.
    expect(bad_hash("abc", 512) == bad_hash("axz", 512), "bad_hash: ожидалась одна группа")


def self_check() -> None:
    """Все проверки по разделам; при любой ошибке замеры не выполняются."""
    checks = [
        ("граничные случаи", check_boundaries),
        ("rehash при α > 0.75", check_rehash),
        ("сверка с dict на 5000 операциях", check_against_dict),
        ("свойства хеш-функций", check_hash_properties),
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
# 4. Эксперимент: гистограммы длин цепочек для двух хеш-функций
# ---------------------------------------------------------------------------


def chain_length_experiment(seed: int, n_keys: int = CHAIN_KEYS,
                            capacity: int = CHAIN_CAPACITY):
    """Распределение длин цепочек: poly_hash против bad_hash на одном наборе ключей."""
    rng = random.Random(seed)
    keys = random_keys(rng, n_keys)
    results = {}
    print("\n## Длины цепочек: poly_hash против bad_hash\n")
    print(f"n = {n_keys}, число бакетов = {capacity}, α = {n_keys / capacity:.3f}; "
          f"rehash отключён\n")
    print("| хеш-функция | max длина | пустых бакетов | средняя длина | ст. отклонение |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for name, fn in (("poly_hash", poly_hash), ("bad_hash", bad_hash)):
        table = HashTable(capacity=capacity, hash_fn=fn, max_load_factor=float("inf"))
        for key in keys:
            table.put(key, 0)
        check_invariants(table)
        lengths = table.chain_lengths()
        stats = (max(lengths), lengths.count(0), statistics.mean(lengths),
                 statistics.pstdev(lengths))
        results[name] = lengths
        print(f"| `{name}` | {stats[0]} | {stats[1]} из {capacity} | {stats[2]:.2f} | "
              f"{stats[3]:.2f} |")
    print()
    return results


# ---------------------------------------------------------------------------
# 5. Бенчмарк: время операций от α (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------


def bench(fn) -> float:
    """Медиана времени выполнения fn() по REPEATS запускам, с прогревом."""
    fn()  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def collect_times(seed: int):
    """Замеры get (попадание/промах) и put (обновление/новый ключ) от α."""
    rng = random.Random(seed)
    rows = []
    for alpha in ALPHAS:
        n = int(CAPACITY * alpha)
        keys = random_keys(rng, n)
        table = HashTable(capacity=CAPACITY, max_load_factor=float("inf"))
        etalon = {}
        for key in keys:
            table.put(key, 0)
            etalon[key] = 0

        probes = [rng.choice(keys) for _ in range(N_PROBES)]
        present = set(keys)
        missing = []
        while len(missing) < N_PROBES:
            candidate = "".join(rng.choice(string.ascii_lowercase) for _ in range(KEY_LENGTH))
            if candidate not in present:
                missing.append(candidate)
        new_keys = []
        taken = set(keys)
        while len(new_keys) < N_PUT_NEW:
            candidate = "".join(rng.choice(string.ascii_lowercase) for _ in range(KEY_LENGTH))
            if candidate not in taken:
                taken.add(candidate)
                new_keys.append(candidate)

        def get_table() -> None:
            for key in probes:
                table.get(key)

        def get_dict() -> None:
            for key in probes:
                etalon.get(key)

        def get_miss_table() -> None:
            for key in missing:
                table.get(key)

        def get_miss_dict() -> None:
            for key in missing:
                etalon.get(key)

        def put_update_table() -> None:
            for key in probes:
                table.put(key, 1)

        def put_update_dict() -> None:
            for key in probes:
                etalon[key] = 1

        def make_table() -> HashTable:
            t = HashTable(capacity=CAPACITY, max_load_factor=float("inf"))
            for key in keys:
                t.put(key, 0)
            return t

        def per_op(fn, count: int) -> float:
            return bench(fn) / count * 1e6

        rows.append({
            "alpha": alpha, "n": n,
            "get": per_op(get_table, N_PROBES), "get_dict": per_op(get_dict, N_PROBES),
            "get_miss": per_op(get_miss_table, N_PROBES),
            "get_miss_dict": per_op(get_miss_dict, N_PROBES),
            "put": per_op(put_update_table, N_PROBES),
            "put_dict": per_op(put_update_dict, N_PROBES),
            # одноразовый прогон без прогрева: в каждом run() время только вставки
            "put_new": statistics.median(_time_put_new(make_table, new_keys)
                                         for _ in range(REPEATS)),
            "put_new_dict": statistics.median(_time_dict_insert(etalon, new_keys)
                                              for _ in range(REPEATS)),
        })
    return rows


def _time_put_new(make_table, new_keys: list[str]) -> float:
    """мкс на одну вставку нового ключа (таблица создаётся до старта таймера)."""
    table = make_table()
    t0 = time.perf_counter()
    for key in new_keys:
        table.put(key, 0)
    return (time.perf_counter() - t0) / len(new_keys) * 1e6


def _time_dict_insert(etalon: dict, new_keys: list[str]) -> float:
    """мкс на одну вставку нового ключа в dict."""
    d = dict(etalon)
    t0 = time.perf_counter()
    for key in new_keys:
        d[key] = 0
    return (time.perf_counter() - t0) / len(new_keys) * 1e6


def print_tables(rows) -> None:
    """Таблицы времени и сводка по длинам цепочек."""
    print("\n## Время операций от α (мкс на операцию)\n")
    print("| α | n | get (hit) HashTable | get dict | get (miss) HashTable | get miss dict "
          "| put (update) HashTable | put dict |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        print(f"| {row['alpha']:g} | {row['n']} | {row['get']:.3f} | {row['get_dict']:.3f} | "
              f"{row['get_miss']:.3f} | {row['get_miss_dict']:.3f} | "
              f"{row['put']:.3f} | {row['put_dict']:.3f} |")

    print("\n### put нового ключа (α — стартовое значение; Δα ≈ +0.05)\n")
    print("| α | put (new) HashTable | put (new) dict | отношение |")
    print("| ---: | ---: | ---: | ---: |")
    for row in rows:
        print(f"| {row['alpha']:g} | {row['put_new']:.3f} | {row['put_new_dict']:.3f} | "
              f"×{row['put_new'] / row['put_new_dict']:.1f} |")

    print("\n### Во сколько раз HashTable медленнее dict\n")
    print("| α | get (hit) | get (miss) | put (update) |")
    print("| ---: | ---: | ---: | ---: |")
    for row in rows:
        print(f"| {row['alpha']:g} | ×{row['get'] / row['get_dict']:.1f} | "
              f"×{row['get_miss'] / row['get_miss_dict']:.1f} | "
              f"×{row['put'] / row['put_dict']:.1f} |")


def probe_experiment(seed: int) -> None:
    """Среднее число просмотренных элементов цепочки (проб) get от α.

    Считается атрибутом table.comparisons, который увеличивается на каждом
    элементе цепочки в get/put/delete. Теория для цепочек при равномерном
    хешировании: успешный поиск ≈ 1 + α/2, неуспешный ≈ α.
    """
    rng = random.Random(seed)
    print("\n## Пробы get от α: измерение против теории\n")
    print("| α | get (hit): проб | теория 1 + α/2 | get (miss): проб | теория α |")
    print("| ---: | ---: | ---: | ---: | ---: |")
    for alpha in ALPHAS:
        n = int(CAPACITY * alpha)
        keys = random_keys(rng, n)
        table = HashTable(capacity=CAPACITY, max_load_factor=float("inf"))
        for key in keys:
            table.put(key, 0)
        probes = [rng.choice(keys) for _ in range(N_PROBES)]
        present = set(keys)
        missing = []
        while len(missing) < N_PROBES:
            candidate = "".join(rng.choice(string.ascii_lowercase) for _ in range(KEY_LENGTH))
            if candidate not in present:
                missing.append(candidate)

        table.comparisons = 0
        for key in probes:
            table.get(key)
        hit = table.comparisons / N_PROBES
        table.comparisons = 0
        for key in missing:
            table.get(key)
        miss = table.comparisons / N_PROBES
        print(f"| {alpha:g} | {hit:.2f} | {1 + alpha / 2:.2f} | {miss:.2f} | {alpha:.2f} |")


def plot_results(rows, chains, out_dir: Path) -> None:
    """Гистограммы длин цепочек и график времени от α."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib не установлен — графики пропущены.")
        return

    # --- Гистограммы длин цепочек ------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (name, lengths) in zip(axes, chains.items()):
        upper = max(lengths) + 1
        ax.hist(lengths, bins=range(0, upper + 1), color="#2a9d8f" if name == "poly_hash"
                else "#e76f51", edgecolor="black", linewidth=0.5)
        ax.set_xlabel("длина цепочки")
        ax.set_ylabel("число бакетов")
        ax.set_title(f"{name}: max={max(lengths)}, пустых={lengths.count(0)}, "
                     f"средняя={statistics.mean(lengths):.2f}")
        ax.grid(True, axis="y", linewidth=0.3)
    fig.suptitle(f"Длины цепочек на одном наборе ключей (n={CHAIN_KEYS}, "
                 f"бакетов={CHAIN_CAPACITY})")
    fig.tight_layout()
    fig.savefig(out_dir / "lab08_chains.png", dpi=150)
    plt.close(fig)

    # --- Время от α ---------------------------------------------------------
    alphas = [row["alpha"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(alphas, [row["get"] for row in rows], marker="o", color="#264653",
                 label="HashTable get (hit)")
    axes[0].plot(alphas, [row["get_miss"] for row in rows], marker="s", color="#2a9d8f",
                 label="HashTable get (miss)")
    axes[0].plot(alphas, [row["get_dict"] for row in rows], marker="x", color="grey",
                 label="dict get")
    axes[0].set_xlabel("коэффициент загрузки α")
    axes[0].set_ylabel("мкс на операцию")
    axes[0].set_title("get: время от α (ёмкость фиксирована)")
    axes[0].grid(True, linewidth=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(alphas, [row["put"] for row in rows], marker="o", color="#264653",
                 label="HashTable put (update)")
    axes[1].plot(alphas, [row["put_new"] for row in rows], marker="^", color="#e76f51",
                 label="HashTable put (new)")
    axes[1].plot(alphas, [row["put_dict"] for row in rows], marker="x", color="grey",
                 label="dict put")
    axes[1].set_xlabel("коэффициент загрузки α")
    axes[1].set_ylabel("мкс на операцию")
    axes[1].set_title("put: время от α")
    axes[1].grid(True, linewidth=0.3)
    axes[1].legend(fontsize=8)

    fig.suptitle("Хеш-таблица с цепочками: время операций против dict")
    fig.tight_layout()
    fig.savefig(out_dir / "lab08_time_vs_alpha.png", dpi=150)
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
    print(f"- ALPHAS = {', '.join(f'{a:g}' for a in ALPHAS)}; CAPACITY = {CAPACITY}; "
          f"N_PROBES = {N_PROBES}; REPEATS = {REPEATS}")
    print(f"- длины ключей: {KEY_LENGTH} символов; rehash отключён в эксперименте с α")

    chains = chain_length_experiment(seed)
    rows = collect_times(seed)
    print_tables(rows)
    probe_experiment(seed)
    plot_results(rows, chains, args.out)


if __name__ == "__main__":
    main()
