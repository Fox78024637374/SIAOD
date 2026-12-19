#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 7. Сравнительный анализ КМП, Рабина–Карпа и Бойера–Мура (решение).

КИМ-07, вариант задаётся флагом ``--variant``; seed — ``30 + вариант``
(см. ``docs/reproducibility.md``).

Соглашения (как в заготовке):

* каждая функция поиска возвращает пару ``(occurrences, comparisons)`` —
  список ВСЕХ индексов вхождений шаблона (включая перекрывающиеся, по
  возрастанию) и число сравнений символов на этапе ПОИСКА (текст против
  шаблона);
* пустой шаблон не встречается: ``([], 0)``;
* препроцессинг (префикс-функция, таблицы Бойера–Мура) в счётчик не входит —
  он оценивается отдельно (O(m), см. таблицу в отчёте).

Запуск:
    python lab07_substring_search.py --variant 23
    python lab07_substring_search.py --variant 23 --out M4-search-and-hashing/attachments
"""
from __future__ import annotations

import argparse
import math
import random
import statistics
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Параметры эксперимента (docs/reproducibility.md, п. 4)
# ---------------------------------------------------------------------------

TEXT_SIZE = 100_000
PATTERN_LENGTHS = (4, 16, 64, 256)
REPEATS = 5
PLANTS = 5                      # сколько дополнительных копий шаблона вставить

# Худший случай наивного поиска: текст из 'a', шаблон 'aaaa…ab'.
ADVERSARIAL_TEXT = 20_000
ADVERSARIAL_LENGTHS = (8, 16, 32, 64)


# ---------------------------------------------------------------------------
# 1. Алгоритмы поиска подстрок
# ---------------------------------------------------------------------------


def naive_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Наивный поиск со сдвигом на одну позицию.

    Сравниваем шаблон с окном слева направо, при первом несовпадении окно
    сдвигается на 1. Худший случай Θ(n·m) (например, текст 'a'^n, шаблон
    'a…ab'); на случайном тексте с алфавитом σ в среднем ≈ n·σ/(σ−1)
    сравнений — для σ = 2 это ≈ 2n. Эталон для сверки остальных алгоритмов.
    """
    occurrences: list[int] = []
    comparisons = 0
    if not pattern:
        return occurrences, comparisons
    n, m = len(text), len(pattern)
    for start in range(n - m + 1):
        j = 0
        while j < m:
            comparisons += 1
            if text[start + j] != pattern[j]:
                break
            j += 1
        if j == m:
            occurrences.append(start)
    return occurrences, comparisons


def _prefix_function(pattern: str, counters: list[int] | None = None) -> list[int]:
    """Префикс-функция: pi[i] — длина наибольшего собственного префикса
    pattern[:i+1], совпадающего с его суффиксом.

    Алгоритм: при несовпадении pattern[i] с pattern[j] откатываемся по
    pi[j−1], пока не найдём совпадение или не дойдём до нуля. Каждый откат
    уменьшает j, а за итерацию j увеличивается не более чем на 1, поэтому
    суммарно откатов O(m): построение линейно по длине шаблона.

    counters — необязательный список [число сравнений символов] для отчёта.
    """
    m = len(pattern)
    pi = [0] * m
    j = 0
    for i in range(1, m):
        while j > 0 and pattern[i] != pattern[j]:
            if counters is not None:
                counters[0] += 1
            j = pi[j - 1]
        if counters is not None:
            counters[0] += 1
        if pattern[i] == pattern[j]:
            j += 1
        pi[i] = j
    return pi


def prefix_function(pattern: str) -> list[int]:
    """Префикс-функция шаблона (без счётчика — публичный интерфейс)."""
    return _prefix_function(pattern)


def kmp_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Поиск Кнута–Морриса–Пратта.

    Инвариант: после обработки text[i] значение j — длина наибольшего префикса
    шаблона, совпадающего с суффиксом text[:i+1]. При несовпадении откат идёт
    по префикс-функции (текст при этом назад не читается), поэтому суммарно
    O(n + m) сравнений (≈ 2n на поиск). После вхождения j = pi[j−1] —
    перекрывающиеся вхождения не теряются.
    """
    occurrences: list[int] = []
    comparisons = 0
    if not pattern:
        return occurrences, comparisons
    m = len(pattern)
    pi = prefix_function(pattern)
    j = 0
    for i in range(len(text)):
        while j > 0 and pattern[j] != text[i]:
            comparisons += 1
            j = pi[j - 1]
        if pattern[j] == text[i]:
            comparisons += 1
            j += 1
            if j == m:
                occurrences.append(i - m + 1)
                j = pi[j - 1]
        else:
            comparisons += 1
    return occurrences, comparisons


def rabin_karp_search(text: str, pattern: str, base: int = 256,
                      mod: int = 1_000_000_007,
                      stats: dict[str, int] | None = None) -> tuple[list[int], int]:
    """Поиск Рабина–Карпа с полиномиальным хешем по модулю mod.

    Хеш окна обновляется за O(1): вычитаем старший символ·base^(m−1), сдвигаем
    и прибавляем новый символ. При совпадении хешей ОБЯЗАТЕЛЬНА посимвольная
    проверка окна: равенство хешей не гарантирует равенства строк (коллизии).
    Счётчик считает только посимвольные проверки (сравнения хешей — это
    арифметика, не сравнения символов). ``stats`` (необязательно) получает
    число совпадений хешей и число коллизий (совпал хеш, не совпала строка).

    Среднее время O(n + m); худшее O(n·m) — если все окна дают коллизию.
    """
    occurrences: list[int] = []
    comparisons = 0
    hash_matches = 0
    collisions = 0
    if stats is not None:
        stats["hash_matches"] = 0
        stats["collisions"] = 0
    if not pattern:
        return occurrences, comparisons
    n, m = len(text), len(pattern)
    if m > n:
        return occurrences, comparisons

    high = pow(base, m - 1, mod)            # base^(m−1) mod mod
    pattern_hash = 0
    window_hash = 0
    for i in range(m):
        pattern_hash = (pattern_hash * base + ord(pattern[i])) % mod
        window_hash = (window_hash * base + ord(text[i])) % mod

    for start in range(n - m + 1):
        if window_hash == pattern_hash:
            hash_matches += 1
            j = 0
            while j < m:
                comparisons += 1
                if text[start + j] != pattern[j]:
                    break
                j += 1
            if j == m:
                occurrences.append(start)
            else:
                collisions += 1
        if start < n - m:
            window_hash = (window_hash - ord(text[start]) * high) % mod
            window_hash = (window_hash * base + ord(text[start + m])) % mod

    if stats is not None:
        stats["hash_matches"] = hash_matches
        stats["collisions"] = collisions
    return occurrences, comparisons


def bad_char_table(pattern: str) -> dict[str, int]:
    """Таблица плохого символа: {символ: индекс его последнего вхождения}.

    Словарь, а не список на 256 позиций: строки — произвольный Юникод.
    """
    table: dict[str, int] = {}
    for index, char in enumerate(pattern):
        table[char] = index
    return table


def good_suffix_table(pattern: str) -> list[int]:
    """Сильная эвристика хорошего суффикса: gs[k] — сдвиг, если совпали k
    последних символов шаблона (k = 0..m; gs[m] — после полного совпадения).

    Идея: если суффикс длины k уже совпал с текстом, при сдвиге этот суффикс
    должен совпасть с какой-то другой частью шаблона (или с его префиксом);
    сильная версия дополнительно требует, чтобы символ перед сдвинутым
    вхождением отличался от pattern[m−1−k] — иначе на том же месте снова
    будет несовпадение. Если такого выравнивания нет — сдвиг на m − k
    (выравниваем границы).

    Реализация — известный линейный алгоритм (bpos/shift, «preprocess strong
    suffix»): O(m) времени; корректность таблицы проверяется в self_check
    сверкой с прямым определением (перебор сдвигов) на случайных шаблонах.
    """
    m = len(pattern)
    shift = [0] * (m + 1)
    border_pos = [0] * (m + 1)
    i = m
    j = m + 1
    border_pos[i] = j
    while i > 0:
        while j <= m and pattern[i - 1] != pattern[j - 1]:
            if shift[j] == 0:
                shift[j] = j - i
            j = border_pos[j]
        i -= 1
        j -= 1
        border_pos[i] = j
    j = border_pos[0]
    for i in range(m + 1):
        if shift[i] == 0:
            shift[i] = j
        if i == j:
            j = border_pos[j]
    # shift[j+1] — сдвиг при несовпадении в позиции j; k совпавших символов
    # означает j = m−1−k, то есть shift[m−k]. Полное совпадение — shift[0].
    return [shift[m - k] for k in range(m + 1)]


def _verify_good_suffix_definition(pattern: str) -> list[int]:
    """Прямое (медленное) определение gs[k] — эталон для проверки таблицы."""
    m = len(pattern)
    result = []
    for k in range(m + 1):
        j = m - 1 - k                 # позиция несовпадения; −1 при полном совпадении
        for shift in range(1, m + 1):
            ok = True
            for t in range(m - k, m):     # совпавший суффикс должен остаться согласованным
                if t - shift >= 0 and pattern[t - shift] != pattern[t]:
                    ok = False
                    break
            if ok and j - shift >= 0 and pattern[j - shift] == pattern[j]:
                ok = False                # сильная версия: символ перед совпадением другой
            if ok:
                result.append(shift)
                break
    return result


def boyer_moore_bad_char_only(text: str, pattern: str) -> tuple[list[int], int]:
    """Бойер–Мур только с эвристикой плохого символа (для сравнения)."""
    occurrences: list[int] = []
    comparisons = 0
    if not pattern:
        return occurrences, comparisons
    n, m = len(text), len(pattern)
    if m > n:
        return occurrences, comparisons
    last = bad_char_table(pattern)
    start = 0
    while start <= n - m:
        j = m - 1
        while j >= 0:
            comparisons += 1
            if pattern[j] != text[start + j]:
                break
            j -= 1
        if j < 0:
            occurrences.append(start)
            start += 1
        else:
            shift = j - last.get(text[start + j], -1)
            start += max(1, shift)
    return occurrences, comparisons


def boyer_moore_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Поиск Бойера–Мура с двумя эвристиками: плохого символа и хорошего суффикса.

    Сравнение идёт с конца шаблона. При несовпадении в позиции j:
    * плохой символ c = text[start+j]: сдвиг на j − last[c], чтобы последнее
      вхождение c в шаблоне встало под c (не меньше 1);
    * хороший суффикс: если совпали k = m−1−j последних символов — сдвиг
      gs[k] (gs[m] после полного совпадения шаблона);
    * берётся максимум из трёх величин (оба сдвига безопасны, больший из них
      не пропускает вхождений).

    Среднее время O(n + m) (при хорошем алфавите ≈ n/m сравнений на поиск,
    на каждое сравнение приходится сдвиг до m); с сильной эвристикой
    хорошего суффикса худший случай линеен (классическая оценка — не более
    3n сравнений), без неё — Θ(n·m). Препроцессинг O(m).
    """
    occurrences: list[int] = []
    comparisons = 0
    if not pattern:
        return occurrences, comparisons
    n, m = len(text), len(pattern)
    if m > n:
        return occurrences, comparisons
    last = bad_char_table(pattern)
    good = good_suffix_table(pattern)

    start = 0
    while start <= n - m:
        j = m - 1
        while j >= 0:
            comparisons += 1
            if pattern[j] != text[start + j]:
                break
            j -= 1
        if j < 0:
            occurrences.append(start)
            start += good[m]              # сдвиг после полного совпадения
        else:
            shift_bad = j - last.get(text[start + j], -1)
            matched = m - 1 - j
            start += max(1, shift_bad, good[matched])
    return occurrences, comparisons


# ---------------------------------------------------------------------------
# 2. Эталон и верификация (docs/ai-verification.md)
# ---------------------------------------------------------------------------


def reference_occurrences(text: str, pattern: str) -> list[int]:
    """Эталон из стандартной библиотеки: все вхождения через str.find
    с шагом 1 (перекрывающиеся вхождения учитываются)."""
    if not pattern:
        return []
    result = []
    pos = text.find(pattern)
    while pos != -1:
        result.append(pos)
        pos = text.find(pattern, pos + 1)
    return result


class SelfCheckError(Exception):
    """Нарушен контракт или инвариант реализации."""


def expect(condition: bool, message: str) -> None:
    """Явная проверка вместо assert: assert-ы исчезают при запуске python -O."""
    if not condition:
        raise SelfCheckError(message)


SEARCHES = (
    ("naive", naive_search),
    ("kmp", kmp_search),
    ("rabin_karp", rabin_karp_search),
    ("boyer_moore_bad_char_only", boyer_moore_bad_char_only),
    ("boyer_moore", boyer_moore_search),
)


def check_boundary() -> None:
    """Граничные случаи: пустые строки, перекрытия, равные строки, Юникод."""
    expect(reference_occurrences("aaaa", "aa") == [0, 1, 2], "эталон find: перекрытия")
    expect(reference_occurrences("abc", "abcd") == [], "эталон find: шаблон длиннее")

    for name, search in SEARCHES:
        expect(search("aaaa", "aa")[0] == [0, 1, 2], f"{name}: перекрытия")
        expect(search("abc", "abc")[0] == [0], f"{name}: шаблон равен тексту")
        expect(search("abc", "abcd")[0] == [], f"{name}: шаблон длиннее текста")
        expect(search("", "a")[0] == [], f"{name}: пустой текст")
        expect(search("abc", "")[0] == [], f"{name}: пустой шаблон")
        expect(search("abc", "")[1] == 0, f"{name}: пустой шаблон — 0 сравнений")
        expect(search("abcabcabc", "abc")[0] == [0, 3, 6], f"{name}: несколько вхождений")
        expect(search("mississippi", "issi")[0] == [1, 4], f"{name}: mississippi")
        expect(search("абвгабв", "абв")[0] == [0, 4], f"{name}: Юникод")
        expect(search("aaa", "a")[0] == [0, 1, 2], f"{name}: односимвольный шаблон")


def check_prefix_function() -> None:
    """Классические значения префикс-функции и инвариант по определению."""
    expect(prefix_function("abcabcd") == [0, 0, 0, 1, 2, 3, 0], "prefix_function: abcabcd")
    expect(prefix_function("aabaaab") == [0, 1, 0, 1, 2, 2, 3], "prefix_function: aabaaab")
    expect(prefix_function("aaaa") == [0, 1, 2, 3], "prefix_function: aaaa")
    expect(prefix_function("abacaba") == [0, 0, 1, 0, 1, 2, 3], "prefix_function: abacaba")
    expect(prefix_function("") == [], "prefix_function: пустая строка")

    rng = random.Random(0)
    for _ in range(200):
        s = "".join(rng.choice("abc") for _ in range(rng.randint(1, 30)))
        pi = prefix_function(s)
        for i in range(len(s)):
            prefix = s[:i + 1]
            longest = 0
            for k in range(1, i + 1):        # собственный префикс: длина < i+1
                if prefix[:k] == prefix[-k:]:
                    longest = k
            expect(pi[i] == longest, f"prefix_function({s!r})[{i}] = {pi[i]}, ожидалось {longest}")


def check_good_suffix() -> None:
    """Таблица хорошего суффикса совпадает с прямым определением."""
    rng = random.Random(1)
    for _ in range(300):
        pattern = "".join(rng.choice("abc") for _ in range(rng.randint(1, 14)))
        expect(good_suffix_table(pattern) == _verify_good_suffix_definition(pattern),
               f"good_suffix_table расходится с определением на {pattern!r}")


def check_hash_collisions() -> None:
    """Коллизии хеша не дают ложных вхождений: посимвольная проверка обязательна."""
    rng = random.Random(2)
    collisions_seen = 0
    for _ in range(50):
        text = "".join(rng.choice("ab") for _ in range(rng.randint(10, 200)))
        start = rng.randrange(len(text))
        pattern = text[start:start + rng.randint(1, 5)] or text[0]
        stats: dict[str, int] = {}
        occ, _ = rabin_karp_search(text, pattern, mod=7, stats=stats)
        collisions_seen += stats["collisions"]
        expect(occ == reference_occurrences(text, pattern),
               f"rabin_karp: неверные вхождения при mod=7 на {text!r}, {pattern!r}")
    expect(collisions_seen > 0,
           "rabin_karp: при mod=7 коллизий не было — демонстрация коллизий не состоялась")

    # Явный пример коллизии: две разные строки длины 2 с одинаковым хешем
    # по mod=7 (подбираем перебором). Текст = первая строка, шаблон = вторая:
    # хеш окна совпадает, посимвольная проверка обязана отвергнуть вхождение.
    pair = None
    for first in "abc":
        for second in "abc":
            for third in "abc":
                for fourth in "abc":
                    p1, p2 = first + second, third + fourth
                    if p1 != p2 and _poly_hash(p1, 256, 7) == _poly_hash(p2, 256, 7):
                        pair = (p1, p2)
                        break
                if pair:
                    break
            if pair:
                break
        if pair:
            break
    p1, p2 = pair
    stats = {}
    occ, _ = rabin_karp_search(p1, p2, mod=7, stats=stats)
    expect(occ == [], f"rabin_karp: коллизия дала ложное вхождение ({p1!r}, {p2!r})")
    expect(stats["collisions"] == 1,
           f"rabin_karp: коллизия не зафиксирована ({p1!r}, {p2!r}): {stats}")


def _poly_hash(s: str, base: int, mod: int) -> int:
    """Полиномиальный хеш строки (для теста коллизий)."""
    value = 0
    for char in s:
        value = (value * base + ord(char)) % mod
    return value


def check_random_against_reference() -> None:
    """Сверка всех алгоритмов с эталоном на случайных строках разных алфавитов."""
    rng = random.Random(3)
    for alphabet in ("ab", "abc", "abcdefgh"):
        for _ in range(120):
            text = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 80)))
            pattern = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 8)))
            expected = reference_occurrences(text, pattern)
            for name, search in SEARCHES:
                occ, comparisons = search(text, pattern)
                expect(occ == expected,
                       f"{name}: {text!r}, {pattern!r} -> {occ}, ожидалось {expected}")
                expect(occurrences_sorted(occ), f"{name}: вхождения не по возрастанию")
                expect(comparisons >= 0, f"{name}: отрицательный счётчик")


def occurrences_sorted(occ: list[int]) -> bool:
    """Вхождения идут строго по возрастанию."""
    return all(occ[i] < occ[i + 1] for i in range(len(occ) - 1))


def self_check() -> None:
    """Все проверки по разделам; при любой ошибке замеры не выполняются."""
    checks = [
        ("граничные случаи", check_boundary),
        ("префикс-функция", check_prefix_function),
        ("таблица хорошего суффикса", check_good_suffix),
        ("коллизии Рабина–Карпа", check_hash_collisions),
        ("сверка с эталоном на случайных строках", check_random_against_reference),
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
# 3. Данные по варианту и бенчмарк (docs/reproducibility.md)
# ---------------------------------------------------------------------------

LEXICON = [
    "data", "search", "pattern", "index", "hash", "log", "event", "system",
    "error", "server", "signal", "buffer", "stream", "packet", "record",
]


def make_small_alphabet_text(rng: random.Random, length: int) -> str:
    """Текст над малым алфавитом {a, b} — худший режим для наивного поиска."""
    return "".join(rng.choice("ab") for _ in range(length))


def make_natural_text(rng: random.Random, length: int) -> str:
    """Естественно-подобный текст: случайные слова лексикона через пробел."""
    words = []
    total = 0
    while total < length:
        word = rng.choice(LEXICON)
        words.append(word)
        total += len(word) + 1
    return " ".join(words)[:length]


def plant_pattern(rng: random.Random, text: str, pattern: str, count: int) -> str:
    """Вставить count гарантированных вхождений шаблона в копию текста."""
    chars = list(text)
    for _ in range(count):
        pos = rng.randrange(0, len(chars) - len(pattern) + 1)
        chars[pos:pos + len(pattern)] = pattern
    return "".join(chars)


def bench(search, text: str, pattern: str) -> float:
    """Медиана времени выполнения search(text, pattern) по REPEATS запускам."""
    search(text, pattern)  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        search(text, pattern)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


ALGO_NAMES = ("наивный", "КМП", "Рабин–Карп", "БМ (плохой символ)", "БМ (оба эвристики)")
ALGO_FUNCS = (naive_search, kmp_search, rabin_karp_search,
              boyer_moore_bad_char_only, boyer_moore_search)


def collect_benchmarks(seed: int):
    """Замеры на двух типах текстов × PATTERN_LENGTHS."""
    rng = random.Random(seed)
    texts = {
        "малый алфавит (ab)": make_small_alphabet_text(rng, TEXT_SIZE),
        "естественно-подобный": make_natural_text(rng, TEXT_SIZE),
    }
    rows = []
    for text_name, text in texts.items():
        for m in PATTERN_LENGTHS:
            start = rng.randrange(0, len(text) - m + 1)
            pattern = text[start:start + m]
            sample = plant_pattern(rng, text, pattern, PLANTS)
            found = reference_occurrences(sample, pattern)
            row = {"text": text_name, "m": m, "pattern": pattern,
                   "occurrences": len(found), "comparisons": {}, "times": {}}
            for name, fn in zip(ALGO_NAMES, ALGO_FUNCS):
                occ, comparisons = fn(sample, pattern)
                assert occ == found, f"{name}: расхождение с эталоном в бенчмарке"
                row["comparisons"][name] = comparisons
                row["times"][name] = bench(fn, sample, pattern)
            rows.append(row)
    return rows


def print_tables(rows) -> None:
    """Таблицы сравнений и времени по типам текста и длине шаблона."""
    for text_name in dict.fromkeys(row["text"] for row in rows):
        print(f"\n### Текст: {text_name}, |T| = {TEXT_SIZE:_}\n".replace("_", " "))
        part = [row for row in rows if row["text"] == text_name]
        print("| |P| | вхождений | " + " | ".join(ALGO_NAMES) + " |")
        print("| ---: | ---: | " + " | ".join(["---:"] * len(ALGO_NAMES)) + " |")
        for row in part:
            print(f"| {row['m']} | {row['occurrences']} | "
                  + " | ".join(_num(row["comparisons"][name]) for name in ALGO_NAMES) + " |")
        print("\nВремя, с:\n")
        print("| |P| | " + " | ".join(ALGO_NAMES) + " |")
        print("| ---: | " + " | ".join(["---:"] * len(ALGO_NAMES)) + " |")
        for row in part:
            print(f"| {row['m']} | "
                  + " | ".join(f"{row['times'][name]:.5f}" for name in ALGO_NAMES) + " |")


def run_adversarial() -> None:
    """Худший случай наивного поиска: текст 'a'…'a', шаблон 'a'…'ab'."""
    text = "a" * ADVERSARIAL_TEXT
    print(f"\n## Худший случай: текст 'a'×{ADVERSARIAL_TEXT}, шаблон 'a'×(m−1)+'b'\n")
    print("| |P| | " + " | ".join(ALGO_NAMES) + " |")
    print("| ---: | " + " | ".join(["---:"] * len(ALGO_NAMES)) + " |")
    for m in ADVERSARIAL_LENGTHS:
        pattern = "a" * (m - 1) + "b"
        cells = [str(fn(text, pattern)[1]) for fn in ALGO_FUNCS]
        print(f"| {m} | " + " | ".join(cells) + " |")


def run_preprocess_costs(rows) -> None:
    """Стоимость препроцессинга: префикс-функция и таблицы Бойера–Мура."""
    print("\n## Стоимость препроцессинга\n")
    print("| |P| | сравнений в prefix_function | время prefix_function, с "
          "| время bad_char_table, с | время good_suffix_table, с |")
    print("| ---: | ---: | ---: | ---: | ---: |")
    seen = set()
    for row in rows:
        m = row["m"]
        if m in seen:
            continue
        seen.add(m)
        pattern = row["pattern"]
        counters = [0]
        _prefix_function(pattern, counters)
        times_pi = []
        times_bc = []
        times_gs = []
        for _ in range(REPEATS):
            times_pi.append(_time(lambda: prefix_function(pattern)))
            times_bc.append(_time(lambda: bad_char_table(pattern)))
            times_gs.append(_time(lambda: good_suffix_table(pattern)))
        print(f"| {m} | {counters[0]} | {statistics.median(times_pi):.6f} | "
              f"{statistics.median(times_bc):.6f} | {statistics.median(times_gs):.6f} |")


def _time(call) -> float:
    """Время одного вызова call() в секундах."""
    t0 = time.perf_counter()
    call()
    return time.perf_counter() - t0


def _num(value: int) -> str:
    """Число с пробелами между разрядами для читаемости таблиц (12 345)."""
    return f"{value:,}".replace(",", " ")


def plot_results(rows, out_dir: Path) -> None:
    """Графики сравнений и времени от длины шаблона по типам текста (log-log)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib не установлен — графики пропущены.")
        return

    colors = ("#e76f51", "#264653", "#2a9d8f", "#8d0801", "#e9c46a")
    markers = ("o", "s", "^", "v", "D")
    text_names = list(dict.fromkeys(row["text"] for row in rows))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for row_index, text_name in enumerate(text_names):
        part = [row for row in rows if row["text"] == text_name]
        lengths = [row["m"] for row in part]
        for col_index, (metric, ylabel) in enumerate(
                (("comparisons", "сравнений символов"), ("times", "время, с"))):
            ax = axes[row_index][col_index]
            for index, name in enumerate(ALGO_NAMES):
                ax.plot(lengths, [row[metric][name] for row in part],
                        marker=markers[index], markersize=4, color=colors[index],
                        label=name)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("длина шаблона |P|")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{text_name}: " + ("сравнения" if metric == "comparisons" else "время"))
            ax.grid(True, which="both", linewidth=0.3)
            ax.legend(fontsize=7)
    fig.suptitle("Поиск подстроки: КМП, Рабин–Карп и Бойер–Мур на двух типах текста")
    fig.tight_layout()
    fig.savefig(out_dir / "lab07_search.png", dpi=150)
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
    lengths = ", ".join(str(m) for m in PATTERN_LENGTHS)
    print(f"- |T| = {_num(TEXT_SIZE)}; длины шаблонов: {lengths}")
    print(f"- повторов на точку: {REPEATS}, медиана, прогрев; вставлено копий: {PLANTS}")

    rows = collect_benchmarks(seed)
    print_tables(rows)
    run_preprocess_costs(rows)
    run_adversarial()
    plot_results(rows, args.out)


if __name__ == "__main__":
    main()
