#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 5. Бинарное дерево поиска: обходы, вставка и удаление (решение).

КИМ-05, вариант задаётся флагом ``--variant``; seed — ``30 + вариант``
(см. ``docs/reproducibility.md``). Класс ``BST`` держится переносимым:
он же нужен в ДЗ 2 (``Cases/kim-02-bst-height-experiment.md``).

Запуск:
    python lab05_bst.py --variant 23
    python lab05_bst.py --variant 23 --out M3-trees/attachments

Соглашение о счётчиках: ``comparisons`` — число сравнений искомого ключа
с ключами узлов; одна проверка ``key < node.key`` или ``key == node.key``
считается одним сравнением.
"""
from __future__ import annotations

import argparse
import math
import random
import statistics
import time
from collections import deque
from pathlib import Path

# ---------------------------------------------------------------------------
# Параметры эксперимента (docs/reproducibility.md, п. 4)
# ---------------------------------------------------------------------------

SIZES = (1_000, 3_000, 10_000, 30_000, 100_000)
QUERIES = 1_000                 # число поисков в одной серии
DEGENERATE_SIZES = (1_000, 3_000, 10_000)   # вырожденное дерево: поиск Θ(n)
DEGENERATE_QUERIES = 300        # меньше запросов: каждое сравнение — Θ(n)
REPEATS = 5


# ---------------------------------------------------------------------------
# 1. Бинарное дерево поиска
# ---------------------------------------------------------------------------


class Node:
    """Узел BST: ключ и ссылки на левое и правое поддеревья."""

    __slots__ = ("key", "left", "right")

    def __init__(self, key: int) -> None:
        self.key = key
        self.left: Node | None = None
        self.right: Node | None = None


class BST:
    """Бинарное дерево поиска без дубликатов ключей.

    Инвариант: для каждого узла все ключи левого поддерева строго меньше
    ``key``, все ключи правого — строго больше.

    Сложность операций выражается через высоту ``h``:

    * ``insert``/``search``/``delete`` — O(h) сравнений и O(1) памяти сверх дерева;
    * ``in_order``/``pre_order``/``post_order`` — Θ(n), стек рекурсии O(h);
    * ``level_order`` — Θ(n), очередь O(w), где w — максимальная ширина уровня;
    * ``height``/``size`` — Θ(n) (обход всего дерева).

    Для сбалансированного дерева h = O(log n) и операции стоят O(log n); для
    вырожденного (вставка упорядоченных ключей) h = n − 1 и они деградируют до O(n).
    """

    def __init__(self) -> None:
        self.root: Node | None = None

    # -- Основные операции ---------------------------------------------------

    def insert(self, key: int) -> None:
        """Вставка ключа; повторная вставка существующего ключа игнорируется."""
        if self.root is None:
            self.root = Node(key)
            return
        node = self.root
        while True:
            if key == node.key:
                return                     # дубликат: дерево не меняется
            if key < node.key:
                if node.left is None:
                    node.left = Node(key)
                    return
                node = node.left
            else:
                if node.right is None:
                    node.right = Node(key)
                    return
                node = node.right

    def search(self, key: int) -> bool:
        """Возвращает True, если ключ есть в дереве."""
        return self.search_with_cost(key)[0]

    def search_with_cost(self, key: int) -> tuple[bool, int]:
        """Поиск с числом сравнений ключей (нужен для таблиц отчёта)."""
        node = self.root
        comparisons = 0
        while node is not None:
            comparisons += 1
            if key == node.key:
                return True, comparisons
            node = node.left if key < node.key else node.right
        return False, comparisons

    def delete(self, key: int) -> None:
        """Удаление ключа: лист, узел с одним ребёнком, узел с двумя детьми.

        В третьем случае ключ заменяется преемником — минимумом правого
        поддерева: он больше всех в левом поддереве и меньше всех остальных в
        правом, поэтому инвариант BST сохраняется. У преемника нет левого
        ребёнка, поэтому его удаление сводится к первому или второму случаю.
        Отсутствующий ключ игнорируется. Итеративная реализация: глубина
        рекурсии не зависит от высоты дерева (важно для вырожденных деревьев).
        """
        parent = None
        node = self.root
        while node is not None and node.key != key:
            parent = node
            node = node.left if key < node.key else node.right
        if node is None:
            return                         # ключа нет

        if node.left is not None and node.right is not None:
            # Случай 3: два ребёнка — ищем преемника в правом поддереве.
            successor_parent = node
            successor = node.right
            while successor.left is not None:
                successor_parent = successor
                successor = successor.left
            node.key = successor.key       # подменяем ключ, узел остаётся на месте
            node = successor               # удаляем преемника: у него нет левого ребёнка
            parent = successor_parent

        # Случаи 1 и 2: лист или узел с одним ребёнком.
        child = node.left if node.left is not None else node.right
        if parent is None:
            self.root = child
        elif parent.left is node:
            parent.left = child
        else:
            parent.right = child

    # -- Обходы (рекурсивные, по требованию КИМ) -----------------------------

    def in_order(self) -> list[int]:
        """Симметричный обход (лево — узел — право): возрастающая последовательность."""
        result: list[int] = []

        def walk(node: Node | None) -> None:
            if node is None:
                return
            walk(node.left)
            result.append(node.key)
            walk(node.right)

        walk(self.root)
        return result

    def pre_order(self) -> list[int]:
        """Прямой обход (узел — лево — право): копия дерева, префиксные выражения."""
        result: list[int] = []

        def walk(node: Node | None) -> None:
            if node is None:
                return
            result.append(node.key)
            walk(node.left)
            walk(node.right)

        walk(self.root)
        return result

    def post_order(self) -> list[int]:
        """Обратный обход (лево — право — узел): удаление, вычисление размеров."""
        result: list[int] = []

        def walk(node: Node | None) -> None:
            if node is None:
                return
            walk(node.left)
            walk(node.right)
            result.append(node.key)

        walk(self.root)
        return result

    def level_order(self) -> list[int]:
        """Обход в ширину по уровням: итеративно через очередь (deque)."""
        if self.root is None:
            return []
        result: list[int] = []
        queue: deque[Node] = deque([self.root])
        while queue:
            node = queue.popleft()
            result.append(node.key)
            if node.left is not None:
                queue.append(node.left)
            if node.right is not None:
                queue.append(node.right)
        return result

    def iterative_in_order(self) -> list[int]:
        """Симметричный обход без рекурсии — для проверки вырожденных деревьев.

        Рекурсивный in_order на дереве высоты n исчерпывает стек вызовов;
        эта версия держит явный стек глубины h и пригодна для дерева-«списка».
        """
        result: list[int] = []
        stack: list[Node] = []
        node = self.root
        while stack or node is not None:
            while node is not None:
                stack.append(node)
                node = node.left
            node = stack.pop()
            result.append(node.key)
            node = node.right
        return result

    # -- Характеристики дерева ----------------------------------------------

    def height(self) -> int:
        """Высота дерева: число рёбер на самом длинном пути от корня.

        Пустое дерево имеет высоту −1, дерево из одного узла — 0.
        Итеративный обход: на вырожденном дереве рекурсия глубины n недопустима.
        """
        if self.root is None:
            return -1
        best = 0
        stack: list[tuple[Node, int]] = [(self.root, 0)]
        while stack:
            node, depth = stack.pop()
            if depth > best:
                best = depth
            if node.left is not None:
                stack.append((node.left, depth + 1))
            if node.right is not None:
                stack.append((node.right, depth + 1))
        return best

    def size(self) -> int:
        """Число узлов в дереве."""
        if self.root is None:
            return 0
        count = 0
        stack = [self.root]
        while stack:
            node = stack.pop()
            count += 1
            if node.left is not None:
                stack.append(node.left)
            if node.right is not None:
                stack.append(node.right)
        return count

    def is_valid(self) -> bool:
        """Проверка инварианта BST по границам допустимых ключей.

        Для каждого узла хранится интервал (lo, hi), внутри которого обязан
        лежать его ключ; спуск влево сужает верхнюю границу до ключа узла,
        спуск вправо — нижнюю. Проверка эквивалентна in-order-проверке (для
        бинарного дерева возрастающий in-order равносилен инварианту BST), но
        не зависит от корректности реализации обхода и от памяти под список
        ключей: стек имеет глубину O(h), а нарушитель находится на месте.
        """
        stack: list[tuple[Node, float, float]] = [(self.root, -math.inf, math.inf)] \
            if self.root is not None else []
        while stack:
            node, low, high = stack.pop()
            if not low < node.key < high:
                return False
            if node.left is not None:
                stack.append((node.left, low, node.key))
            if node.right is not None:
                stack.append((node.right, node.key, high))
        return True

    def min_key(self) -> int | None:
        """Минимальный ключ (самый левый узел); None для пустого дерева."""
        if self.root is None:
            return None
        node = self.root
        while node.left is not None:
            node = node.left
        return node.key

    def max_key(self) -> int | None:
        """Максимальный ключ (самый правый узел); None для пустого дерева."""
        if self.root is None:
            return None
        node = self.root
        while node.right is not None:
            node = node.right
        return node.key


# ---------------------------------------------------------------------------
# 2. Верификация: инвариант BST и сверка с эталоном (docs/ai-verification.md)
# ---------------------------------------------------------------------------


class SelfCheckError(Exception):
    """Нарушен контракт или инвариант реализации."""


def expect(condition: bool, message: str) -> None:
    """Явная проверка вместо assert: assert-ы исчезают при запуске python -O."""
    if not condition:
        raise SelfCheckError(message)


def check_boundary() -> None:
    """Пустое дерево, один узел, три случая удаления, известные обходы."""
    # Пустое дерево
    t = BST()
    expect(t.search(1) is False, "пустое дерево: search вернул True")
    expect(t.in_order() == [] and t.pre_order() == [] and t.post_order() == [],
           "пустое дерево: обходы не пусты")
    expect(t.level_order() == [], "пустое дерево: level_order не пуст")
    expect(t.height() == -1 and t.size() == 0, "пустое дерево: высота/размер")
    expect(t.min_key() is None and t.max_key() is None, "пустое дерево: min/max")
    expect(t.is_valid(), "пустое дерево: инвариант нарушен")
    t.delete(1)  # удаление из пустого дерева не должно падать

    # Один узел
    t.insert(5)
    expect(t.search(5) and not t.search(4), "один узел: поиск")
    expect(t.height() == 0 and t.size() == 1, "один узел: высота/размер")
    expect(t.in_order() == [5], "один узел: in_order")

    # Три случая удаления на маленьком дереве: 5, 2, 8, 1, 3
    for k in (2, 8, 1, 3):
        t.insert(k)
    t.delete(1)                       # лист
    expect(t.in_order() == [2, 3, 5, 8], f"удаление листа: {t.in_order()}")
    t.delete(2)                       # узел с одним ребёнком
    expect(t.in_order() == [3, 5, 8], f"удаление узла с одним ребёнком: {t.in_order()}")
    t.delete(5)                       # корень с двумя детьми (через преемника)
    expect(t.in_order() == [3, 8], f"удаление корня с двумя детьми: {t.in_order()}")
    expect(t.is_valid(), "после удалений инвариант BST нарушен")
    t.delete(42)                      # отсутствующий ключ
    expect(t.in_order() == [3, 8], "удаление отсутствующего ключа изменило дерево")

    # Обходы на известном дереве 4-2-6-1-3-5-7 (вставка по уровням)
    t2 = BST()
    for k in (4, 2, 6, 1, 3, 5, 7):
        t2.insert(k)
    expect(t2.in_order() == [1, 2, 3, 4, 5, 6, 7], "in_order на 4-2-6-1-3-5-7")
    expect(t2.pre_order() == [4, 2, 1, 3, 6, 5, 7], "pre_order на 4-2-6-1-3-5-7")
    expect(t2.post_order() == [1, 3, 2, 5, 7, 6, 4], "post_order на 4-2-6-1-3-5-7")
    expect(t2.level_order() == [4, 2, 6, 1, 3, 5, 7], "level_order на 4-2-6-1-3-5-7")
    expect(t2.height() == 2 and t2.size() == 7, "высота/размер на 4-2-6-1-3-5-7")
    expect(t2.iterative_in_order() == t2.in_order(), "iterative_in_order расходится")

    # Дубликаты игнорируются
    t3 = BST()
    for k in (3, 3, 3):
        t3.insert(k)
    expect(t3.size() == 1, f"дубликаты не игнорируются: размер {t3.size()}")


def check_random_commands() -> None:
    """Сверка операций с эталоном set/sorted на случайных последовательностях.

    300 последовательностей до 80 команд: после каждой команды проверяются
    инвариант BST, размер и полное содержимое (in-order против sorted(set)).
    """
    rng = random.Random(0)
    for _ in range(300):
        tree = BST()
        etalon: set[int] = set()
        for _ in range(rng.randint(1, 80)):
            key = rng.randint(-30, 30)
            if rng.random() < 0.6:
                tree.insert(key)
                etalon.add(key)
            else:
                tree.delete(key)
                etalon.discard(key)
            expect(tree.is_valid(), f"инвариант BST нарушен на ключе {key}")
            expect(tree.iterative_in_order() == sorted(etalon),
                   f"in-order расходится с эталоном на ключе {key}")
        expect(tree.size() == len(etalon), "размер не совпал с мощностью эталона")
        for key in range(-30, 31):
            expect(tree.search(key) == (key in etalon), f"search({key}) расходится с эталоном")
        if etalon:
            expect(tree.min_key() == min(etalon), "min_key расходится с эталоном")
            expect(tree.max_key() == max(etalon), "max_key расходится с эталоном")


def check_traversals() -> None:
    """Согласованность обходов между собой и структура уровня."""
    rng = random.Random(1)
    for _ in range(100):
        tree = BST()
        keys = rng.sample(range(200), rng.randint(1, 60))
        for key in keys:
            tree.insert(key)
        ino = tree.in_order()
        expect(sorted(ino) == sorted(keys), "in_order — не перестановка входа")
        expect(sorted(tree.pre_order()) == ino, "pre_order — не перестановка входа")
        expect(sorted(tree.post_order()) == ino, "post_order — не перестановка входа")
        expect(sorted(tree.level_order()) == ino, "level_order — не перестановка входа")
        expect(tree.iterative_in_order() == ino, "iterative_in_order расходится с in_order")
        expect(tree.size() == len(keys), "size расходится с числом ключей")

        # В level_order каждый родитель обязан идти раньше своих детей.
        order = {key: i for i, key in enumerate(tree.level_order())}
        stack = [tree.root]
        while stack:
            node = stack.pop()
            if node is None:
                continue
            for child in (node.left, node.right):
                if child is not None:
                    expect(order[node.key] < order[child.key],
                           "level_order: ребёнок раньше родителя")
                    stack.append(child)


def check_height_bounds() -> None:
    """Высота BST из n различных ключей лежит между log₂(n+1)−1 и n−1."""
    rng = random.Random(2)
    for n in (1, 2, 3, 7, 15, 63, 200, 1_000):
        tree = BST()
        for key in rng.sample(range(10 * n + 10), n):
            tree.insert(key)
        h = tree.height()
        lower = math.ceil(math.log2(n + 1)) - 1     # минимально возможная высота
        expect(lower <= h <= n - 1, f"высота {h} вне [{lower}, {n - 1}] для n={n}")
        expect(tree.size() == n, "size расходится с n")


def check_degenerate() -> None:
    """Упорядоченная вставка даёт дерево-«список» высоты n−1, но инвариант цел."""
    n = 500
    tree = BST()
    for key in range(n):
        tree.insert(key)
    expect(tree.height() == n - 1, f"вырожденное дерево: высота {tree.height()} != {n - 1}")
    expect(tree.iterative_in_order() == list(range(n)), "вырожденное дерево: in-order")
    expect(tree.is_valid(), "вырожденное дерево: инвариант нарушен")
    _, comparisons = tree.search_with_cost(n - 1)
    expect(comparisons == n, f"поиск последнего ключа: {comparisons} сравнений вместо {n}")


def self_check() -> None:
    """Все проверки по разделам; при любой ошибке замеры не выполняются."""
    checks = [
        ("граничные случаи и три случая удаления", check_boundary),
        ("случайные последовательности против set/sorted", check_random_commands),
        ("согласованность обходов", check_traversals),
        ("границы высоты", check_height_bounds),
        ("вырожденное дерево", check_degenerate),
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
# 3. Бенчмарк: поиск в BST против поиска в списке (docs/reproducibility.md)
# ---------------------------------------------------------------------------


def bench_single(call) -> float:
    """Медиана времени одного вызова call() по REPEATS запускам, с прогревом."""
    call()  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        call()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def list_search_cost(keys: list[int], key: int) -> int:
    """Сравнения в линейном поиске по списку (тот же счётчик, что у BST)."""
    comparisons = 0
    for value in keys:
        comparisons += 1
        if value == key:
            break
    return comparisons


def build_random_tree(n: int, rng: random.Random) -> BST:
    """BST из n случайных различных ключей (равномерно из [0, 10n))."""
    tree = BST()
    for key in rng.sample(range(10 * n), n):
        tree.insert(key)
    return tree


def run_benchmarks(seed: int, out_dir: Path) -> None:
    """Сравнение поиска в BST и в списке; вырожденное дерево; графики."""
    rng = random.Random(seed)
    print("\n## Параметры\n")
    print(f"- seed = 30 + вариант = {seed}")
    print(f"- размеры: {', '.join(_num(n) for n in SIZES)}")
    print(f"- поисков в серии: {QUERIES}; повторов на точку: {REPEATS}, медиана")
    print("- ключи: `random.sample(range(10n), n)` — различные, равномерно")

    rows: list[dict[str, float]] = []
    for n in SIZES:
        tree = build_random_tree(n, rng)
        keys = sorted(rng.sample(range(10 * n), n))
        queries = [rng.randint(0, 10 * n - 1) for _ in range(QUERIES)]  # ~90 % отсутствуют

        t_bst = bench_single(lambda: [tree.search(q) for q in queries])
        t_list_in = bench_single(lambda: [q in keys for q in queries])
        t_list_py = bench_single(lambda: [list_search_cost(keys, q) for q in queries])

        cmp_bst = statistics.mean(tree.search_with_cost(q)[1] for q in queries)
        cmp_list = statistics.mean(list_search_cost(keys, q) for q in queries)
        rows.append({
            "n": n, "h": tree.height(), "t_bst": t_bst,
            "t_list_in": t_list_in, "t_list_py": t_list_py,
            "cmp_bst": cmp_bst, "cmp_list": cmp_list,
        })

    print("\n## Поиск: BST против списка\n")
    print("| n | высота h | t BST, с | t список `in`, с | t список (Python), с "
          "| сравнений BST | сравнений списка |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        print(f"| {_num(int(row['n']))} | {int(row['h'])} | {row['t_bst']:.4f} | "
              f"{row['t_list_in']:.4f} | {row['t_list_py']:.4f} | "
              f"{row['cmp_bst']:.1f} | {row['cmp_list']:.1f} |")

    print("\n## Высота дерева и её оценки\n")
    print("| n | h(BST) | log₂ n | h / log₂ n | асимптотика случайного BST ≈ 2.99·log₂ n "
          "| гарантия AVL 1.44·log₂(n+2) |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        n = int(row["n"])
        lg = math.log2(n)
        print(f"| {_num(n)} | {int(row['h'])} | {lg:.2f} | {row['h'] / lg:.2f} | "
              f"{2.99 * lg:.1f} | {1.4405 * math.log2(n + 2) - 0.3277:.1f} |")

    print("\n## Вырожденное дерево: упорядоченная вставка\n")
    print("| n | h(вырожденное) | t BST (случайные ключи), с | t BST (упорядоченные), с "
          "| замедление | сравнений на поиск |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: |")
    degenerate_rows: list[tuple[int, int, float]] = []
    for n in DEGENERATE_SIZES:
        linear_tree = BST()
        for key in range(n):
            linear_tree.insert(key)
        random_tree = build_random_tree(n, rng)
        queries = [rng.randint(0, n - 1) for _ in range(DEGENERATE_QUERIES)]
        t_deg = bench_single(lambda: [linear_tree.search(q) for q in queries])
        t_rand = bench_single(lambda: [random_tree.search(q) for q in queries])
        cmp_deg = statistics.mean(linear_tree.search_with_cost(q)[1] for q in queries)
        print(f"| {_num(n)} | {linear_tree.height()} | {t_rand:.4f} | {t_deg:.4f} | "
              f"×{t_deg / t_rand:.1f} | {cmp_deg:.1f} |")
        degenerate_rows.append((n, linear_tree.height(), t_deg, t_rand))

    plot_results(rows, degenerate_rows, out_dir)


def _num(value: int) -> str:
    """Число с пробелами между разрядами для читаемости таблиц (12 345)."""
    return f"{value:,}".replace(",", " ")


def plot_results(rows, degenerate_rows, out_dir: Path) -> None:
    """Графики: время поиска, сравнения и высота дерева."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib не установлен — графики пропущены.")
        return

    ns = [row["n"] for row in rows]

    # --- Рисунок 1: время поиска (log-log) и сравнения (log-log) -------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(ns, [row["t_bst"] for row in rows], marker="o", color="#264653",
                 label="поиск в BST")
    axes[0].plot([n for n, _, _, _ in degenerate_rows],
                 [t_deg for _, _, t_deg, _ in degenerate_rows], marker="v", linestyle="--",
                 color="#8d0801", label="BST из упорядоченных ключей")
    axes[0].plot(ns, [row["t_list_in"] for row in rows], marker="x", color="grey",
                 label="`q in list` (C)")
    axes[0].plot(ns, [row["t_list_py"] for row in rows], marker="s", linestyle=":",
                 color="#e76f51", label="список (Python)")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("размер входа n")
    axes[0].set_ylabel("время серии поисков, с")
    axes[0].set_title(f"Время {QUERIES} поисков (log-log)")
    axes[0].grid(True, which="both", linewidth=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(ns, [row["cmp_bst"] for row in rows], marker="o", color="#264653",
                 label="сравнений в BST")
    axes[1].plot(ns, [row["cmp_list"] for row in rows], marker="s", linestyle=":",
                 color="#e76f51", label="сравнений в списке")
    axes[1].plot(ns, [math.log2(n) + 1 for n in ns], color="grey", linewidth=0.8,
                 linestyle="--", label="log₂ n + 1")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("размер входа n")
    axes[1].set_ylabel("среднее число сравнений на поиск")
    axes[1].set_title("Сравнения на один поиск (log-log)")
    axes[1].grid(True, which="both", linewidth=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "lab05_search.png", dpi=150)
    plt.close(fig)

    # --- Рисунок 2: высота дерева -------------------------------------------
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax.plot(ns, [row["h"] for row in rows], marker="o", color="#264653",
            label="h(BST) на случайных ключах")
    ax.plot(ns, [math.log2(n) for n in ns], color="grey", linestyle=":",
            label="log₂ n — нижняя граница для сбалансированного дерева")
    ax.plot(ns, [2.99 * math.log2(n) for n in ns], color="#2a9d8f", linestyle="-.",
            linewidth=1, label="асимптотика 2.99·log₂ n (4.311·ln n)")
    ax.plot(ns, [1.4405 * math.log2(n + 2) - 0.3277 for n in ns], color="#e9c46a",
            linewidth=1.2, label="гарантия AVL: 1.44·log₂(n+2)")
    ax.set_xscale("log")
    ax.set_xlabel("число ключей n")
    ax.set_ylabel("высота h")
    ax.set_title("Случайные ключи: h и её границы")
    ax.grid(True, which="both", linewidth=0.3)
    ax.legend(fontsize=8)

    ax2.plot(ns, [row["h"] for row in rows], marker="o", color="#264653",
             label="случайные ключи")
    deg_ns = [n for n, _, _, _ in degenerate_rows]
    ax2.plot(deg_ns, [h for _, h, _, _ in degenerate_rows], marker="v", linestyle="--",
             color="#8d0801", label="упорядоченные ключи: h = n − 1")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("число ключей n")
    ax2.set_ylabel("высота h (log)")
    ax2.set_title("Вырождение: h = n − 1 против h = Θ(log n)")
    ax2.grid(True, which="both", linewidth=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "lab05_height.png", dpi=150)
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
    run_benchmarks(seed, args.out)


if __name__ == "__main__":
    main()
