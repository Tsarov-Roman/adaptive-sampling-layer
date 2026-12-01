"""
Розподіл мод між обчислювальними процесами.

Моди розділяються точно, тому паралелізм за ними ідеальний: обміну
даними немає, послідовна частка близька до нуля. Проте моди мають різну
вартість, і рівномірний розподіл за кількістю дає значний перекіс.

Вартість моди визначається потрібною дискретизацією контуру. Розв'язок
моди з номером k змінюється на масштабі 1/gamma_k, тому кількість вузлів
має зростати пропорційно gamma_k. Вимір на круговому отворі з
зіставленням з аналітичним розв'язком дає для похибки 1e-7:

    k = 1  -> n = 32     k = 4  -> n = 128
    k = 2  -> n = 64     k = 8  -> n = 256

тобто n приблизно дорівнює 12 * gamma_k * a з нижньою межею 32.

Звідси теоретична вартість формування пропорційна n^2, вартість
розв'язання n^3, а сумарна вартість моди зростає як куб її номера.

УВАГА: вимір спростовує цю оцінку. На розмірностях у кілька сотень
бібліотека лінійної алгебри не виходить на кубічну асимптотику, і
фактичне зростання виявляється ближчим до лінійного з половиною: від
першої до восьмої моди виміряний час зростає у 39 разів проти 690 за
моделлю. Тому модельні ваги придатні лише для попереднього планування,
а для висновків про прискорення потрібні виміряні ваги, отримані на тій
самій машині. Скрипт benchmark_parallel це робить.

Задача розподілу є задачею пакування з дискретними елементами різної
ваги: розбити множину мод на p груп так, щоб максимальна сумарна вага
групи була найменшою. Оптимум тут кутовий і досягається не на
рівномірному розподілі.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def gamma_of(k: int, h: float) -> float:
    """Власне число моди з номером k для умов ковзного защемлення."""
    return (2 * k - 1) * np.pi / (2.0 * h)


def nodes_for_mode(k: int, h: float, a: float = 1.0, factor: float = 12.0,
                   n_min: int = 32) -> int:
    """Потрібна кількість вузлів контуру для моди з номером k.

    Правило n = factor * gamma_k * a з нижньою межею та округленням до
    парного, бо квадратура Кресса вимагає парної кількості вузлів.
    """
    n = max(n_min, int(np.ceil(factor * gamma_of(k, h) * a)))
    return n + (n % 2)


def mode_cost(k: int, h: float, a: float = 1.0, q: int = 3,
              kernel_weight: float = 1.0) -> float:
    """Теоретична оцінка вартості моди в умовних одиницях.

    Завищує зростання вартості з номером моди, див. застереження у
    заголовку модуля. Для планування використовувати виміряні ваги.

    Складається з формування, пропорційного квадрату розмірності та
    вартості обчислення ядра, і розв'язання, пропорційного кубу.
    """
    n = nodes_for_mode(k, h, a)
    N = q * n
    return kernel_weight * N ** 2 + (2.0 / 3.0) * N ** 3


def memory_estimate(k: int, h: float, a: float = 1.0, chunk: int = 64) -> float:
    """Оцінка піку пам'яті на одну моду в мегабайтах.

    Основне споживання дають дві матриці оператора розміру 3n на 3n
    комплексних чисел та проміжні масиви блока рядків. Вимір на
    круговому отворі: n = 256 дає 34 МБ, n = 548 дає 95 МБ при блоці 64.
    """
    n = nodes_for_mode(k, h, a)
    operators = 2 * (3 * n) ** 2 * 16
    intermediates = 6 * chunk * n * 18 * 16
    return (operators + intermediates) / 1e6


def total_memory(n_modes: int, p: int, h: float, a: float = 1.0,
                 chunk: int = 64) -> float:
    """Оцінка сумарного піку пам'яті для p процесів, у мегабайтах.

    Береться найгірший випадок: усі процеси одночасно обробляють свої
    найдорожчі моди.
    """
    costs = sorted((memory_estimate(k, h, a, chunk)
                    for k in range(1, n_modes + 1)), reverse=True)
    return sum(costs[:p])


@dataclass
class Balance:
    groups: list[list[int]]
    loads: list[float]

    @property
    def makespan(self) -> float:
        return max(self.loads) if self.loads else 0.0

    @property
    def imbalance(self) -> float:
        """Відношення максимального завантаження до середнього."""
        if not self.loads:
            return 1.0
        mean = sum(self.loads) / len(self.loads)
        return self.makespan / mean if mean > 0 else 1.0

    @property
    def efficiency(self) -> float:
        """Частка корисного завантаження: обернена до перекосу."""
        return 1.0 / self.imbalance


def balance_uniform(costs: dict[int, float], p: int) -> Balance:
    """Рівномірний розподіл за кількістю мод, без урахування ваги."""
    keys = sorted(costs)
    groups = [keys[i::p] for i in range(p)]
    return Balance(groups, [sum(costs[k] for k in g) for g in groups])


def balance_lpt(costs: dict[int, float], p: int) -> Balance:
    """Розподіл за спаданням ваги: найважча мода йде до найменш
    завантаженого процесу.

    Класична жадібна схема для задачі пакування. Дає гарантію не гірше
    ніж 4/3 - 1/(3p) від оптимуму й на практиці близька до нього.
    """
    groups: list[list[int]] = [[] for _ in range(p)]
    loads = [0.0] * p
    for k in sorted(costs, key=lambda x: -costs[x]):
        i = int(np.argmin(loads))
        groups[i].append(k)
        loads[i] += costs[k]
    for g in groups:
        g.sort()
    return Balance(groups, loads)


def plan(n_modes: int, p: int, h: float, a: float = 1.0,
         kernel_weight: float = 1.0) -> dict:
    """План розподілу мод між p процесами.

    Повертає обидва варіанти розподілу для порівняння та оцінку виграшу
    від балансування.
    """
    costs = {k: mode_cost(k, h, a, kernel_weight=kernel_weight)
             for k in range(1, n_modes + 1)}
    uni = balance_uniform(costs, p)
    lpt = balance_lpt(costs, p)
    total = sum(costs.values())
    return {
        "costs": costs,
        "total": total,
        "uniform": uni,
        "balanced": lpt,
        "ideal": total / p,
        "speedup_uniform": total / uni.makespan,
        "speedup_balanced": total / lpt.makespan,
    }


def report(n_modes: int, p_list, h: float, a: float = 1.0) -> str:
    lines = ["  p    прискорення      прискорення     виграш",
             "       рівномірно       з балансуванням"]
    for p in p_list:
        r = plan(n_modes, p, h, a)
        lines.append("%4d   %10.2f       %10.2f      %5.2f x"
                     % (p, r["speedup_uniform"], r["speedup_balanced"],
                        r["speedup_balanced"] / r["speedup_uniform"]))
    return "\n".join(lines)
