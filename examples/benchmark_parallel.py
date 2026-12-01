"""
Заміри паралельного прискорення. Запускати на багатоядерній машині.

    python benchmark_parallel.py                 повний прогін
    python benchmark_parallel.py --modes 16      інша кількість мод
    python benchmark_parallel.py --quick         скорочений прогін

Що робить скрипт.

1. Міряє реальний час розв'язання кожної моди окремо. Це дає ваги для
   балансування замість модельних оцінок.
2. Порівнює виміряні ваги з модельною оцінкою, за якою вартість моди
   зростає як куб її номера.
3. Будує розподіл мод між процесами двома способами: рівномірно за
   кількістю та з балансуванням за вагою.
4. Запускає обидва розподіли на реальних процесах і міряє прискорення
   та ефективність.

Результат зберігається у benchmark_results.csv.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import lsie
from lsie.contour import circle
from lsie.elastic import ModalElasticBIE
from lsie.parallel import (balance_lpt, balance_uniform, gamma_of,
                           memory_estimate, mode_cost, nodes_for_mode,
                           total_memory)

H = 1.0
A = 1.0
NU = 1.0 / 3.0


def solve_mode(k: int) -> float:
    """Розв'язання однієї моди. Повертає витрачений час."""
    t0 = time.perf_counter()
    n = nodes_for_mode(k, H, A)
    c = circle(A, n)
    t = np.zeros((c.n, 3), dtype=complex)
    t[:, 0] = np.real(c.normal)
    t[:, 1] = np.imag(c.normal)
    ModalElasticBIE(c, gamma_of(k, H), NU).solve(t)
    return time.perf_counter() - t0


def run_group(modes: list[int]) -> float:
    """Послідовне розв'язання групи мод одним процесом."""
    t0 = time.perf_counter()
    for k in modes:
        solve_mode(k)
    return time.perf_counter() - t0


def measure_weights(n_modes: int, repeats: int = 3) -> dict[int, float]:
    """Вимір часу окремих мод з повторами.

    Береться мінімум із повторів, а не середнє. Стороннє навантаження на
    машину може лише сповільнити розрахунок, тому найшвидший прогін
    найближчий до істинної вартості. Середнє чи медіана залишили б
    вплив завад, а вони спотворюють ваги для балансування.
    """
    print("1. Вимір часу окремих мод (повторів: %d, береться мінімум)" % repeats)
    print("     k     n   мінімум  розкид   модель     відношення")
    w = {}
    ref = None
    for k in range(1, n_modes + 1):
        runs = [solve_mode(k) for _ in range(repeats)]
        dt = min(runs)
        spread = (max(runs) / dt - 1.0) if dt > 0 else 0.0
        w[k] = dt
        m = mode_cost(k, H, A)
        if ref is None:
            ref = dt / m
        mark = "  !" if spread > 0.25 else ""
        print("   %3d  %4d  %8.3f  %5.0f%%  %.2e     %6.2f%s"
              % (k, nodes_for_mode(k, H, A), dt, 100 * spread, m,
                 dt / (m * ref), mark))
    _check_monotone(w)
    return w


def _check_monotone(w: dict[int, float]) -> None:
    """Попередження про порушення монотонності ваг.

    Вартість моди має зростати з номером. Порушення означає, що вимір
    зіпсований стороннім навантаженням, і балансування працюватиме на
    хибних вагах.
    """
    keys = sorted(w)
    bad = [k for a, k in zip(keys, keys[1:]) if w[k] < w[a]]
    if bad:
        print("\n   УВАГА: монотонність порушена для мод %s." % bad)
        print("   Вимір зіпсований стороннім навантаженням. Закрийте інші")
        print("   програми й повторіть; інакше балансування працює наосліп.")
    else:
        print("\n   Монотонність ваг не порушена.")


def run_parallel(groups: list[list[int]], p: int) -> float:
    t0 = time.perf_counter()
    with Pool(processes=p) as pool:
        pool.map(run_group, groups)
    return time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", type=int, default=16)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--mem", type=float, default=2000.0,
                    help="бюджет пам'яті на всі процеси, МБ")
    ap.add_argument("--repeats", type=int, default=3,
                    help="повторів при вимірі ваги кожної моди")
    args = ap.parse_args()

    print("Версія пакета:", lsie.__version__, "—", lsie.__build__)
    if lsie.__version__ < "0.6.1":
        print("УВАГА: виконується стара версія. Розпакуйте архів заново,")
        print("замінивши файли, і перевірте, що немає теки __pycache__.")
        return
    ncpu = os.cpu_count() or 1
    print("Доступно ядер:", ncpu)
    print("Мод:", args.modes)
    print("Найбільша мода: %d вузлів, близько %.0f МБ"
          % (nodes_for_mode(args.modes, H, A),
             memory_estimate(args.modes, H, A)))
    print()

    weights = measure_weights(args.modes, repeats=args.repeats)
    total = sum(weights.values())
    print("\n   сумарний послідовний час: %.3f с\n" % total)

    p_list = [p for p in (2, 4, 8, 12, 16, 24, 32) if p <= ncpu]
    # Відсіюємо конфігурації, які напевно не влізуть у пам'ять.
    budget_mb = args.mem
    dropped = [p for p in p_list if total_memory(args.modes, p, H, A) > budget_mb]
    if dropped:
        print("Пропущено через пам'ять (потрібно понад %.0f МБ): %s\n"
              % (budget_mb, dropped))
        p_list = [p for p in p_list if p not in dropped]
    if args.quick:
        p_list = p_list[:3]
    if not p_list:
        print("Одне ядро: паралельні заміри неможливі.")
        p_list = []

    rows = []
    print("2. Заміри прискорення")
    print("    p   рівномірно            з балансуванням")
    print("        час, с  приск.  ефек.  час, с  приск.  ефек.")
    for p in p_list:
        uni = balance_uniform(weights, p)
        lpt = balance_lpt(weights, p)
        tu = min(run_parallel(uni.groups, p) for _ in range(args.repeats))
        tb = min(run_parallel(lpt.groups, p) for _ in range(args.repeats))
        su, sb = total / tu, total / tb
        if max(su / p, sb / p) > 1.05:
            print("      (ефективність понад одиницю: послідовна база",
                  "завищена завадами)")
        print("  %3d   %7.3f %7.2f %6.2f  %7.3f %7.2f %6.2f"
              % (p, tu, su, su / p, tb, sb, sb / p))
        rows.append({
            "p": p, "time_uniform": tu, "speedup_uniform": su,
            "efficiency_uniform": su / p, "time_balanced": tb,
            "speedup_balanced": sb, "efficiency_balanced": sb / p,
            "predicted_uniform": total / uni.makespan,
            "predicted_balanced": total / lpt.makespan,
        })

    if rows:
        with open("benchmark_results.csv", "w", newline="", encoding="utf8") as f:
            wcsv = csv.DictWriter(f, fieldnames=list(rows[0]))
            wcsv.writeheader()
            wcsv.writerows(rows)
        print("\nРезультати збережено у benchmark_results.csv")

    print("\n3. Передбачення моделі за виміряними вагами")
    print("    p   стеля прискорення")
    for p in (2, 4, 8, 16, 32, 64):
        lpt = balance_lpt(weights, p)
        print("  %3d   %10.2f" % (p, total / lpt.makespan))
    kmax = max(weights, key=lambda k: weights[k])
    print("\n   найдорожча мода k=%d забирає %.1f%% усієї роботи,"
          % (kmax, 100 * weights[kmax] / total))
    print("   тому прискорення не може перевищити %.2f"
          % (total / weights[kmax]))


if __name__ == "__main__":
    main()
