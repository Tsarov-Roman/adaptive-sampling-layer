"""
Приклад роботи з розрахунковим ядром.

Запуск:
    python run_example.py

Нижче задано чотири розрахунки: перевірка на задачі Кірша, коефіцієнт
концентрації для еліпса, дослідження збіжності та заміри часу за фазами.
Змінюйте значення у блоці ПАРАМЕТРИ.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from lsie.contour import circle, ellipse, fourier_contour
from lsie.plane import PlaneHoleSolver, RemoteField
from lsie.timing import profile_solver, report

# ============================ ПАРАМЕТРИ ============================

N_NODES = 256          # кількість вузлів дискретизації контуру (парне)

# форма отвору: 'circle' | 'ellipse' | 'fourier'
SHAPE = "ellipse"
RADIUS = 1.0           # для circle
SEMI_A = 2.0           # більша піввісь для ellipse
SEMI_B = 1.0           # менша піввісь для ellipse
ANGLE = 0.0            # нахил еліпса, радіани

# навантаження на нескінченності
SIGMA_1 = 1.0          # перше головне напруження
SIGMA_2 = 0.0          # друге головне напруження
LOAD_ANGLE = np.pi / 2  # кут першого головного напрямку відносно осі x

# ===================================================================


def build_contour(n):
    if SHAPE == "circle":
        return circle(RADIUS, n)
    if SHAPE == "ellipse":
        return ellipse(SEMI_A, SEMI_B, ANGLE, n)
    if SHAPE == "fourier":
        # довільна форма через коефіцієнти Фур'є: z(t) = sum c_k exp(i k t)
        return fourier_contour({1: 1.0, -1: 0.25}, n)
    raise ValueError("невідома форма: " + SHAPE)


def main():
    print("=" * 62)
    print("1. Перевірка на задачі Кірша (коло, одновісний розтяг)")
    print("=" * 62)
    c = circle(1.0, 128)
    s = PlaneHoleSolver(c, RemoteField(1.0, 0.0, 0.0))
    s.solve()
    theta = np.angle(c.z)
    exact = 1.0 - 2.0 * np.cos(2.0 * theta)
    print("   Kt          = %.10f   (точно 3)" % s.stress_concentration())
    print("   нев'язка    = %.2e" % s.residual())
    print("   похибка поля= %.2e" % np.max(np.abs(s.hoop_stress() - exact)))

    print()
    print("=" * 62)
    print("2. Розрахунок для заданої форми та навантаження")
    print("=" * 62)
    c = build_contour(N_NODES)
    s = PlaneHoleSolver(c, RemoteField(SIGMA_1, SIGMA_2, LOAD_ANGLE))
    s.solve()
    hoop = s.hoop_stress()
    theta = np.angle(c.z - c.centroid)
    imax = int(np.argmax(np.abs(hoop)))
    print("   форма       = %s, вузлів %d" % (c.name, c.n))
    print("   периметр    = %.6f" % c.length)
    print("   площа       = %.6f" % c.area)
    print("   a (описане) = %.6f" % c.a_char)
    print("   r0 (вписане)= %.6f" % c.inscribed_radius())
    print("   alpha       = %.6f  (pi*r0/(2a), стала згасання)"
          % (np.pi * c.inscribed_radius() / (2.0 * c.a_char)))
    print("   Kt          = %.6f" % s.stress_concentration())
    print("   максимум у точці z = %.4f %+.4fi (кут %.1f градусів)"
          % (c.z[imax].real, c.z[imax].imag, np.degrees(theta[imax])))
    print("   нев'язка    = %.2e" % s.residual())

    np.savetxt(
        "hoop_stress.csv",
        np.column_stack([np.degrees(theta), c.z.real, c.z.imag, hoop]),
        delimiter=",",
        header="angle_deg,x,y,hoop_stress",
        comments="",
    )
    print("   розподіл напружень збережено у hoop_stress.csv")

    print()
    print("=" * 62)
    print("3. Збіжність за кількістю вузлів")
    print("=" * 62)
    print("     n        Kt          нев'язка")
    for n in (32, 64, 128, 256, 512):
        cc = build_contour(n)
        ss = PlaneHoleSolver(cc, RemoteField(SIGMA_1, SIGMA_2, LOAD_ANGLE))
        ss.solve()
        print("  %5d   %12.8f   %.2e" % (n, ss.stress_concentration(), ss.residual()))

    print()
    print("=" * 62)
    print("4. Заміри часу за фазами")
    print("=" * 62)
    rows = profile_solver(
        lambda n: PlaneHoleSolver(build_contour(n),
                                  RemoteField(SIGMA_1, SIGMA_2, LOAD_ANGLE)),
        [64, 128, 192, 256],
    )
    print(report(rows))
    print()
    print("   beta -- частка часу на формування матриці.")
    print("   Увага: у поточній реалізації формування має ту саму")
    print("   складність, що й розв'язання, тому beta майже стала.")


if __name__ == "__main__":
    main()
