"""Час одного розрахунку для шару залежно від кількості вузлів і мод (табл. 1, п. 5.3)."""
import time, numpy as np
from lsie.contour import circle
from lsie.dynamic import solve_pressure_problem


def main():
    for n, M in ((64, 2), (128, 2), (128, 8), (256, 8), (256, 16)):
        c = circle(1.0, n); t = time.time()
        solve_pressure_problem(c, h=3.0, omega=1.0, nu=0.3, profile=lambda z: np.exp(-(z/0.75)**2), n_modes=M)
        print(n, M, '%.2f s' % (time.time()-t), flush=True)


if __name__ == '__main__':
    main()
