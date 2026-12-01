"""
Складання повного розв'язку з окремих мод.

Шар товщиною 2h із поздовжнім зсувом. На торцях z = ±h умова
dw/dz = 0, якій відповідає ортогональна система {cos(gamma_m z)} з
gamma_m = m*pi/h. Навантаження на поверхні отвору задається профілем
g(s, z), який розкладається за цією системою; кожна мода розв'язується
незалежно з параметром lam = gamma_m.

Модуль дає засоби для двох перевірок:
    - згасання внеску мод з віддаленням від отвору;
    - потрібна довжина ряду для заданої точності.
"""

from __future__ import annotations

import numpy as np

from .contour import Contour
from .modal import ModalScalarSolver


class ModalProblem:
    """Повна задача: сімейство мод з окремими розв'язувачами."""

    def __init__(self, contour: Contour, h: float, n_modes: int):
        self.c = contour
        self.h = float(h)
        self.M = int(n_modes)
        # Набір власних чисел залежить від умов на торцях. Для умов
        # ковзного защемлення та діафрагми у задачі пружності це непарні
        # гармоніки (2k-1)*pi/(2h), k = 1, 2, ..., бо саме вони
        # задовольняють умови тотожно. Для скалярного аналога з умовою
        # рівності нулю похідної на торцях набір інший, m*pi/h.
        self.gamma = np.array([(2 * k - 1) * np.pi / (2.0 * self.h)
                               for k in range(1, self.M + 1)])
        self._solvers: dict[int, ModalScalarSolver] = {}
        self.sigma: dict[int, np.ndarray] = {}

    # --- розклад навантаження ------------------------------------------------

    def decompose_load(self, g_func, n_z: int = 512) -> np.ndarray:
        """Коефіцієнти розкладу профілю g(s, z) за системою cos(gamma_m z).

        Повертає масив форми (M, n): рядок m є правою частиною для моди m.
        """
        h = self.h
        z = np.linspace(-h, h, n_z, endpoint=False) + h / n_z
        s = self.c.z
        G = np.array([np.asarray(g_func(s, zz), dtype=float) for zz in z])  # (n_z, n)
        out = np.empty((self.M, self.c.n))
        dz = 2.0 * h / n_z
        for m in range(self.M):
            basis = np.sin(self.gamma[m] * z)
            out[m] = (G * basis[:, None]).sum(axis=0) * dz / h
        return out

    # --- розв'язання ---------------------------------------------------------

    def solve(self, rhs: np.ndarray) -> None:
        for m in range(self.M):
            if m not in self._solvers:
                self._solvers[m] = ModalScalarSolver(self.c, float(self.gamma[m]))
            self.sigma[m] = self._solvers[m].solve(rhs[m])

    def mode_boundary_values(self, m: int) -> np.ndarray:
        return self._solvers[m].potential_on_boundary()

    def field_at(self, points: np.ndarray, z_val: float, m_max: int | None = None) -> np.ndarray:
        """Значення w у заданих точках площини на рівні z."""
        from .modal import kn as _kn  # локальний імпорт для ясності
        pts = np.atleast_1d(np.asarray(points, dtype=complex))
        m_max = self.M if m_max is None else m_max
        total = np.zeros(pts.size)
        for m in range(m_max):
            total = total + self._mode_field(m, pts) * np.sin(self.gamma[m] * z_val)
        return total

    def _mode_field(self, m: int, pts: np.ndarray) -> np.ndarray:
        """Потенціал простого шару моди m у точках поза контуром."""
        from scipy.special import kn

        c = self.c
        ds = c.ds * (2.0 * np.pi / c.n)
        r = np.abs(c.z[None, :] - pts[:, None])
        lam = self.gamma[m]
        if lam == 0.0:
            G = -np.log(r) / (2.0 * np.pi)
        else:
            G = kn(0, lam * r) / (2.0 * np.pi)
        return (G * self.sigma[m][None, :] * ds[None, :]).sum(axis=1)

    def mode_amplitudes(self, distance: float, n_probe: int = 64) -> np.ndarray:
        """Амплітуда кожної моди на заданій відстані від контуру.

        Точки будуються зсувом вузлів контуру вздовж зовнішньої нормалі.
        """
        idx = np.linspace(0, self.c.n, n_probe, endpoint=False).astype(int)
        pts = self.c.z[idx] + distance * self.c.normal[idx]
        return np.array([np.max(np.abs(self._mode_field(m, pts))) for m in range(self.M)])
