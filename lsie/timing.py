"""
Заміри часу за фазами обчислювального процесу.

Розділення на фазу формування матриці та фазу її розв'язання потрібне,
щоб замінити модельну оцінку частки витрат beta на виміряну величину.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class PhaseTimes:
    n: int
    size: int
    assemble: float
    solve: float
    extra: float = 0.0

    @property
    def total(self) -> float:
        return self.assemble + self.solve + self.extra

    @property
    def beta(self) -> float:
        """Частка фази формування в сумі двох основних фаз."""
        return self.assemble / (self.assemble + self.solve)


@dataclass
class Timer:
    marks: dict = field(default_factory=dict)
    _t0: float = 0.0
    _label: str | None = None

    def __call__(self, label: str):
        self._label = label
        return self

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        dt = time.perf_counter() - self._t0
        self.marks[self._label] = self.marks.get(self._label, 0.0) + dt
        return False


def profile_solver(solver_factory, sizes, repeats: int = 1) -> list[PhaseTimes]:
    """Профілювання за розмірностями.

    solver_factory(n) має повертати об'єкт з методами assemble() і solve().
    """
    out = []
    for n in sizes:
        ta = ts = 0.0
        for _ in range(repeats):
            s = solver_factory(n)
            t0 = time.perf_counter()
            s.assemble()
            t1 = time.perf_counter()
            s.solve()
            t2 = time.perf_counter()
            ta += t1 - t0
            ts += t2 - t1
        out.append(PhaseTimes(n=n, size=2 * n, assemble=ta / repeats, solve=ts / repeats))
    return out


def report(rows: list[PhaseTimes]) -> str:
    lines = ["   n     N      T_form, c     T_розв, c    beta"]
    for r in rows:
        lines.append(
            "%5d %5d   %10.4f   %10.4f   %6.3f"
            % (r.n, r.size, r.assemble, r.solve, r.beta)
        )
    return "\n".join(lines)


def fit_exponent(sizes: np.ndarray, times: np.ndarray) -> float:
    """Показник степеня у залежності T ~ N^p за методом найменших квадратів."""
    m = times > 0
    p = np.polyfit(np.log(np.asarray(sizes)[m]), np.log(np.asarray(times)[m]), 1)
    return float(p[0])
