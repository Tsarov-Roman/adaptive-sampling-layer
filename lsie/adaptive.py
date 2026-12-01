"""
Адаптивне поповнення сховища.

Задача. Сховище має покрити параметричний простір так, щоб відновлення
в довільній його точці давало похибку не гіршу за задану. Наперед
невідомо, де саме потрібна густа сітка: залежність від одних параметрів
плавна, від інших різка, і рівномірне покриття або марнує обчислювальний
ресурс, або не забезпечує точності.

Це окремий випадок задачі за неповної специфікації: вимога задана, а
конфігурація, що її задовольняє, невідома й визначається в процесі.

Схема. Замість наперед заданої сітки працює цикл:

    1. Обчислити розв'язки у вузлах поточної сітки.
    2. Оцінити похибку відновлення в проміжних точках.
    3. Обрати інтервали, де похибка перевищує поріг.
    4. Додати вузли лише в них і повернутися до кроку 1.

Оцінка похибки будується без залучення точного розв'язку: значення в
кандидатській точці відновлюється двічі, за всіма наявними вузлами та
за проредженим удвічі набором, і різниця слугує оцінкою. Це стандартний
прийом оцінки апостеріорної похибки; він дає оцінку зверху й не
потребує еталона, якого в реальному застосуванні немає.

Дискретність. Вузол можна або обчислити, або ні; половини вузла не
буває. Тому вибір конфігурації є задачею з дискретним ресурсом, а
залежність витрат від досягнутої точності східчаста.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline


@dataclass
class RefinementLog:
    """Протокол одного кроку поповнення."""

    step: int
    n_nodes: int
    max_error: float
    added: list[float] = field(default_factory=list)
    evaluations: int = 0


class AdaptiveGrid1D:
    """Адаптивне покриття однієї осі параметричного простору.

    Працює з довільною функцією, яка обчислює цільову величину в точці.
    У застосуванні до сховища такою функцією є повний розрахунок
    розв'язку з подальшим виділенням потрібної величини.
    """

    #: Апостеріорна оцінка занижує фактичну похибку приблизно вчетверо,
    #: бо порівняння повного й проредженого наборів вимірює приріст
    #: точності, а не саму похибку. Допуск тому множиться на цей запас.
    SAFETY = 4.0

    def __init__(self, evaluate, lo: float, hi: float, tol: float = 1e-3,
                 n_start: int = 5, max_nodes: int = 200, safety: float | None = None):
        self.evaluate = evaluate
        self.lo, self.hi = float(lo), float(hi)
        self.safety = self.SAFETY if safety is None else float(safety)
        self.tol_target = float(tol)
        self.tol = float(tol) / self.safety
        self.max_nodes = int(max_nodes)
        self.nodes = list(np.linspace(lo, hi, n_start))
        self.values = [self.evaluate(x) for x in self.nodes]
        self.evaluations = len(self.nodes)
        self.log: list[RefinementLog] = []

    # --- відновлення ---------------------------------------------------------

    def _spline(self, nodes=None, values=None):
        x = np.asarray(self.nodes if nodes is None else nodes, dtype=float)
        y = np.asarray(self.values if values is None else values, dtype=float)
        order = np.argsort(x)
        return CubicSpline(x[order], y[order])

    def predict(self, x):
        """Відновлене значення в довільній точці."""
        return self._spline()(x)

    def _error_estimate(self, x: float) -> float:
        """Апостеріорна оцінка похибки відновлення в точці.

        Порівнюються два відновлення: за повним набором вузлів і за
        проредженим удвічі. Точний розв'язок не залучається.
        """
        if len(self.nodes) < 7:
            return np.inf
        order = np.argsort(self.nodes)
        xs = np.asarray(self.nodes)[order]
        ys = np.asarray(self.values)[order]
        coarse = CubicSpline(xs[::2], ys[::2])
        fine = self._spline()
        denom = max(abs(float(fine(x))), 1e-30)
        return abs(float(fine(x)) - float(coarse(x))) / denom

    # --- крок поповнення -----------------------------------------------------

    def step(self) -> RefinementLog:
        """Один крок: оцінити похибку й додати вузли там, де вона велика."""
        xs = np.sort(np.asarray(self.nodes))
        mids = 0.5 * (xs[:-1] + xs[1:])
        errs = np.array([self._error_estimate(m) for m in mids])

        need = [m for m, e in zip(mids, errs) if e > self.tol]
        room = self.max_nodes - len(self.nodes)
        if room <= 0:
            need = []
        elif len(need) > room:
            order = np.argsort(-errs)
            need = [mids[i] for i in order[:room]]

        for m in need:
            self.nodes.append(float(m))
            self.values.append(self.evaluate(float(m)))
            self.evaluations += 1

        finite = errs[np.isfinite(errs)]
        rec = RefinementLog(step=len(self.log) + 1, n_nodes=len(self.nodes),
                            max_error=float(finite.max()) if finite.size else np.inf,
                            added=[float(m) for m in need],
                            evaluations=self.evaluations)
        self.log.append(rec)
        return rec

    def run(self, max_steps: int = 12) -> list[RefinementLog]:
        """Повний цикл до досягнення допуску або вичерпання бюджету."""
        for _ in range(max_steps):
            rec = self.step()
            if not rec.added:
                break
        return self.log

    # --- звітність -----------------------------------------------------------

    def report(self) -> str:
        lines = ["  крок  вузлів  оцінка похибки  додано  обчислень"]
        for r in self.log:
            err = "%.2e" % r.max_error if np.isfinite(r.max_error) else "     -"
            lines.append("  %4d  %6d  %14s  %6d  %9d"
                         % (r.step, r.n_nodes, err, len(r.added), r.evaluations))
        return "\n".join(lines)

    def uniform_cost(self, tol: float | None = None) -> int:
        """Скільки вузлів знадобилося б за рівномірного покриття.

        Оцінка спирається на четвертий порядок збіжності кубічного
        сплайна: щоб знизити похибку в c разів, крок треба зменшити в
        корінь четвертого степеня з c.
        """
        tol = self.tol if tol is None else tol
        if not self.log:
            return 0
        # Береться перший крок з визначеною оцінкою: на початкових
        # кроках вузлів замало, і оцінка не обчислюється.
        ref = next((r for r in self.log if np.isfinite(r.max_error)), None)
        if ref is None or ref.max_error <= tol:
            return self.log[0].n_nodes
        factor = (ref.max_error / tol) ** 0.25
        return int(np.ceil((ref.n_nodes - 1) * factor)) + 1
