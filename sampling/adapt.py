"""Метод адаптивного вибору точок повного розрахунку на відрізку параметра.
Індикатор: різниця відновлень кубічним сплайном за повним і прорідженим удвічі
наборами вузлів у серединах інтервалів, нормована на max|f| у вузлах.
Поріг: max(eps, q*nu)/s, де nu - пілотна оцінка похибки дискретизації (формула (6) статті),
s - коефіцієнт запасу, q - множник узгодження. wmin - найменша ширина інтервалу
відносно довжини відрізка; вужчі інтервали з великим індикатором позначаються
як такі, що містять особливу точку (атрибут flagged)."""
import numpy as np
from scipy.interpolate import CubicSpline

def spline(x, y):
    o = np.argsort(x); return CubicSpline(np.asarray(x)[o], np.asarray(y)[o])

def indicator(xs, ys):
    o = np.argsort(xs); xs = np.asarray(xs)[o]; ys = np.asarray(ys)[o]
    S = CubicSpline(xs, ys)
    keep = np.r_[np.arange(0, len(xs), 2)]
    if keep[-1] != len(xs) - 1: keep = np.r_[keep, len(xs) - 1]
    S2 = CubicSpline(xs[keep], ys[keep])
    mids = 0.5 * (xs[:-1] + xs[1:])
    scale = max(np.max(np.abs(ys)), 1e-300)
    eta = np.abs(S(mids) - S2(mids)) / scale
    return xs, mids, eta

class Coverage:
    def __init__(self, f, a, b, eps, s=4.0, n0=5, nmax=400, nu=0.0, q=3.0, batch=None, wmin=0.0):
        self.f, self.a, self.b = f, a, b
        self.eps_req = eps; self.nu = nu; self.q = q
        self.eps_eff = max(eps, q * nu)
        self.s = s; self.nmax = nmax; self.batch = batch
        self.x = list(np.linspace(a, b, n0)); self.y = list(f(np.array(self.x)))
        self.log = []; self.stopped = None; self.wmin = wmin*(b-a); self.flagged = []
    def run(self, steps=60):
        for k in range(steps):
            xs = np.sort(self.x)
            if len(xs) < 7:
                new = 0.5 * (xs[:-1] + xs[1:]); eta = None
            else:
                xs, mids, eta = indicator(self.x, self.y)
                sel = eta > self.eps_eff / self.s
                if self.wmin > 0:
                    narrow = (xs[1:] - xs[:-1]) < self.wmin
                    self.flagged = list(mids[sel & narrow]); sel = sel & ~narrow
                new = mids[sel]; et = eta[sel]
                order = np.argsort(-et); new = new[order]
                if self.batch: new = new[:self.batch]
            room = self.nmax - len(self.x)
            if len(new) == 0: self.stopped = 'criterion'; break
            if room <= 0: self.stopped = 'budget'; break
            new = new[:room]
            self.x += list(new); self.y += list(self.f(np.array(new)))
            self.log.append((len(self.x), None if eta is None else float(eta.max())))
        else:
            self.stopped = 'steps'
        return self
    @property
    def n(self): return len(self.x)
    def predict(self, t): return spline(self.x, self.y)(t)

def actual_error(xs, ys, tc, fc):
    S = spline(xs, ys); return float(np.max(np.abs(S(tc) - fc)) / np.max(np.abs(fc)))

def uniform_needed(f, a, b, target, tc, fc, nmax=2001, cache=None):
    """Найменша непарна N рівномірної сітки з фактичною похибкою <= target.
    Перебір N = 5, 7, 9, ... (для дешевих f) з кешем значень."""
    for N in range(5, nmax + 1, 2):
        x = np.linspace(a, b, N); y = f(x)
        if actual_error(x, y, tc, fc) <= target: return N
    return None

def uniform_needed_bisect(f, a, b, target, tc, fc, nmax=1025):
    """Для дорогих f: геометричне брекетування і поділ навпіл за N
    (непарні N); припускається монотонність похибки за N."""
    def ok(N):
        x = np.linspace(a, b, N); return actual_error(x, f(x), tc, fc) <= target
    lo, hi = 3, 5
    while not ok(hi):
        lo, hi = hi, 2 * hi - 1
        if hi > nmax: return None
    while hi - lo > 2:
        mid = (lo + hi) // 2
        if mid % 2 == 0: mid += 1
        if mid >= hi: mid = hi - 2
        if ok(mid): hi = mid
        else: lo = mid
    return hi
