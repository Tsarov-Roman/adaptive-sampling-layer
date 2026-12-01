"""
Модальна задача: поздовжній зсув шару з отвором.

Скалярний аналог повної задачі, придатний для перевірки модальної схеми.
Переміщення u3 = w(x1, x2, z) задовольняє рівняння Лапласа, а подання

    w = sum_m W_m(x1, x2) * cos(gamma_m z),   gamma_m = m*pi/h

зводить його до сімейства двовимірних рівнянь Гельмгольца з уявним
параметром

    lap W_m - gamma_m^2 W_m = 0.

Фундаментальний розв'язок для m > 0 виражається через модифіковану
функцію Бесселя K0(gamma_m r), для m = 0 переходить у логарифм. Саме ці
ядра входять у повну задачу теорії пружності, тому перевірка модальної
схеми на скалярному випадку контролює ту саму машинерію: розклад
навантаження за модами, обчислення спеціальних функцій, збіжність за
довжиною ряду.

Для кругового отвору задача має точний розв'язок рядом за функціями
K_n(gamma_m r), що дає зовнішній еталон, незалежний від реалізації.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ive, iv, kn, kvp

_SPLIT_LIMIT = 8.0    # масштаб згасання зрізки виділення особливості
_SPLIT_ORDER = 6      # порядок зрізки


def _cutoff(x):
    """Гладке зрізання виділення особливості за великого аргументу.

    Тотожність K0 = -I0 ln r + s чинна скрізь, але I0 зростає
    експоненційно, а K0 згасає, тому за великого аргументу різниця
    втрачає значущі розряди. Виділення тому гаситься множником, який
    спадає швидше за зростання I0. Різке обрізання тут непридатне: воно
    робить підінтегральну функцію розривною і руйнує квадратуру.
    """
    return np.exp(-np.clip(x / _SPLIT_LIMIT, 0.0, 40.0) ** _SPLIT_ORDER)

from .contour import Contour
from .quadrature import arclength_integral


def log_weights(n: int) -> np.ndarray:
    """Ваги квадратури Кресса для логарифмічної особливості.

    Наближає int_0^{2pi} ln(4 sin^2((t_i - tau)/2)) f(tau) dtau сумою
    sum_j R[i, j] f_j. Для гладкої f точність експоненційна, на відміну
    від трапецієподібної формули з поправкою на діагональ.
    """
    if n % 2 != 0:
        raise ValueError("кількість вузлів має бути парною")
    N = n // 2
    i = np.arange(n)
    # Ваги залежать лише від різниці індексів, тому обчислюється один
    # рядок, а матриця будується як циркулянт. Це знімає кубічні витрати
    # пам'яті, які виникали при прямому підсумовуванні по гармоніках.
    d0 = 2.0 * np.pi * i / n
    m = np.arange(1, N)
    row = -(2.0 * np.pi / N) * (np.cos(np.outer(d0, m)) / m).sum(axis=1)
    row -= (np.pi / N ** 2) * np.cos(N * d0)
    idx = (i[None, :] - i[:, None]) % n
    return row[idx]


class ModalScalarSolver:
    """Зовнішня задача Неймана для рівняння Гельмгольца з уявним параметром.

    Розв'язок подається потенціалом простого шару зі щільністю sigma:

        W(x) = int_L sigma(y) G(x, y) ds(y),   G = K0(lam |x - y|) / (2 pi).

    Для lam = 0 ядро замінюється логарифмічним. Гранична умова Неймана
    з боку матеріалу дає рівняння другого роду, особливість ядра якого
    усувна: похідна K0 по нормалі при збігу точок має скінченну границю,
    пропорційну кривині.
    """

    def __init__(self, contour: Contour, lam: float):
        self.c = contour
        self.lam = float(lam)
        self.n = contour.n
        self._built = False

    def _kernel_dn(self) -> np.ndarray:
        """Матриця похідної ядра за нормаллю в точці спостереження.

        Ядро подвійного шару для K0 має слабку логарифмічну особливість,
        якої немає в лапласовому випадку. Розклад

            lam*K1(lam r) = 1/r + lam*I1(lam r)*ln(r) + s(r),   s гладка,

        дозволяє відокремити три частини: лапласову cos/r^2, гладку на
        гладкому контурі; логарифмічну, яка інтегрується квадратурою
        Кресса; і гладкий залишок для трапецієподібної формули.
        Знак при I1 перевірено чисельно: протилежний знак дає негладкий
        залишок і подвоює похибку.
        """
        c = self.c
        n, lam = self.n, self.lam
        h = 2.0 * np.pi / n
        z, nrm = c.z, c.normal
        ds = c.ds

        dx = z[None, :] - z[:, None]
        r = np.abs(dx)
        np.fill_diagonal(r, 1.0)
        cosang = np.real(np.conj(nrm)[:, None] * dx)

        lap = cosang / r ** 2
        np.fill_diagonal(lap, -c.curvature / 2.0)
        K = h * lap * ds[None, :] / (2.0 * np.pi)

        if lam == 0.0:
            return K

        geom = (cosang / r) * ds[None, :]          # множник порядку r
        x = lam * r
        A = lam * ive(1, x) * np.exp(np.clip(x, 0.0, 700.0)) * _cutoff(x) * geom
        rest = (lam * kn(1, lam * r) - 1.0 / r) * geom
        smooth = rest - A * np.log(r)
        np.fill_diagonal(A, 0.0)
        np.fill_diagonal(smooth, 0.0)

        t = c.t
        d = t[None, :] - t[:, None]
        chord = np.abs(2.0 * np.sin(d / 2.0))
        rho = np.where(chord > 1e-14, r / np.where(chord > 1e-14, chord, 1.0), 0.0)
        np.fill_diagonal(rho, ds)

        R = log_weights(n)
        add = 0.5 * R * A + h * (A * np.log(rho) + smooth)
        np.fill_diagonal(add, 0.0)
        return K + add / (2.0 * np.pi)

    def assemble(self) -> None:
        self.K = self._kernel_dn()
        # Нормаль спрямована в матеріал, тому граничне значення похідної
        # потенціалу простого шару з боку матеріалу має знак мінус.
        # Знак перевірено зіставленням з точним розв'язком для кола.
        self.M = -0.5 * np.eye(self.n) + self.K
        self._built = True

    def solve(self, neumann_data: np.ndarray) -> np.ndarray:
        if not self._built:
            self.assemble()
        self.rhs = np.asarray(neumann_data, dtype=float)
        self.sigma = np.linalg.solve(self.M, self.rhs)
        return self.sigma

    def potential_on_boundary(self) -> np.ndarray:
        """Значення W на контурі (потенціал простого шару неперервний)."""
        c = self.c
        n, lam = self.n, self.lam
        ds = c.ds * (2.0 * np.pi / n)
        r = np.abs(c.z[None, :] - c.z[:, None])
        np.fill_diagonal(r, 1.0)
        if lam == 0.0:
            G = -np.log(r) / (2.0 * np.pi)
            diag = -(np.log(ds / 2.0) - 1.0) / (2.0 * np.pi)
        else:
            G = kn(0, lam * r) / (2.0 * np.pi)
            diag = -(np.log(lam * ds / 4.0) + 0.5772156649015329 - 1.0) / (2.0 * np.pi)
        return self._single_layer_matrix() @ self.sigma

    def _single_layer_matrix(self) -> np.ndarray:
        """Матриця потенціалу простого шару з квадратурою Кресса.

        Ядро розкладається на логарифмічну та гладку частини:
        K0(lam r) = -I0(lam r) ln(r) + [K0(lam r) + I0(lam r) ln(r)],
        причому квадратна дужка аналітична. Далі
        ln r = ln|2 sin((t - tau)/2)| + ln(rho), де rho гладка й додатна.
        """
        c = self.c
        n, lam = self.n, self.lam
        h = 2.0 * np.pi / n
        t = c.t
        d = t[None, :] - t[:, None]
        chord = np.abs(2.0 * np.sin(d / 2.0))
        r = np.abs(c.z[None, :] - c.z[:, None])

        rho = np.where(chord > 1e-14, r / np.where(chord > 1e-14, chord, 1.0), 0.0)
        np.fill_diagonal(rho, c.ds)                      # границя r/chord = |z'|

        if lam == 0.0:
            I0 = np.ones_like(r)
            smooth = np.zeros_like(r)
            np.fill_diagonal(smooth, 0.0)
        else:
            x = lam * r
            I0 = ive(0, x) * np.exp(np.clip(x, 0.0, 700.0)) * _cutoff(x)
            with np.errstate(divide="ignore", invalid="ignore"):
                smooth = kn(0, lam * r) + I0 * np.log(r)
            np.fill_diagonal(smooth, -(0.5772156649015329 + np.log(lam / 2.0)))

        R = log_weights(n)
        # -I0 * ln|2 sin(d/2)|  ->  ваги Кресса, поділені навпіл
        A = -(0.5) * R * I0 * (c.ds[None, :])
        # -I0 * ln(rho)  та гладка частина  ->  трапецієподібна формула
        A += h * (-(I0 * np.log(rho)) + smooth) * c.ds[None, :]
        return A / (2.0 * np.pi)

    def residual(self) -> float:
        b = self.M @ self.sigma - self.rhs
        return float(np.max(np.abs(b)) / max(np.max(np.abs(self.rhs)), 1e-30))


def exact_circle_modal(a: float, lam: float, coeffs: dict[int, complex],
                       theta: np.ndarray) -> np.ndarray:
    """Точний розв'язок зовнішньої задачі Неймана для кругового отвору.

    Дані Неймана подано рядом Фур'є: dW/dr|_{r=a} = sum f_n exp(i n theta).
    Розв'язок W = sum c_n K_n(lam r) exp(i n theta) з
    c_n = f_n / (lam * K_n'(lam a)). Повертає W на контурі.
    """
    out = np.zeros_like(theta, dtype=complex)
    for nn, fn in coeffs.items():
        denom = lam * kvp(abs(nn), lam * a, 1)
        out = out + (fn / denom) * kn(abs(nn), lam * a) * np.exp(1j * nn * theta)
    return out
