"""
Параметризація контуру поперечного перерізу отвору.

Контур задається комплекснозначною 2pi-періодичною функцією z(t).
Похідні обчислюються спектрально (через ШПФ), що для гладких замкнених
контурів дає експоненційну точність.

Основні величини, потрібні розрахунковому ядру:
    z, dz, ddz   -- точка контуру та перші дві похідні за параметром;
    ds           -- елемент довжини дуги |dz|;
    normal       -- зовнішня одинична нормаль;
    curvature    -- кривина;
    r0           -- радіус найбільшого вписаного кола (входить у сталу alpha);
    a_char       -- характерний розмір отвору (радіус описаного кола).
"""

from __future__ import annotations

import numpy as np


def _spectral_derivative(values: np.ndarray) -> np.ndarray:
    """Похідна 2pi-періодичної функції, заданої у рівновіддалених вузлах."""
    n = values.size
    k = np.fft.fftfreq(n, d=1.0 / n)
    return np.fft.ifft(1j * k * np.fft.fft(values))


class Contour:
    """Замкнений гладкий контур, обхід проти годинникової стрілки."""

    def __init__(self, z_func, n: int, name: str = "contour", params: dict | None = None):
        if n % 2 != 0:
            raise ValueError("кількість вузлів має бути парною")
        self.n = int(n)
        self.name = name
        self.params = dict(params or {})
        self.t = 2.0 * np.pi * np.arange(n) / n
        self.z = np.asarray(z_func(self.t), dtype=complex)
        if self.z.shape != self.t.shape:
            raise ValueError("z_func має повертати масив тієї самої довжини")
        self.dz = _spectral_derivative(self.z)
        self.ddz = _spectral_derivative(self.dz)

    # --- геометричні величини ------------------------------------------------

    @property
    def ds(self) -> np.ndarray:
        """Елемент довжини дуги на одиницю параметра."""
        return np.abs(self.dz)

    @property
    def length(self) -> float:
        """Периметр контуру (трапецієподібна формула, спектрально точна)."""
        return float(np.sum(self.ds) * 2.0 * np.pi / self.n)

    @property
    def tangent(self) -> np.ndarray:
        """Одиничний дотичний вектор як комплексне число."""
        return self.dz / np.abs(self.dz)

    @property
    def normal(self) -> np.ndarray:
        """Зовнішня одинична нормаль. Для обходу проти годинникової стрілки
        зовнішня нормаль до зовнішньої області дорівнює -i * tangent."""
        return -1j * self.tangent

    @property
    def curvature(self) -> np.ndarray:
        """Кривина зі знаком."""
        num = np.imag(np.conj(self.dz) * self.ddz)
        return num / np.abs(self.dz) ** 3

    @property
    def centroid(self) -> complex:
        """Центроїд області, обмеженої контуром."""
        x, y = self.z.real, self.z.imag
        dx, dy = self.dz.real, self.dz.imag
        area = 0.5 * np.sum(x * dy - y * dx) * 2.0 * np.pi / self.n
        cx = np.sum((x ** 2) * dy) * (2.0 * np.pi / self.n) / (2.0 * area)
        cy = -np.sum((y ** 2) * dx) * (2.0 * np.pi / self.n) / (2.0 * area)
        return complex(cx, cy)

    @property
    def area(self) -> float:
        x, y = self.z.real, self.z.imag
        dx, dy = self.dz.real, self.dz.imag
        return float(0.5 * np.sum(x * dy - y * dx) * 2.0 * np.pi / self.n)

    # --- характерні розміри --------------------------------------------------

    def distance_to_boundary(self, points: np.ndarray) -> np.ndarray:
        """Мінімальна відстань від заданих точок до вузлів контуру."""
        pts = np.atleast_1d(np.asarray(points, dtype=complex))
        return np.min(np.abs(pts[:, None] - self.z[None, :]), axis=1)

    def inscribed_radius(self, grid: int = 160, refine: int = 3) -> float:
        """Радіус найбільшого кола, вписаного в область.

        Величина r0 з оцінки згасання позадіагональних блоків:
        alpha = pi * r0 / (2 a). Обчислюється прямим пошуком на сітці
        з подальшим локальним уточненням.
        """
        lo_x, hi_x = self.z.real.min(), self.z.real.max()
        lo_y, hi_y = self.z.imag.min(), self.z.imag.max()
        best = 0.0
        best_pt = self.centroid
        for _ in range(refine + 1):
            xs = np.linspace(lo_x, hi_x, grid)
            ys = np.linspace(lo_y, hi_y, grid)
            gx, gy = np.meshgrid(xs, ys)
            pts = (gx + 1j * gy).ravel()
            inside = self.contains(pts)
            if not np.any(inside):
                break
            pts = pts[inside]
            dist = self.distance_to_boundary(pts)
            idx = int(np.argmax(dist))
            if dist[idx] > best:
                best = float(dist[idx])
                best_pt = pts[idx]
            span_x = (hi_x - lo_x) / grid * 4.0
            span_y = (hi_y - lo_y) / grid * 4.0
            lo_x, hi_x = best_pt.real - span_x, best_pt.real + span_x
            lo_y, hi_y = best_pt.imag - span_y, best_pt.imag + span_y
        return best

    @property
    def a_char(self) -> float:
        """Характерний розмір отвору: радіус описаного кола відносно центроїда."""
        return float(np.max(np.abs(self.z - self.centroid)))

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Чи лежать точки всередині контуру (за індексом обертання)."""
        pts = np.atleast_1d(np.asarray(points, dtype=complex))
        w = np.sum(
            (self.dz[None, :] / (self.z[None, :] - pts[:, None]))
            * (2.0 * np.pi / self.n),
            axis=1,
        )
        return np.abs(w.imag / (2.0 * np.pi) - 1.0) < 0.5

    def refined(self, n: int) -> "Contour":
        """Той самий контур з іншою кількістю вузлів."""
        return Contour(self._z_func, n, self.name, self.params)

    def __repr__(self) -> str:
        return f"Contour({self.name}, n={self.n}, r0={self.inscribed_radius():.4f})"


# --- стандартні форми --------------------------------------------------------


def circle(radius: float = 1.0, n: int = 256) -> Contour:
    def f(t):
        return radius * np.exp(1j * t)

    c = Contour(f, n, "circle", {"radius": radius})
    c._z_func = f
    return c


def ellipse(a: float = 1.0, b: float = 0.5, angle: float = 0.0, n: int = 256) -> Contour:
    rot = np.exp(1j * angle)

    def f(t):
        return rot * (a * np.cos(t) + 1j * b * np.sin(t))

    c = Contour(f, n, "ellipse", {"a": a, "b": b, "angle": angle})
    c._z_func = f
    return c


def superellipse(a: float = 1.0, b: float = 1.0, p: float = 4.0, n: int = 256) -> Contour:
    """Суперелінс |x/a|^p + |y/b|^p = 1: від еліпса (p=2) до прямокутника
    із закругленнями (p велике). Параметр p керує локальною кривиною кутів."""

    def f(t):
        ct, st = np.cos(t), np.sin(t)
        x = a * np.sign(ct) * np.abs(ct) ** (2.0 / p)
        y = b * np.sign(st) * np.abs(st) ** (2.0 / p)
        return x + 1j * y

    c = Contour(f, n, "superellipse", {"a": a, "b": b, "p": p})
    c._z_func = f
    return c


def fourier_contour(coeffs: dict[int, complex], n: int = 256) -> Contour:
    """Контур, заданий скінченним набором коефіцієнтів Фур'є:
    z(t) = sum_k c_k exp(i k t). Це і є кінцевовимірний опис форми,
    придатний як координата параметричного простору сховища розв'язків."""

    def f(t):
        out = np.zeros_like(t, dtype=complex)
        for k, ck in coeffs.items():
            out = out + ck * np.exp(1j * k * t)
        return out

    c = Contour(f, n, "fourier", {"coeffs": dict(coeffs)})
    c._z_func = f
    return c
