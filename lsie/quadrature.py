"""
Квадратури для інтегралів з ядром Коші на замкненому гладкому контурі.

Для гладкого замкненого контуру трапецієподібна формула у параметрі є
спектрально точною. Особливість ядра Коші виділяється аналітично за
тотожністю

    PV int_L dtau / (tau - t) = i*pi,   t in L,

після чого підінтегральна функція стає гладкою, а її значення в точці
збігу дорівнює похідній щільності за параметром:

    lim_{s->t} [g(z(s)) - g(z(t))] * z'(s) / (z(s) - z(t)) = dg/ds |_t.

Це дає діагональний елемент дискретного оператора без окремої обробки.
"""

from __future__ import annotations

import numpy as np

from .contour import Contour, _spectral_derivative


def cauchy_pv(contour: Contour, g: np.ndarray) -> np.ndarray:
    """Головне значення інтеграла Коші у вузлах контуру.

    Обчислює PV int_L g(tau) dtau / (tau - t_j) для всіх j.
    """
    z = contour.z
    dz = contour.dz
    n = contour.n
    h = 2.0 * np.pi / n

    diff = z[None, :] - z[:, None]          # z_k - z_j
    np.fill_diagonal(diff, 1.0)             # заглушка, діагональ обробляється окремо
    num = (g[None, :] - g[:, None]) * dz[None, :]
    kernel = num / diff
    np.fill_diagonal(kernel, 0.0)

    dg_ds = _spectral_derivative(g)
    return h * (kernel.sum(axis=1) + dg_ds) + 1j * np.pi * g


def cauchy_pv_matrix(contour: Contour) -> np.ndarray:
    """Матриця дискретного оператора головного значення.

    Повертає C, для якої C @ g відтворює cauchy_pv(contour, g).
    Потрібна тоді, коли оператор входить у систему лінійних рівнянь.
    """
    z = contour.z
    dz = contour.dz
    n = contour.n
    h = 2.0 * np.pi / n

    diff = z[None, :] - z[:, None]
    np.fill_diagonal(diff, 1.0)
    w = dz[None, :] / diff                  # ваги при g_k
    np.fill_diagonal(w, 0.0)

    C = h * w
    # доданок -g_j * sum_{k != j} dz_k/(z_k - z_j)
    C[np.diag_indices(n)] -= h * w.sum(axis=1)

    # діагональний внесок dg/ds як спектральна похідна
    k = np.fft.fftfreq(n, d=1.0 / n)
    D = np.fft.ifft(np.diag(1j * k) @ np.fft.fft(np.eye(n), axis=0), axis=0)
    C += h * D

    C[np.diag_indices(n)] += 1j * np.pi
    return C


def cauchy_off(contour: Contour, g: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Інтеграл Коші в точках, що не лежать на контурі."""
    pts = np.atleast_1d(np.asarray(points, dtype=complex))
    h = 2.0 * np.pi / contour.n
    kernel = contour.dz[None, :] / (contour.z[None, :] - pts[:, None])
    return h * (kernel * g[None, :]).sum(axis=1)


def trapz_contour(contour: Contour, values: np.ndarray) -> complex:
    """Контурний інтеграл int_L f(tau) dtau."""
    h = 2.0 * np.pi / contour.n
    return complex(h * np.sum(values * contour.dz))


def arclength_integral(contour: Contour, values: np.ndarray) -> complex:
    """Інтеграл за довжиною дуги int_L f ds."""
    h = 2.0 * np.pi / contour.n
    return complex(h * np.sum(values * contour.ds))
