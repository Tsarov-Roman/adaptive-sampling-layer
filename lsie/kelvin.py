"""
Модальний фундаментальний розв'язок тривимірної статичної пружності.

Для поля з залежністю exp(i*gam*z) рівняння Ламе зводяться до двовимірної
системи з параметром gam. Відповідний фундаментальний розв'язок отримано
перетворенням Фур'є розв'язку Кельвіна за координатою z.

Виведення. Розв'язок Кельвіна подається за Папковичем -- Нейбером з
Phi = 0 та Psi_i = F_i / (8*pi*(1-nu)*R), звідки

    2G u_i = 4(1-nu) Psi_i - d_i (x_k Psi_k).

Перетворення Фур'є за z використовує тотожності

    FT[1/R]  = 2 K0(gam r),
    FT[z/R]  = -2i r K1(gam r),

після чого диференціювання дає (a, b пробігають 1, 2):

    2G U_ab = 2c [ (3-4nu) delta_ab K0 + gam x_a x_b K1 / r ]
    2G U_a3 = 2c [ -i gam x_a K0 ]
    2G U_3b = 2c [ -i gam x_b K0 ]
    2G U_33 = 2c [ 4(1-nu) K0 - gam r K1 ]

де c = 1/(8 pi (1-nu)), а аргумент функцій Бесселя дорівнює gam*r.

Формули перевіряються прямим чисельним перетворенням Фур'є розв'язку
Кельвіна, тобто без залучення сторонніх даних.
"""

from __future__ import annotations

import numpy as np
from scipy.special import kn

# Діагональні елементи навмисне обчислюються з NaN у знаменнику й
# обнуляються викликачем, тому попередження про ділення на нуль тут
# очікувані й не свідчать про помилку.
_QUIET = dict(divide="ignore", invalid="ignore", over="ignore")


def kelvin_3d(dx: np.ndarray, dy: np.ndarray, dz: np.ndarray,
              nu: float, G: float = 1.0) -> np.ndarray:
    """Розв'язок Кельвіна: переміщення від зосередженої сили у просторі.

    Повертає масив форми (..., 3, 3), де елемент [..., i, j] є i-ю
    компонентою переміщення від одиничної сили в напрямку j.
    """
    with np.errstate(**_QUIET):
        x = np.stack([dx, dy, dz], axis=-1)
        R = np.sqrt((x ** 2).sum(axis=-1))
        R = np.where(R == 0.0, np.nan, R)
        pref = 1.0 / (16.0 * np.pi * G * (1.0 - nu))
        delta = np.eye(3)
        term1 = (3.0 - 4.0 * nu) * delta / R[..., None, None]
        term2 = x[..., :, None] * x[..., None, :] / R[..., None, None] ** 3
        return pref * (term1 + term2)


def modal_kelvin(dx: np.ndarray, dy: np.ndarray, gam: float,
                 nu: float, G: float = 1.0) -> np.ndarray:
    """Модальний фундаментальний розв'язок для параметра gam.

    Повертає комплексний масив форми (..., 3, 3). Для gam = 0 переходить
    у логарифмічний розв'язок плоскої деформації, який тут не
    обчислюється:ця межа розглядається окремо.
    """
    with np.errstate(**_QUIET):
        if gam <= 0.0:
            raise ValueError("для gam = 0 використовується плоский розв'язок")

        r = np.sqrt(dx ** 2 + dy ** 2)
        r = np.where(r == 0.0, np.nan, r)
        a = gam * r
        K0 = kn(0, a)
        K1 = kn(1, a)
        c = 1.0 / (8.0 * np.pi * (1.0 - nu))

        U = np.zeros(np.broadcast(dx, dy).shape + (3, 3), dtype=complex)
        xs = [dx, dy]
        for i in range(2):
            for j in range(2):
                d = 1.0 if i == j else 0.0
                U[..., i, j] = (3.0 - 4.0 * nu) * d * K0 + gam * xs[i] * xs[j] * K1 / r
        for i in range(2):
            U[..., i, 2] = -1j * gam * xs[i] * K0
            U[..., 2, i] = -1j * gam * xs[i] * K0
        U[..., 2, 2] = 4.0 * (1.0 - nu) * K0 - gam * r * K1

        return U * (2.0 * c) / (2.0 * G)


def modal_kelvin_numeric(dx: float, dy: float, gam: float, nu: float,
                         G: float = 1.0, zmax: float = 400.0,
                         nz: int = 400001) -> np.ndarray:
    """Той самий розв'язок прямим чисельним перетворенням Фур'є.

    Слугує еталоном для перевірки аналітичних формул: обчислюється
    інтеграл від розв'язку Кельвіна з ядром exp(-i gam z) за z.
    """
    z = np.linspace(-zmax, zmax, nz)
    dxa = np.full_like(z, dx)
    dya = np.full_like(z, dy)
    U = kelvin_3d(dxa, dya, z, nu, G)
    w = np.exp(-1j * gam * z)
    integ = U * w[:, None, None]
    return np.trapezoid(integ, z, axis=0)


def navier_residual(dx: float, dy: float, gam: float, nu: float,
                    G: float = 1.0, hstep: float = 1e-3) -> float:
    """Нев'язка рівнянь Ламе для модального фундаментального розв'язку.

    Поле u(x, y, z) = U(x, y) * exp(i gam z) підставляється в

        (lam + G) grad div u + G lap u = 0,

    причому похідні за x, y обчислюються скінченними різницями, а за z
    аналітично через множник i*gam. Перевірка не залучає жодних
    сторонніх даних і встановлює саме коректність формул, а не
    узгодженість реалізації з собою.
    """
    lam = 2.0 * G * nu / (1.0 - 2.0 * nu)
    h = hstep

    def U(px, py):
        return modal_kelvin(np.array(px), np.array(py), gam, nu, G)

    def d1(ax, px, py):
        if ax == 0:
            return (U(px + h, py) - U(px - h, py)) / (2 * h)
        return (U(px, py + h) - U(px, py - h)) / (2 * h)

    def d2(ax1, ax2, px, py):
        if ax1 == 0 and ax2 == 0:
            return (U(px + h, py) - 2 * U(px, py) + U(px - h, py)) / h ** 2
        if ax1 == 1 and ax2 == 1:
            return (U(px, py + h) - 2 * U(px, py) + U(px, py - h)) / h ** 2
        return (U(px + h, py + h) - U(px + h, py - h)
                - U(px - h, py + h) + U(px - h, py - h)) / (4 * h ** 2)

    ig = 1j * gam
    # div u для кожного стовпця j: d1 U_0j + d2 U_1j + i gam U_2j
    div = d1(0, dx, dy)[0, :] + d1(1, dx, dy)[1, :] + ig * U(dx, dy)[2, :]

    def div_at(px, py):
        return d1(0, px, py)[0, :] + d1(1, px, py)[1, :] + ig * U(px, py)[2, :]

    grad_div = np.zeros((3, 3), dtype=complex)
    grad_div[0, :] = (div_at(dx + h, dy) - div_at(dx - h, dy)) / (2 * h)
    grad_div[1, :] = (div_at(dx, dy + h) - div_at(dx, dy - h)) / (2 * h)
    grad_div[2, :] = ig * div

    lap = d2(0, 0, dx, dy) + d2(1, 1, dx, dy) + (ig ** 2) * U(dx, dy)

    res = (lam + G) * grad_div + G * lap
    scale = np.max(np.abs(lap)) + np.max(np.abs(grad_div))
    return float(np.max(np.abs(res)) / max(scale, 1e-300))


def modal_kelvin_grad(dx, dy, gam: float, nu: float, G: float = 1.0):
    """Похідні модального фундаментального розв'язку за x1 і x2.

    Повертає масив форми (..., 2, 3, 3): елемент [..., b, i, j] дорівнює
    d U_ij / d x_b. Похідні спеціальних функцій узято з тотожностей

        d K0(a)/dr = -gam K1,        d K1(a)/dr = -gam K0 - K1/r,

    звідки, зокрема, d(gam r K1)/dx_b = -gam^2 x_b K0.
    """
    with np.errstate(**_QUIET):
        dx = np.asarray(dx, dtype=float)
        dy = np.asarray(dy, dtype=float)
        r = np.sqrt(dx ** 2 + dy ** 2)
        r = np.where(r == 0.0, np.nan, r)
        a = gam * r
        K0 = kn(0, a)
        K1 = kn(1, a)
        C = 1.0 / (4.0 * np.pi * (1.0 - nu) * 2.0 * G)   # 2c/(2G)

        xs = [dx, dy]
        shape = np.broadcast(dx, dy).shape
        dV = np.zeros(shape + (2, 3, 3), dtype=complex)

        dK1_over_r = -gam * K0 / r ** 2 - 2.0 * K1 / r ** 3

        for b in range(2):
            xb = xs[b]
            for i in range(2):
                for j in range(2):
                    d_ij = 1.0 if i == j else 0.0
                    d_ib = 1.0 if i == b else 0.0
                    d_jb = 1.0 if j == b else 0.0
                    dV[..., b, i, j] = (
                        (3.0 - 4.0 * nu) * d_ij * (-gam * K1 * xb / r)
                        + gam * ((d_ib * xs[j] + d_jb * xs[i]) * K1 / r
                                 + xs[i] * xs[j] * xb * dK1_over_r)
                    )
            for i in range(2):
                d_ib = 1.0 if i == b else 0.0
                val = -1j * gam * d_ib * K0 + 1j * gam ** 2 * xs[i] * xb * K1 / r
                dV[..., b, i, 2] = val
                dV[..., b, 2, i] = val
            dV[..., b, 2, 2] = (-4.0 * (1.0 - nu) * gam * K1 * xb / r
                                + gam ** 2 * xb * K0)

        return dV * C


def modal_traction(dx, dy, nx, ny, gam: float, nu: float, G: float = 1.0):
    """Ядро тяжіння: вектор напружень на площадці з нормаллю (nx, ny, 0).

    Повертає масив форми (..., 3, 3), де [..., i, j] є i-ю компонентою
    тяжіння від одиничної сили в напрямку j. Нормаль лежить у площині
    поперечного перерізу, бо твірна поверхні отвору перпендикулярна до
    серединної площини, тому третя компонента нормалі дорівнює нулю.
    """
    with np.errstate(**_QUIET):
        lam = 2.0 * G * nu / (1.0 - 2.0 * nu)
        U = modal_kelvin(dx, dy, gam, nu, G)
        dU = modal_kelvin_grad(dx, dy, gam, nu, G)
        ig = 1j * gam

        div = dU[..., 0, 0, :] + dU[..., 1, 1, :] + ig * U[..., 2, :]

        shape = U.shape[:-2]
        sig = np.zeros(shape + (3, 3, 3), dtype=complex)   # [..., i, k, j]
        for j in range(3):
            eps = np.zeros(shape + (3, 3), dtype=complex)
            for i in range(2):
                for k in range(2):
                    eps[..., i, k] = 0.5 * (dU[..., i, k, j] + dU[..., k, i, j])
            for aa in range(2):
                val = 0.5 * (dU[..., aa, 2, j] + ig * U[..., aa, j])
                eps[..., aa, 2] = val
                eps[..., 2, aa] = val
            eps[..., 2, 2] = ig * U[..., 2, j]
            for i in range(3):
                for k in range(3):
                    d_ik = 1.0 if i == k else 0.0
                    sig[..., i, k, j] = lam * d_ik * div[..., j] + 2.0 * G * eps[..., i, k]

        nrm = [nx, ny]
        T = np.zeros(shape + (3, 3), dtype=complex)
        for i in range(3):
            for j in range(3):
                T[..., i, j] = sum(sig[..., i, k, j] * nrm[k] for k in range(2))
        return T
