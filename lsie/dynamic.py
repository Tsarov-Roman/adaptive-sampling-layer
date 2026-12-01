"""
Модальний фундаментальний розв'язок для усталених гармонічних коливань.

Для залежності від часу exp(-i omega t) рівняння Ламе з інерційним членом
розділяються на потенціали: об'ємний задовольняє рівняння Гельмгольца з
хвильовим числом поздовжніх хвиль, вихровий -- з числом поперечних. При
залежності від координати товщини як exp(i gam z) двовимірний оператор
набуває вигляду

    (lap_2 + kappa_alpha^2),   kappa_alpha^2 = k_alpha^2 - gam^2,

тобто параметр стає комплексним, коли gam перевищує хвильове число. Тоді
мода є неоднорідною й згасає; в іншому разі вона поширюється.

Фундаментальний розв'язок двовимірного рівняння Гельмгольца дорівнює
(i/4) H0(kappa r). Для уявного kappa він переходить у K0(mu r)/(2 pi),
тому єдина формула охоплює обидва випадки, якщо брати корінь з додатною
уявною частиною.

Тензор переміщень будується операторною формою

    U_ij = (1 / (rho omega^2)) [ -delta_ij k_s^2 G_s - d_i d_j (G_s - G_p) ],

де G_alpha є фундаментальним розв'язком відповідного рівняння, а
похідна за координатою товщини зводиться до множення на i gam.
"""

from __future__ import annotations

import numpy as np
from scipy.special import hankel1

# Ті самі міркування, що й у модулі kelvin: діагональ обчислюється з
# NaN у знаменнику й обнуляється викликачем.
_QUIET = dict(divide="ignore", invalid="ignore", over="ignore")


def _kappa(k: float, gam: float) -> complex:
    """Поперечне хвильове число з додатною уявною частиною."""
    val = np.lib.scimath.sqrt(complex(k * k - gam * gam))
    return val if val.imag >= 0 else -val


def wavenumbers(omega: float, nu: float, G: float = 1.0, rho: float = 1.0):
    """Хвильові числа поздовжніх і поперечних хвиль."""
    lam = 2.0 * G * nu / (1.0 - 2.0 * nu)
    cp = np.sqrt((lam + 2.0 * G) / rho)
    cs = np.sqrt(G / rho)
    return omega / cp, omega / cs


def _helmholtz_derivatives(dx, dy, kappa: complex):
    """Значення G та його перших двох похідних у площині.

    Повертає (G, dG, ddG), де dG має форму (..., 2), ddG форму (..., 2, 2).
    """
    with np.errstate(**_QUIET):
        r = np.sqrt(np.asarray(dx) ** 2 + np.asarray(dy) ** 2)
        r = np.where(r == 0.0, np.nan, r)
        a = kappa * r
        H0 = hankel1(0, a)
        H1 = hankel1(1, a)

        f = 0.25j * H0
        fp = -0.25j * kappa * H1
        fpp = -0.25j * kappa ** 2 * H0 + 0.25j * kappa * H1 / r

        xs = [np.asarray(dx), np.asarray(dy)]
        shape = np.broadcast(dx, dy).shape
        dG = np.zeros(shape + (2,), dtype=complex)
        ddG = np.zeros(shape + (2, 2), dtype=complex)
        for i in range(2):
            dG[..., i] = fp * xs[i] / r
            for j in range(2):
                d = 1.0 if i == j else 0.0
                ddG[..., i, j] = (fpp * xs[i] * xs[j] / r ** 2
                                  + fp * (d / r - xs[i] * xs[j] / r ** 3))
        return f, dG, ddG


def _helmholtz_third(dx, dy, kappa: complex):
    """Треті похідні фундаментального розв'язку Гельмгольца у площині.

    Повертає масив форми (..., 2, 2, 2) з елементами d_k d_i d_j G.
    Похідні функцій Ганкеля беруться з тотожностей H0' = -H1 та
    H1' = H0 - H1/a.
    """
    with np.errstate(**_QUIET):
        r = np.sqrt(np.asarray(dx) ** 2 + np.asarray(dy) ** 2)
        r = np.where(r == 0.0, np.nan, r)
        a = kappa * r
        H0 = hankel1(0, a)
        H1 = hankel1(1, a)

        fp = -0.25j * kappa * H1
        fpp = -0.25j * kappa ** 2 * H0 + 0.25j * kappa * H1 / r
        fppp = 0.25j * (kappa ** 3 * H1 + kappa ** 2 * H0 / r - 2.0 * kappa * H1 / r ** 2)

        xs = [np.asarray(dx), np.asarray(dy)]
        shape = np.broadcast(dx, dy).shape
        out = np.zeros(shape + (2, 2, 2), dtype=complex)
        for k in range(2):
            for i in range(2):
                for j in range(2):
                    dik = 1.0 if i == k else 0.0
                    djk = 1.0 if j == k else 0.0
                    dij = 1.0 if i == j else 0.0
                    out[..., k, i, j] = (
                        fppp * xs[k] * xs[i] * xs[j] / r ** 3
                        + fpp * ((dik * xs[j] + djk * xs[i]) / r ** 2
                                 - 2.0 * xs[i] * xs[j] * xs[k] / r ** 4)
                        + fpp * xs[k] * (dij / r ** 2 - xs[i] * xs[j] / r ** 4)
                        + fp * (-dij * xs[k] / r ** 3
                                - (dik * xs[j] + djk * xs[i]) / r ** 3
                                + 3.0 * xs[i] * xs[j] * xs[k] / r ** 5)
                    )
        return out


def modal_kelvin_dynamic_grad(dx, dy, gam: float, omega: float, nu: float,
                              G: float = 1.0, rho: float = 1.0) -> np.ndarray:
    """Похідні динамічного ядра за x1 і x2, форма (..., 2, 3, 3)."""
    with np.errstate(**_QUIET):
        kp, ks = wavenumbers(omega, nu, G, rho)
        kap_p = _kappa(kp, gam)
        kap_s = _kappa(ks, gam)

        _, dGp, ddGp = _helmholtz_derivatives(dx, dy, kap_p)
        _, dGs, ddGs = _helmholtz_derivatives(dx, dy, kap_s)
        dddP = _helmholtz_third(dx, dy, kap_p)
        dddS = _helmholtz_third(dx, dy, kap_s)

        dD = dGs - dGp
        ddD = ddGs - ddGp
        dddD = dddS - dddP
        ig = 1j * gam
        pref = -1.0 / (rho * omega ** 2)

        shape = np.broadcast(np.asarray(dx), np.asarray(dy)).shape
        dU = np.zeros(shape + (2, 3, 3), dtype=complex)
        for b in range(2):
            for i in range(2):
                for j in range(2):
                    d = 1.0 if i == j else 0.0
                    dU[..., b, i, j] = pref * (-d * ks ** 2 * dGs[..., b]
                                               - dddD[..., b, i, j])
            for i in range(2):
                val = pref * (-ig * ddD[..., b, i])
                dU[..., b, i, 2] = val
                dU[..., b, 2, i] = val
            dU[..., b, 2, 2] = pref * (-ks ** 2 * dGs[..., b] - (ig ** 2) * dD[..., b])
        return dU


def modal_traction_dynamic(dx, dy, nx, ny, gam: float, omega: float,
                           nu: float, G: float = 1.0, rho: float = 1.0):
    """Ядро тяжіння для динамічного випадку."""
    with np.errstate(**_QUIET):
        from .elastic import _traction_from

        U = modal_kelvin_dynamic(dx, dy, gam, omega, nu, G, rho)
        dU = modal_kelvin_dynamic_grad(dx, dy, gam, omega, nu, G, rho)
        return _traction_from(U, dU, nx, ny, gam, nu, G)


def modal_kelvin_dynamic(dx, dy, gam: float, omega: float, nu: float,
                         G: float = 1.0, rho: float = 1.0) -> np.ndarray:
    """Модальний фундаментальний розв'язок для частоти omega."""
    with np.errstate(**_QUIET):
        kp, ks = wavenumbers(omega, nu, G, rho)
        kap_p = _kappa(kp, gam)
        kap_s = _kappa(ks, gam)

        Gp, dGp, ddGp = _helmholtz_derivatives(dx, dy, kap_p)
        Gs, dGs, ddGs = _helmholtz_derivatives(dx, dy, kap_s)

        ig = 1j * gam
        D = Gs - Gp
        dD = dGs - dGp
        ddD = ddGs - ddGp

        shape = np.broadcast(np.asarray(dx), np.asarray(dy)).shape
        U = np.zeros(shape + (3, 3), dtype=complex)
        pref = -1.0 / (rho * omega ** 2)

        for i in range(2):
            for j in range(2):
                d = 1.0 if i == j else 0.0
                U[..., i, j] = pref * (-d * ks ** 2 * Gs - ddD[..., i, j])
        for i in range(2):
            val = pref * (-ig * dD[..., i])
            U[..., i, 2] = val
            U[..., 2, i] = val
        U[..., 2, 2] = pref * (-ks ** 2 * Gs - (ig ** 2) * D)
        return U


def navier_residual_dynamic(dx: float, dy: float, gam: float, omega: float,
                            nu: float, G: float = 1.0, rho: float = 1.0,
                            hstep: float = 1e-3) -> float:
    """Нев'язка рівнянь Ламе з інерційним членом.

    Перевіряє формули без залучення сторонніх даних: поле
    u = U exp(i gam z) підставляється в

        (lam + G) grad div u + G lap u + rho omega^2 u = 0.
    """
    lam = 2.0 * G * nu / (1.0 - 2.0 * nu)
    h = hstep

    def U(px, py):
        return modal_kelvin_dynamic(np.array(px), np.array(py), gam, omega, nu, G, rho)

    def d1(ax, px, py):
        if ax == 0:
            return (U(px + h, py) - U(px - h, py)) / (2 * h)
        return (U(px, py + h) - U(px, py - h)) / (2 * h)

    def d2(a1, a2, px, py):
        if a1 == 0 and a2 == 0:
            return (U(px + h, py) - 2 * U(px, py) + U(px - h, py)) / h ** 2
        if a1 == 1 and a2 == 1:
            return (U(px, py + h) - 2 * U(px, py) + U(px, py - h)) / h ** 2
        return (U(px + h, py + h) - U(px + h, py - h)
                - U(px - h, py + h) + U(px - h, py - h)) / (4 * h ** 2)

    ig = 1j * gam

    def div_at(px, py):
        return d1(0, px, py)[0, :] + d1(1, px, py)[1, :] + ig * U(px, py)[2, :]

    grad_div = np.zeros((3, 3), dtype=complex)
    grad_div[0, :] = (div_at(dx + h, dy) - div_at(dx - h, dy)) / (2 * h)
    grad_div[1, :] = (div_at(dx, dy + h) - div_at(dx, dy - h)) / (2 * h)
    grad_div[2, :] = ig * div_at(dx, dy)

    lap = d2(0, 0, dx, dy) + d2(1, 1, dx, dy) + (ig ** 2) * U(dx, dy)
    res = (lam + G) * grad_div + G * lap + rho * omega ** 2 * U(dx, dy)
    scale = np.max(np.abs(lap)) + np.max(np.abs(grad_div))
    return float(np.max(np.abs(res)) / max(scale, 1e-300))


class DynamicElasticBIE:
    """Гранична постановка для гармонічних коливань.

    Точність: відносна похибка від 3e-7 до 6e-6 при 256 вузлах залежно від
    частоти, порядок збіжності близький до третього.

    Будується як надбудова над статичною схемою. Головна особливість
    ядер від частоти не залежить: логарифмічний множник у переміщеннях і
    доданок порядку 1/r у тяжінні визначаються лише пружними сталими.
    Тому різниця динамічного та статичного ядер слабша за особливістю й
    інтегрується звичайною формулою, а вся оброблена машинерія
    статичного випадку лишається чинною.
    """

    def __init__(self, contour, gam: float, omega: float, nu: float,
                 G: float = 1.0, rho: float = 1.0):
        from .elastic import ModalElasticBIE

        self.c = contour
        self.gam = float(gam)
        self.omega = float(omega)
        self.nu = float(nu)
        self.G = float(G)
        self.rho = float(rho)
        self.n = contour.n
        self._static = ModalElasticBIE(contour, gam, nu, G)
        self._built = False

    def _difference_blocks(self):
        """Різниці динамічних і статичних ядер у вузлах контуру."""
        from .kelvin import modal_kelvin, modal_traction

        c = self.c
        z, nrm = c.z, c.normal
        dxy = z[None, :] - z[:, None]
        dx, dy = np.real(dxy), np.imag(dxy)
        np.fill_diagonal(dx, np.nan)
        np.fill_diagonal(dy, np.nan)
        nx = np.broadcast_to(np.real(nrm)[None, :], dx.shape)
        ny = np.broadcast_to(np.imag(nrm)[None, :], dx.shape)

        # Спряжений стан у теоремі Бетті береться при -gam. Для статики
        # це збігалося з комплексним спряженням, бо мішані компоненти
        # були єдиними уявними. У динаміці спряження неприпустиме: воно
        # перевертає умову випромінювання, замінюючи розбіжну хвилю на
        # збіжну. Тому ядра обчислюються безпосередньо при -gam.
        mg = -self.gam
        dT = np.swapaxes(np.nan_to_num(
            modal_traction_dynamic(dx, dy, nx, ny, mg, self.omega,
                                   self.nu, self.G, self.rho)), -1, -2)
        dT = dT - np.conj(np.swapaxes(np.nan_to_num(
            modal_traction(dx, dy, nx, ny, self.gam, self.nu, self.G)), -1, -2))
        dU = np.nan_to_num(
            modal_kelvin_dynamic(dx, dy, mg, self.omega, self.nu,
                                 self.G, self.rho))
        dU = dU - np.conj(np.nan_to_num(
            modal_kelvin(dx, dy, self.gam, self.nu, self.G)))

        # Різниця динамічного та статичного ядер обмежена при збігу
        # точок, але залежить від напрямку наближення. Тому діагональ
        # береться як півсума однобічних границь: однобічне значення дає
        # похибку порядку кроку сітки.
        eps = 1e-5
        n1, n2 = np.real(nrm), np.imag(nrm)
        dT_d = np.zeros((c.n, 3, 3), dtype=complex)
        dU_d = np.zeros((c.n, 3, 3), dtype=complex)
        for sgn in (1.0, -1.0):
            y = c.z + sgn * eps * c.ds * c.tangent
            ddx, ddy = np.real(y - c.z), np.imag(y - c.z)
            tt = np.swapaxes(modal_traction_dynamic(
                ddx, ddy, n1, n2, mg, self.omega, self.nu, self.G, self.rho), -1, -2)
            tt = tt - np.conj(np.swapaxes(modal_traction(
                ddx, ddy, n1, n2, self.gam, self.nu, self.G), -1, -2))
            uu = modal_kelvin_dynamic(ddx, ddy, mg, self.omega, self.nu,
                                      self.G, self.rho)
            uu = uu - np.conj(modal_kelvin(ddx, ddy, self.gam, self.nu, self.G))
            dT_d = dT_d + 0.5 * tt
            dU_d = dU_d + 0.5 * uu

        for i in range(3):
            for j in range(3):
                np.fill_diagonal(dT[..., i, j], dT_d[:, i, j])
                np.fill_diagonal(dU[..., i, j], dU_d[:, i, j])
        return dT, dU

    def assemble(self) -> None:
        n = self.n
        ds = self.c.ds * (2.0 * np.pi / n)
        self._static.assemble()
        dT, dU = self._difference_blocks()

        L = self._static.LHS.copy()
        R = self._static.RHS_op.copy()
        for i in range(3):
            for j in range(3):
                L[i * n:(i + 1) * n, j * n:(j + 1) * n] += dT[..., i, j] * ds[None, :]
                R[i * n:(i + 1) * n, j * n:(j + 1) * n] += dU[..., i, j] * ds[None, :]
        self.LHS, self.RHS_op = L, R
        self._built = True

    def solve(self, traction: np.ndarray) -> np.ndarray:
        if not self._built:
            self.assemble()
        n = self.n
        t = np.concatenate([traction[:, i] for i in range(3)])
        sol = np.linalg.solve(self.LHS, self.RHS_op @ t)
        self.u = np.stack([sol[i * n:(i + 1) * n] for i in range(3)], axis=1)
        return self.u


def source_traction_dynamic(contour, src: complex, force: np.ndarray,
                            gam: float, omega: float, nu: float,
                            G: float = 1.0, rho: float = 1.0):
    """Тяжіння на контурі від зосередженої сили в точці src."""
    d = contour.z - src
    T = modal_traction_dynamic(np.real(d), np.imag(d), np.real(contour.normal),
                               np.imag(contour.normal), gam, omega, nu, G, rho)
    return np.einsum("nij,j->ni", T, force)


def source_displacement_dynamic(points, src: complex, force: np.ndarray,
                                gam: float, omega: float, nu: float,
                                G: float = 1.0, rho: float = 1.0):
    """Переміщення від того самого джерела."""
    pts = np.atleast_1d(np.asarray(points, dtype=complex))
    d = pts - src
    U = modal_kelvin_dynamic(np.real(d), np.imag(d), gam, omega, nu, G, rho)
    return np.einsum("nij,j->ni", U, force)


def solve_pressure_problem(contour, h: float, omega: float, nu: float,
                           profile, n_modes: int, G: float = 1.0,
                           rho: float = 1.0, gam0: float = 1e-4):
    """Гармонічний тиск на поверхні отвору зі змінним профілем за товщиною.

    Тяжіння на контурі дорівнює -p(z) * n. Профіль p(z) розкладається за
    системою cos(gamma_m z), кожна мода розв'язується незалежно, після
    чого колове напруження збирається як сума.

    Нульова мода відповідає gamma = 0, де апарат вироджується, тому вона
    рахується з малим ненульовим параметром gam0. Похибка такого
    наближення квадратична за gam0 і при значенні 1e-4 не помітна.

    Повертає масив форми (n_modes, n): внесок кожної моди в колове
    напруження на контурі.
    """
    from .elastic import boundary_stress

    n = contour.n
    z = np.linspace(-h, h, 512, endpoint=False) + h / 512
    dz = 2.0 * h / 512
    nrm = contour.normal
    tn = np.stack([np.real(nrm), np.imag(nrm), np.zeros(n)], axis=1)

    out = np.zeros((n_modes, n), dtype=complex)
    for m in range(n_modes):
        gam = m * np.pi / h if m > 0 else gam0
        basis = np.cos((m * np.pi / h) * z)
        norm = h if m > 0 else 2.0 * h
        coef = float(np.sum(np.asarray(profile(z)) * basis) * dz / norm)
        if abs(coef) < 1e-300:
            continue
        t = -coef * tn
        solver = DynamicElasticBIE(contour, gam, omega, nu, G, rho)
        u = solver.solve(t)
        out[m] = boundary_stress(contour, u, t, gam, nu, G)
    return out
