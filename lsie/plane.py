"""
Плоска задача теорії пружності для нескінченної області з отвором.

Це базовий блок обчислювального ядра: у розкладі за координатою товщини
йому відповідає нульовий член ряду. Задача зводиться до сингулярного
інтегрального рівняння на контурі отвору відносно комплексної щільності.

Подання Мусхелішвілі:
    sigma_xx + sigma_yy = 4 Re phi'(z)
    sigma_yy - sigma_xx + 2i sigma_xy = 2 [ conj(z) phi''(z) + psi'(z) ]

Умова відсутності навантаження на контурі:
    phi(t) + t conj(phi'(t)) + conj(psi(t)) = 0.

Збурені потенціали подаються інтегралами типу Коші зі щільністю omega:

    phi0(z) = (1/2 pi i) int_L omega(tau) dtau / (tau - z)
    psi0(z) = (1/2 pi i) int_L [ conj(omega) dtau / (tau - z)
                                 - conj(tau) omega dtau / (tau - z)^2 ]

Похідні зводяться до інтегралів Коші інтегруванням частинами, граничні
значення з боку матеріалу обчислюються за формулами Сохоцького -- Племеля.

Форму подання перевірено на чотирьох задачах з відомим розв'язком
(одновісний розтяг уздовж кожної з осей, двовісний розтяг, чистий зсув).
Варіант з conj(dtau) замість dtau у першому доданку psi0 не породжує
члена порядку 1/z і відтворює лише окремі випадки навантаження.

Матриця системи має двовимірне ядро: додавання комплексної сталої до
omega не змінює напружень. Це не заважає розв'язанню за методом
найменших квадратів, який обирає розв'язок мінімальної норми.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contour import Contour
from .contour import _spectral_derivative as _spectral_derivative_vec
from .quadrature import cauchy_pv_matrix, cauchy_off


def _spectral_diff_matrix(n: int) -> np.ndarray:
    """Матриця спектрального диференціювання за параметром.

    Потрібна лише для перевірок: у формуванні матриці системи
    використовується безматричне застосування через ШПФ.
    """
    k = np.fft.fftfreq(n, d=1.0 / n)
    eye = np.eye(n)
    return np.fft.ifft(1j * k[:, None] * np.fft.fft(eye, axis=0), axis=0)


def _mul_right_diff(X: np.ndarray) -> np.ndarray:
    """Добуток X @ Ds без побудови щільної матриці Ds.

    Множення справа на оператор диференціювання зводиться до дії
    спряженого оператора на рядки, а вона виконується через ШПФ.
    Складність падає з O(N^3) до O(N^2 log N), і саме цей крок робить
    вартість формування матриці квадратичною, як передбачає модель.
    """
    n = X.shape[1]
    k = np.fft.fftfreq(n, d=1.0 / n)
    return np.fft.fft(1j * k[None, :] * np.fft.ifft(X, axis=1), axis=1)


@dataclass
class RemoteField:
    """Однорідне поле на нескінченності.

    sigma1, sigma2 -- головні напруження, angle -- кут першого головного
    напрямку відносно осі x.
    """

    sigma1: float = 1.0
    sigma2: float = 0.0
    angle: float = 0.0

    @property
    def gamma(self) -> complex:
        return (self.sigma1 + self.sigma2) / 4.0

    @property
    def gamma_prime(self) -> complex:
        return -(self.sigma1 - self.sigma2) * np.exp(-2j * self.angle) / 2.0


class PlaneHoleSolver:
    """Розв'язувач задачі про отвір довільної форми в нескінченній пластині."""

    def __init__(self, contour: Contour, field: RemoteField):
        self.c = contour
        self.field = field
        self.n = contour.n
        self._built = False

    # --- формування -----------------------------------------------------------

    def assemble(self) -> None:
        """Формування матриці системи. Найдорожча фаза за (1.23)."""
        c = self.c
        n = self.n
        z, dz = c.z, c.dz

        C = cauchy_pv_matrix(c)
        K = -0.5 * np.eye(n) + C / (2j * np.pi)      # граничне значення ззовні

        A1 = K
        A2 = _mul_right_diff(K * (1.0 / dz)[None, :])   # K @ diag(1/z') @ Ds
        A3 = K
        A4 = A2 * np.conj(z)[None, :]                   # A2 @ diag(conj z)

        self.P = A1 + np.conj(A3)
        self.Q = np.diag(z) @ np.conj(A2) - np.conj(A4)

        g, gp = self.field.gamma, self.field.gamma_prime
        self.rhs = -((g + np.conj(g)) * z + np.conj(gp) * np.conj(z))

        self._dz = dz
        self._K = K
        self._built = True

    def _real_system(self) -> tuple[np.ndarray, np.ndarray]:
        """Дійсна форма системи P w + Q conj(w) = rhs розмірності 2n."""
        P, Q = self.P, self.Q
        n = self.n
        M = np.empty((2 * n, 2 * n))
        M[:n, :n] = P.real + Q.real
        M[:n, n:] = -P.imag + Q.imag
        M[n:, :n] = P.imag + Q.imag
        M[n:, n:] = P.real - Q.real
        b = np.concatenate([self.rhs.real, self.rhs.imag])
        return M, b

    # --- розв'язання ----------------------------------------------------------

    def solve(self, method: str = "qr", rcond: float | None = None) -> np.ndarray:
        """Розв'язання дискретної системи.

        Матриця має двовимірне ядро, тому потрібен розв'язувач, стійкий до
        виродження. Доступні варіанти:

        "svd" -- розклад за сингулярними числами, найнадійніший і
                 найдорожчий, вартість приблизно на порядок вища за LU;
        "qr"  -- QR-розклад з вибором стовпців, той самий порядок
                 складності, що й LU, з помірним множником;
        "pin" -- ядро закріплюється двома додатковими умовами на середнє
                 значення щільності, після чого система стає невиродженою
                 і розв'язується LU-розкладом.
        """
        if not self._built:
            self.assemble()
        M, b = self._real_system()
        n = self.n

        if method == "svd":
            sol, *_ = np.linalg.lstsq(M, b, rcond=rcond)
        elif method == "qr":
            import scipy.linalg as sla

            sol = sla.lstsq(M, b, lapack_driver="gelsy")[0]
        elif method == "pin":
            row = np.zeros((2, 2 * n))
            row[0, :n] = 1.0 / n
            row[1, n:] = 1.0 / n
            A = np.vstack([M, row])
            rhs = np.concatenate([b, [0.0, 0.0]])
            sol = np.linalg.solve(A.T @ A, A.T @ rhs)
        else:
            raise ValueError("невідомий метод: " + method)

        self.omega = sol[:n] + 1j * sol[n:]
        return self.omega

    # --- поля -----------------------------------------------------------------

    def phi_prime_boundary(self) -> np.ndarray:
        """Похідна першого потенціалу на контурі з боку матеріалу."""
        dw = _spectral_derivative_vec(self.omega) / self._dz
        return self.field.gamma + self._K @ dw

    def hoop_stress(self) -> np.ndarray:
        """Колове напруження на вільному від навантаження контурі.

        Оскільки нормальна й дотична компоненти на контурі дорівнюють нулю,
        сума головних напружень зводиться до колового.
        """
        return 4.0 * np.real(self.phi_prime_boundary())

    def stress_concentration(self) -> float:
        """Коефіцієнт концентрації відносно першого головного напруження."""
        ref = self.field.sigma1 if self.field.sigma1 != 0 else 1.0
        return float(np.max(np.abs(self.hoop_stress())) / abs(ref))

    def condition(self) -> float:
        """Число обумовленості дійсної форми системи."""
        M, _ = self._real_system()
        return float(np.linalg.cond(M))

    def reliability(self) -> dict:
        """Діагностика достовірності розв'язку.

        Мала нев'язка сама собою нічого не гарантує: сильно осцилююча
        щільність може задовольняти крайову умову у вузлах колокації й
        давати безглузді напруження, бо ті обчислюються через похідну
        щільності. Тому перевіряється ще й гладкість omega у спектрі.
        """
        spec = np.abs(np.fft.fft(self.omega))
        half = self.n // 2
        tail = float(spec[half - self.n // 8:half + self.n // 8].max())
        head = float(spec.max())
        ratio = tail / max(head, 1e-300)
        return {
            "residual": self.residual(),
            "cond": self.condition(),
            "spectral_tail": ratio,
            "trustworthy": bool(self.residual() < 1e-8 and ratio < 1e-4),
        }

    def residual(self) -> float:
        """Нев'язка крайової умови у вузлах колокації."""
        b = self.P @ self.omega + self.Q @ np.conj(self.omega) - self.rhs
        return float(np.max(np.abs(b)) / max(np.max(np.abs(self.rhs)), 1e-30))
