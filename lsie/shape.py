"""
Скінченновимірний опис форми контуру та перепараметризація.

Два механізми, потрібні для роботи з отворами довільної форми.

1. Подання рядом Фур'є. Контур z(t) = sum_k c_k exp(i k t) з обмеженою
   кількістю гармонік є аналітичною функцією параметра, тому спектральні
   похідні та трапецієподібна квадратура зберігають експоненційну
   точність. Набір коефіцієнтів c_k і є тим кінцевовимірним описом форми,
   який далі стає координатою параметричного простору сховища розв'язків.

   Форми з кутами (прямокутний виріз, суперелінс великого порядку) не
   подаються скінченним рядом точно. Їх наближають зі згладжуванням:
   різке усічення ряду дає осциляції Гіббса, тому застосовується
   експоненційний фільтр, який відповідає скругленню кутів зі скінченним
   радіусом. Це фізично коректно, бо реальні вирізи теж мають скруглення.

2. Перепараметризація за довжиною дуги. Для витягнутих контурів
   рівномірний крок за вихідним параметром згущує вузли біля кінців
   великої півосі та розріджує їх на бічних ділянках. Перехід до
   натурального параметра вирівнює розподіл і помітно покращує
   обумовленість дискретної системи.
"""

from __future__ import annotations

import numpy as np

from .contour import Contour, _spectral_derivative


def fourier_coefficients(z_values: np.ndarray, k_max: int) -> dict[int, complex]:
    """Коефіцієнти Фур'є за значеннями контуру у рівновіддалених вузлах."""
    n = z_values.size
    spec = np.fft.fft(z_values) / n
    freqs = np.fft.fftfreq(n, d=1.0 / n).astype(int)
    return {int(k): complex(spec[i]) for i, k in enumerate(freqs) if abs(k) <= k_max}


def _exp_filter(k: np.ndarray, k_max: int, order: int = 8, eps: float = 1e-14) -> np.ndarray:
    """Експоненційний фільтр, який гасить високі гармоніки плавно."""
    x = np.abs(k) / max(k_max, 1)
    return np.exp(np.log(eps) * np.clip(x, 0.0, 1.0) ** order)


def smooth_shape(
    z_func,
    k_max: int = 24,
    n: int = 512,
    n_samples: int = 4096,
    order: int = 8,
    name: str = "smoothed",
) -> Contour:
    """Аналітичне наближення довільної форми скінченним рядом Фур'є.

    Вихідна форма дискретизується густо, розкладається в ряд, високі
    гармоніки гасяться фільтром, після чого контур задається сумою
    гармонік, що залишилися. Результат є аналітичною функцією параметра.
    """
    t = 2.0 * np.pi * np.arange(n_samples) / n_samples
    z_dense = np.asarray(z_func(t), dtype=complex)

    spec = np.fft.fft(z_dense) / n_samples
    freqs = np.fft.fftfreq(n_samples, d=1.0 / n_samples).astype(int)
    keep = np.abs(freqs) <= k_max
    coeffs = {
        int(k): complex(c * f)
        for k, c, f in zip(freqs[keep], spec[keep], _exp_filter(freqs[keep], k_max, order))
    }
    coeffs = {k: v for k, v in coeffs.items() if abs(v) > 1e-15}

    def f(tt):
        out = np.zeros_like(tt, dtype=complex)
        for k, ck in coeffs.items():
            out = out + ck * np.exp(1j * k * tt)
        return out

    c = Contour(f, n, name, {"k_max": k_max, "order": order, "coeffs": coeffs})
    c._z_func = f
    return c


def _monitor_map(z_func, m: int = 4096, gamma: float = 0.0, beta: float = 1.0):
    """Аналітична функція довжини дуги s(t) та її похідна.

    Інтегрування виконується спектрально: стала складова дає лінійний
    доданок, решта інтегрується поділом коефіцієнтів Фур'є на i*k.
    Це зберігає гладкість, на відміну від кусково-лінійного накопичення.
    """
    t = 2.0 * np.pi * np.arange(m) / m
    z = np.asarray(z_func(t), dtype=complex)
    dz = _spectral_derivative(z)
    ddz = _spectral_derivative(dz)
    speed = np.abs(dz)                               # |dz/dt|
    if gamma != 0.0:
        # Квадрат кривини, а не модуль: кривина на неопуклих контурах
        # змінює знак, і модуль створює злам, який руйнує аналітичність
        # монітора, а разом з нею і спектральну точність.
        curv2 = (np.imag(np.conj(dz) * ddz) / np.abs(dz) ** 3) ** 2
        speed = speed * (1.0 + beta * curv2) ** (gamma / 2.0)

    spec = np.fft.fft(speed) / m
    k = np.fft.fftfreq(m, d=1.0 / m).astype(int)
    mean = float(np.real(spec[k == 0][0]))

    nz = k != 0
    anti = np.zeros_like(spec)
    anti[nz] = spec[nz] / (1j * k[nz])
    anti[k == 0] = -np.sum(anti[nz])                 # щоб s(0) = 0

    def s_of_t(tt):
        tt = np.atleast_1d(np.asarray(tt, dtype=float))
        out = np.zeros_like(tt, dtype=complex)
        for kk, ck in zip(k, anti):
            out = out + ck * np.exp(1j * kk * tt)
        return mean * tt + np.real(out)

    def speed_of_t(tt):
        tt = np.atleast_1d(np.asarray(tt, dtype=float))
        out = np.zeros_like(tt, dtype=complex)
        for kk, ck in zip(k, spec):
            out = out + ck * np.exp(1j * kk * tt)
        return np.real(out)

    total = mean * 2.0 * np.pi
    return s_of_t, speed_of_t, total


def redistribute(contour: Contour, n: int | None = None, gamma: float = 0.0,
                 beta: float = 1.0, newton_iters: int = 60) -> Contour:
    """Перепараметризація контуру за довжиною дуги.

    Будує монотонну заміну t = t(u), за якої вузли розподілені рівномірно
    за довжиною дуги. Функція довжини дуги обчислюється спектрально,
    обернення виконується методом Ньютона до машинної точності, тому
    заміна лишається аналітичною і спектральна точність зберігається.
    """
    n = n or contour.n
    s_of_t, speed_of_t, total = _monitor_map(contour._z_func, gamma=gamma, beta=beta)

    def t_of_u(u):
        u = np.atleast_1d(np.asarray(u, dtype=float))
        target = total * u / (2.0 * np.pi)
        t = u.copy()
        for _ in range(newton_iters):
            f = s_of_t(t) - target
            df = speed_of_t(t)
            step = f / np.where(np.abs(df) > 1e-300, df, 1e-300)
            t = t - step
            if np.max(np.abs(step)) < 1e-14:
                break
        return t

    def f(u):
        return np.asarray(contour._z_func(t_of_u(u)), dtype=complex)

    c = Contour(f, n, contour.name + "_rd", dict(contour.params))
    c._z_func = f
    return c


def uniformity(contour: Contour) -> float:
    """Відношення найбільшого кроку за довжиною дуги до найменшого.

    Одиниця означає ідеально рівномірний розподіл вузлів.
    """
    d = np.abs(np.roll(contour.z, -1) - contour.z)
    return float(d.max() / d.min())


def equalize_arclength(contour: Contour, n: int | None = None, **kw) -> Contour:
    """Рівномірний розподіл за довжиною дуги (частковий випадок gamma = 0)."""
    return redistribute(contour, n=n, gamma=0.0, **kw)
