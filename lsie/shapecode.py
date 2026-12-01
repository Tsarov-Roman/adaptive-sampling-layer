"""
Канонізація форми контуру.

Форма отвору описується скінченним набором коефіцієнтів Фур'є:

    z(t) = sum_k c_k exp(i k t).

Як опис форми цього достатньо, але як координати параметричного
простору сирі коефіцієнти непридатні: одна й та сама фізична форма має
нескінченно багато різних наборів. Поворот, зсув та зміна масштабу
змінюють усі коефіцієнти, тоді як напружений стан у безрозмірних
величинах лишається тим самим. Сховище зберігало б такі записи як різні
точки простору, а інтерполяція між ними давала б безглуздий результат.

Канонізація усуває цю неоднозначність, приводячи форму до стандартного
вигляду:

    зсув     -- центроїд переноситься в початок координат, звідки c_0 = 0;
    масштаб  -- модуль коефіцієнта при першій гармоніці робиться
                одиничним;
    поворот  -- фаза цього ж коефіцієнта обнуляється, тобто головна вісь
                орієнтується вздовж горизонталі;
    напрямок -- обхід приводиться до руху проти годинникової стрілки.

Після цього залишаються лише справжні ступені свободи форми, і саме
вони стають координатами простору.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .contour import Contour


def coefficients(contour: Contour, k_max: int = 24) -> dict[int, complex]:
    """Коефіцієнти Фур'є контуру за значеннями у вузлах."""
    n = contour.n
    spec = np.fft.fft(contour.z) / n
    freqs = np.fft.fftfreq(n, d=1.0 / n).astype(int)
    return {int(k): complex(spec[i])
            for i, k in enumerate(freqs) if abs(k) <= k_max}


@dataclass
class ShapeCode:
    """Канонічний опис форми.

    Поля `scale`, `shift` та `angle` зберігають перетворення, яким форму
    приведено до канонічного вигляду. Вони не є координатами простору,
    але потрібні, щоб відновити вихідну геометрію.
    """

    coeffs: dict[int, complex] = field(default_factory=dict)
    scale: float = 1.0
    shift: complex = 0j
    angle: float = 0.0
    reversed_: bool = False

    def vector(self, k_max: int = 8) -> np.ndarray:
        """Координати форми у параметричному просторі.

        Нульова та перша гармоніки виключені: після канонізації вони
        дорівнюють нулю та одиниці й інформації не несуть. Решта
        подається дійсною та уявною частинами.
        """
        out = []
        for k in range(-k_max, k_max + 1):
            if k in (0, 1):
                continue
            c = self.coeffs.get(k, 0j)
            out.extend((c.real, c.imag))
        return np.array(out)

    def rebuild(self, n: int = 256) -> Contour:
        """Контур за канонічними коефіцієнтами."""
        def f(t):
            out = np.zeros_like(t, dtype=complex)
            for k, c in self.coeffs.items():
                out = out + c * np.exp(1j * k * t)
            return out

        c = Contour(f, n, "canonical", {"coeffs": dict(self.coeffs)})
        c._z_func = f
        return c


def canonicalise(contour: Contour, k_max: int = 24) -> ShapeCode:
    """Приведення форми до канонічного вигляду.

    Вільних параметрів два, а не один. Поворот форми на кут phi множить
    усі коефіцієнти на exp(i*phi). Зсув параметра обходу на alpha множить
    коефіцієнт з номером k на exp(i*k*alpha). Разом

        c_k -> c_k * exp(i*(phi + k*alpha)).

    Обидва перетворення не змінюють ані форми, ані напруженого стану в
    безрозмірних величинах, тому канонізація має усунути обидва. Двох
    параметрів вистачає, щоб зробити дійсними додатними два коефіцієнти:
    перший та найбільший з решти. Фіксація лише одного з них лишає
    поворот неусуненим.
    """
    raw = coefficients(contour, k_max)

    reversed_ = contour.area < 0
    if reversed_:
        raw = {-k: np.conj(v) for k, v in raw.items()}

    shift = raw.get(0, 0j)
    raw = {k: v for k, v in raw.items() if k != 0}

    c1 = raw.get(1, 0j)
    if abs(c1) < 1e-14:
        raise ValueError("вироджена форма: перша гармоніка дорівнює нулю")
    scale = abs(c1)

    # опорний коефіцієнт для усунення другого ступеня свободи
    others = [(abs(v), k) for k, v in raw.items() if k != 1]
    mag, m = max(others) if others else (0.0, None)

    if m is None or mag < 1e-10 * scale:
        # осесиметрична форма: поворот є справжньою симетрією
        alpha = 0.0
        phi = -float(np.angle(c1))
    else:
        a1 = float(np.angle(c1))
        am = float(np.angle(raw[m]))
        alpha = (a1 - am) / (m - 1)
        phi = -a1 - alpha

    coeffs = {}
    for k, v in raw.items():
        coeffs[k] = v / scale * np.exp(1j * (phi + k * alpha))

    small = {k: v for k, v in coeffs.items() if abs(v) > 1e-13}
    return ShapeCode(coeffs=small, scale=scale, shift=shift,
                     angle=-phi, reversed_=reversed_)


def shape_distance(a: ShapeCode, b: ShapeCode, k_max: int = 8) -> float:
    """Відстань між формами у параметричному просторі."""
    return float(np.linalg.norm(a.vector(k_max) - b.vector(k_max)))
