"""
СТАН: працює. Відносна похибка проти опублікованого розв\u2019язку методом
рядів становить 1e-9 при 128 вузлах, проти штучно побудованого розв\u2019язку
внутрішнім джерелом від 1e-8 до 2e-7 залежно від параметра моди.

Оператор U перевірено незалежною адаптивною квадратурою: розбіжність
8.6e-12, тобто він точний. Уся залишкова похибка припадає на оператор T.

ЩО ВИПРАВЛЕНО

Двічі повторилася та сама помилка: занулення діагоналі логарифмічного
коефіцієнта. Ця величина скінченна й ненульова, бо при збігу точок
I0 прямує до одиниці, а доданок з добутком координат зникає. Занулення
втрачало діагональний внесок квадратури Кресса. Виправлення в ядрі U
дало покращення втричі, в різниці ядер тяжіння ще всемеро. Разом
похибка впала з 2e-2 до 6e-4.

Діагоналі різниці ядер тяжіння обчислюються як границя вздовж дотичної,
бо аналітичний вираз для них громіздкий.

ДЕ САМЕ ЗАЛИШКОВА ПОХИБКА (встановлено виміром)

Похибка при параметрі моди 1e-3, коли задача практично плоска, лишається
першого порядку і майже не відрізняється від похибки при параметрі 1.
Отже вся залишкова похибка припадає на плоску складову ядра тяжіння, яку
обробляє тотожність від руху як жорсткого цілого, а не на модальну
поправку.

Спроба виділити складову порядку 1/r окремо не вдалася. Причина:
розклад U = A ln r + S дає обмежену гладку частину S, але похідна S теж
має порядок 1/r, бо S містить доданки виду x_a x_b / r^2, обмежені, але
негладкі. Тому вся особливість не зводиться до доданка A x_b / r^2.

НЕВДАЛА СПРОБА: ЗСУНУТА КОЛОКАЦІЯ

Перевірено ідею розмістити точки колокації посередині між вузлами
інтегрування, щоб особливість не потрапляла у вузол. Для скалярного
випадку такий прийом працює й дає спектральну точність. Тут він зламав
розв'язувач: похибка зросла до одиниць. Матриця спектрального зсуву
перевірена окремо й точна до 2e-15, отже причина не в ній. Найімовірніше
потребують перегляду ваги Кресса для зсунутих точок або співвідношення
стрибка, яке при зсуві може відрізнятися від половини. Спроба відкочена,
код повернуто до робочого стану.

ПРАВИЛЬНИЙ ШЛЯХ

Плоску складову треба обробляти комплекснозмінним апаратом, який уже
реалізований у модулі plane і дає там точність 1e-12. Там особливість
ядра Коші виділяється тотожністю PV int dtau/(tau - t) = i pi, а
діагональ виявляється похідною щільності за параметром. Перенесення
вимагає подання оператора у вигляді P u + Q conj(u) з розв'язанням
дійсної системи подвоєної розмірності, як це зроблено в plane.

ЯК ДОСЯГНУТО ТОЧНОСТІ

Дві зміни, кожна дала два порядки.

Перша. Після віднімання щільності підінтегральна функція має скінченну
границю, пропорційну похідній переміщень уздовж контуру, бо особливість
порядку 1/r множиться на різницю, пропорційну відстані. Замість цієї
границі стояла стала з тотожності від руху як жорсткого цілого. Така
заміна зберігає точність лише на сталих полях і дає перший порядок на
змінних. Правильна діагональ є оператором диференціювання.

Друга. Похибка після цього вийшла на сталу підлогу, строго пропорційну
параметру, яким наближається граничний випадок: значенню 1e-2 відповідає
похибка 2.5e-2, значенню 1e-6 похибка 2.5e-6. Тотожність від руху як
жорсткого цілого чинна лише для точно нульового параметра. Зменшення до
1e-9 знімає обмеження.

ЩО ЛИШАЄТЬСЯ

Збіжність перша, похибка спадає рівно вдвічі при подвоєнні кількості
вузлів. Ймовірна причина: складова ядра тяжіння порядку 1/r
антисиметрична за індексами й потребує обробки головного значення, а
тотожність від руху як жорсткого цілого забезпечує точність лише на
сталих полях. Потрібна квадратура для ядра Коші, а не поправка на
діагональ. У модулі quadrature вона вже є для скалярного випадку й дає
машинну точність; перенесення на векторний випадок є визначеною роботою.

Екстраполяція Ричардсона (функція solve_extrapolated) знижує похибку до
1e-4, але далі не працює: результат виходить на сталу підлогу, незалежну
ні від кількості рівнів, ні від базової сітки. Перевірено, що це не
вплив параметра наближення граничного випадку: зміна gam_ref від 1e-3 до
1e-7 похибки не змінює.

ПРИЧИНА ВСТАНОВЛЕНА

Нев'язка тотожності пропорційна добутку кроку на дотичну похідну
розв'язку. Відношення нев'язки до h*du/ds стале за кількістю вузлів:
-0.0049 і 0.0036 для перших двох компонент при n = 256 і n = 512, з
розкидом уздовж контуру, що відповідає залежності коефіцієнта від
напрямку нормалі.

Це саме той доданок, який у скалярній квадратурі Коші стоїть на
діагоналі. Там (див. quadrature.cauchy_pv) головне значення обчислюється
як

    h * [ sum_{k != j} (g_k - g_j) z'_k / (z_k - z_j) + (dg/ds)_j ] + i pi g_j,

і саме похідна щільності в точці колокації дає точність. Підхід через
тотожність від руху як жорсткого цілого відтворює перший доданок і
сталу, але похідний доданок втрачає, звідки перший порядок.

ЯК ЦЕ ВИПРАВИТИ

Скласти ядро з трьох частин за лінійністю виразу тяжіння:

    T = ln(r) * T(A, dA) + T(0, A x_b / r^2) + T(S, dS),

де A є коефіцієнтом при ln(r) у ядрі U, S гладкою частиною. Середній
доданок і є складовою порядку 1/r. Він зводиться до комплексного ядра
Коші через тотожності x1/r^2 = Re(1/zeta), x2/r^2 = -Im(1/zeta), після
чого застосовується наявна квадратура з модуля quadrature. Оскільки в
розкладі з'являється спряження щільності, система стає дійсно-лінійною і
розв'язується у подвоєній розмірності.

ПЕРЕВІРЕНО І ВИКЛЮЧЕНО ЯК ПРИЧИНА ПЕРШОГО ПОРЯДКУ

Логарифмічна складова різниці ядер T(gam) - T(0): виділена аналітично,
похідні коефіцієнта звірені зі скінченними різницями до 5e-11, обробка
квадратурою Кресса впроваджена. Впливу на точність не дала, отже
складова мала. Причина в тому, що в різниці скорочується не логарифм, а
складова порядку 1/r, і саме вона домінує в самому ядрі.

Тотожність від руху як жорсткого цілого: виміряні суми рядків ядра
тяжіння при малому параметрі дають -0.499 для всіх трьох компонент, тож
стала -1/2 підтверджена прямим виміром.

ЛИШИЛОСЯ ПЕРЕВІРИТИ

Оператор U поблизу діагоналі. Порівняння з еталоном, обчисленим у точці
на відстані d від контуру, дає розбіжність близько 3 відсотків, що
збігається за порядком із загальною похибкою. Але сам еталон при малих d
теж втрачає точність, бо трапецієподібна формула для майже сингулярного
ядра непридатна, тож висновок не остаточний. Потрібен незалежний еталон,
наприклад градуйована квадратура біля особливості.

Пряма гранична інтегральна постановка модальної задачі пружності.

Невідомими є переміщення на контурі, а не щільність потенціалу. Тотожність
Соміліани для точки на гладкій межі дає

    (1/2) u_i(x) + PV int_L T_ij(x,y) u_j(y) ds(y) = int_L U_ij(x,y) t_j(y) ds(y),

де U є модальним фундаментальним розв'язком, а T ядром тяжіння з
нормаллю в точці інтегрування y. Саме розташування нормалі в точці y і
робить постановку придатною: до такого ядра застосовна тотожність, що
випливає з руху як жорсткого цілого.

Обробка особливостей.

Ядро T має особливість порядку 1/r. Виділяється граничний випадок при
нульовому параметрі, для якого стале переміщення є розв'язком з нульовим
тяжінням, звідки

    int_L T0_ij ds = -delta_ij / 2.

Ця тотожність визначає діагональ дискретного оператора. Різниця
T(gam) - T0 обмежена й інтегрується трапецієподібною формулою.

ЩО ПЕРЕВІРЕНО І ПРАЦЮЄ

Виділення логарифма в ядрі U правильне: різниця U - A*ln(r) прямує до
скінченних границь, які збігаються з аналітично передбаченими до шостого
знака, включно з залежністю від напрямку.

Діагональ ядра U виправлена: границя доданка x_a x_b / r^2 дорівнює
добутку компонент одиничної дотичної, а не сталій величині.

ЩО ПЕРЕВІРЕНО І НЕ ПОЯСНЮЄ ПОМИЛКУ

Перебрано шістнадцять комбінацій домовленостей: напрямок нормалі,
транспонування ядра тяжіння, знак сталої в тотожності від руху як
жорсткого цілого, знак стрибка. Найкращий результат дає розбіжність
21 відсоток, решта гірші. Отже причина не в знаках.

Ядра перевірені незалежно: фундаментальний розв'язок задовольняє
рівняння Ламе з порядком збіжності два, похідні звірені зі скінченними
різницями до 1e-10, ядро тяжіння нормоване правильно за граничним
переходом.

ЙМОВІРНІ ПРИЧИНИ, ЯКІ ЛИШИЛИСЯ

Тотожність Соміліани для модальної задачі може містити додатковий член.
Виділений об'єм обмежений не лише бічною поверхнею, а й торцями, і
внесок торцевих площадок у контурний інтеграл не входить. Раніше цей
самий ефект уже проявився при перевірці балансу сил: інтеграл тяжіння по
контуру давав -0.88 замість -1, і різниця зникала лише при нульовому
параметрі. Якщо так, потрібен або площинний інтеграл по перерізу, або
інша форма тотожності.

Друга можливість: невірне співвіднесення індексів у ядрі тяжіння між
напрямком сили та компонентою тяжіння при переході до тотожності.

Ядро U має логарифмічну особливість. Коефіцієнт при ln(r) виділяється
аналітично з розкладів

    K0(a) = -I0(a) ln(a/2) + s0(a),
    K1(a) = 1/a + I1(a) ln(a/2) + s1(a),

після чого логарифмічна частина інтегрується квадратурою Кресса. Для
великого аргументу виділення гаситься гладким зрізанням, бо I0 зростає
експоненційно, а K0 згасає.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ive, kn

from .contour import Contour
from .kelvin import modal_kelvin, modal_traction
from .modal import log_weights, _cutoff

_GAM_REF = 1e-9    # параметр, яким наближається граничний випадок

# Похибка схеми строго пропорційна цьому параметру, бо тотожність від
# руху як жорсткого цілого чинна лише для нульового значення. Значення
# 1e-9 обрано як компроміс: менші дають втрату значущих розрядів при
# обчисленні різниці ядер, більші обмежують точність.


def _log_weights_rows(n: int, lo: int, hi: int) -> np.ndarray:
    """Ваги Кресса лише для заданого діапазону рядків."""
    N = n // 2
    i = np.arange(lo, hi)
    j = np.arange(n)
    d = 2.0 * np.pi * (i[:, None] - j[None, :]) / n
    m = np.arange(1, N)
    row = -(2.0 * np.pi / N) * (np.cos(np.outer(np.arange(n) * 2.0 * np.pi / n, m)) / m).sum(axis=1)
    row -= (np.pi / N ** 2) * np.cos(N * (np.arange(n) * 2.0 * np.pi / n))
    return row[(i[:, None] - j[None, :]) % n]


def _diff_matrix(n: int) -> np.ndarray:
    """Матриця спектрального диференціювання за параметром."""
    k = np.fft.fftfreq(n, d=1.0 / n)
    return np.real(np.fft.ifft(1j * k[:, None] * np.fft.fft(np.eye(n), axis=0), axis=0))


def _pairs(contour: Contour):
    """Різниці координат і відстані для всіх пар вузлів."""
    z = contour.z
    dxy = z[None, :] - z[:, None]          # y - x
    dx, dy = np.real(dxy), np.imag(dxy)
    r = np.abs(dxy)
    np.fill_diagonal(r, 1.0)
    np.fill_diagonal(dx, np.nan)
    np.fill_diagonal(dy, np.nan)
    return dx, dy, r


def _log_coefficients(dx, dy, r, gam: float, nu: float, G: float) -> np.ndarray:
    """Коефіцієнт при ln(r) у розкладі ядра U, форма (..., 3, 3)."""
    x = gam * r
    cut = _cutoff(x)
    expo = np.exp(np.clip(x, 0.0, 700.0))
    I0 = ive(0, x) * expo * cut
    I1 = ive(1, x) * expo * cut
    C = 1.0 / (4.0 * np.pi * (1.0 - nu) * 2.0 * G)

    shape = r.shape
    A = np.zeros(shape + (3, 3), dtype=complex)
    xs = [dx, dy]
    for i in range(2):
        for j in range(2):
            d = 1.0 if i == j else 0.0
            A[..., i, j] = -(3.0 - 4.0 * nu) * d * I0 + gam * xs[i] * xs[j] * I1 / r
    for i in range(2):
        val = 1j * gam * xs[i] * I0
        A[..., i, 2] = val
        A[..., 2, i] = val
    A[..., 2, 2] = -4.0 * (1.0 - nu) * I0 - gam * r * I1
    return A * C


def _log_coeff_grad(dx, dy, r, gam: float, nu: float, G: float) -> np.ndarray:
    """Похідні коефіцієнта при ln(r) за x1 і x2, форма (..., 2, 3, 3).

    Похідні модифікованих функцій Бесселя першого роду:
    I0' = I1,  I1' = I0 - I1/a, звідки d(gam r I1)/dx_b = gam^2 x_b I0.
    """
    x = gam * r
    cut = _cutoff(x)
    expo = np.exp(np.clip(x, 0.0, 700.0))
    I0 = ive(0, x) * expo * cut
    I1 = ive(1, x) * expo * cut
    C = 1.0 / (4.0 * np.pi * (1.0 - nu) * 2.0 * G)

    xs = [dx, dy]
    dI1_over_r = gam * I0 / r ** 2 - 2.0 * I1 / r ** 3
    shape = r.shape
    dA = np.zeros(shape + (2, 3, 3), dtype=complex)
    for b in range(2):
        xb = xs[b]
        for i in range(2):
            for j in range(2):
                d_ij = 1.0 if i == j else 0.0
                d_ib = 1.0 if i == b else 0.0
                d_jb = 1.0 if j == b else 0.0
                dA[..., b, i, j] = (
                    -(3.0 - 4.0 * nu) * d_ij * gam * I1 * xb / r
                    + gam * ((d_ib * xs[j] + d_jb * xs[i]) * I1 / r
                             + xs[i] * xs[j] * xb * dI1_over_r)
                )
        for i in range(2):
            d_ib = 1.0 if i == b else 0.0
            val = 1j * gam * (d_ib * I0 + xs[i] * gam * I1 * xb / r)
            dA[..., b, i, 2] = val
            dA[..., b, 2, i] = val
        dA[..., b, 2, 2] = (-4.0 * (1.0 - nu) * gam * I1 * xb / r
                            - gam ** 2 * xb * I0)
    return dA * C


def _traction_from(Uv, dUv, nx, ny, gam: float, nu: float, G: float) -> np.ndarray:
    """Складання ядра тяжіння з довільної пари (поле, його похідні).

    Використовується тричі: для самого ядра, для його логарифмічного
    коефіцієнта та для складової порядку 1/r.
    """
    lam = 2.0 * G * nu / (1.0 - 2.0 * nu)
    ig = 1j * gam
    div = dUv[..., 0, 0, :] + dUv[..., 1, 1, :] + ig * Uv[..., 2, :]
    shape = Uv.shape[:-2]
    nrm = [nx, ny]
    T = np.zeros(shape + (3, 3), dtype=complex)
    for j in range(3):
        eps = np.zeros(shape + (3, 3), dtype=complex)
        for i in range(2):
            for k in range(2):
                eps[..., i, k] = 0.5 * (dUv[..., i, k, j] + dUv[..., k, i, j])
        for aa in range(2):
            val = 0.5 * (dUv[..., aa, 2, j] + ig * Uv[..., aa, j])
            eps[..., aa, 2] = val
            eps[..., 2, aa] = val
        eps[..., 2, 2] = ig * Uv[..., 2, j]
        for i in range(3):
            acc = 0.0
            for k in range(2):
                d_ik = 1.0 if i == k else 0.0
                acc = acc + (lam * d_ik * div[..., j] + 2.0 * G * eps[..., i, k]) * nrm[k]
            T[..., i, j] = acc
    return T


def _cauchy_part(dx, dy, r, nx, ny, nu: float, G: float) -> np.ndarray:
    """Складова ядра тяжіння порядку 1/r.

    Розклад U = A ln r + S дає для похідних доданок A x_b / r^2, який і
    породжує особливість порядку 1/r. У головному порядку коефіцієнт A
    прямує до сталої, тому ця складова від параметра моди не залежить і
    збігається з відповідною частиною плоского ядра.
    """
    C = 1.0 / (4.0 * np.pi * (1.0 - nu) * 2.0 * G)
    a = -C * (3.0 - 4.0 * nu)
    b = -C * 4.0 * (1.0 - nu)

    A0 = np.zeros((3, 3))
    A0[0, 0] = A0[1, 1] = a
    A0[2, 2] = b

    xs = [dx, dy]
    shape = np.broadcast(dx, dy).shape
    Uz = np.zeros(shape + (3, 3), dtype=complex)
    dU = np.zeros(shape + (2, 3, 3), dtype=complex)
    for bidx in range(2):
        for i in range(3):
            for j in range(3):
                if A0[i, j] != 0.0:
                    dU[..., bidx, i, j] = A0[i, j] * xs[bidx] / r ** 2
    return _traction_from(Uz, dU, nx, ny, 0.0, nu, G)


class ModalElasticBIE:
    """Пряма гранична постановка для однієї моди."""

    def __init__(self, contour: Contour, gam: float, nu: float, G: float = 1.0):
        self.c = contour
        self.gam = float(gam)
        self.nu = float(nu)
        self.G = float(G)
        self.n = contour.n
        self._built = False

    # --- оператори ------------------------------------------------------------

    def _auto_chunk(self, budget_mb: float = 60.0) -> int:
        """Розмір блока рядків за заданим бюджетом пам'яті.

        На один рядок блока припадає близько n * 18 комплексних чисел у
        кожному з приблизно шести проміжних масивів, тобто 1728 * n
        байтів. Звідси кількість рядків, що вкладається у бюджет.
        """
        per_row = 1728.0 * self.n
        k = int(budget_mb * 1e6 / max(per_row, 1.0))
        return max(8, min(self.n, k))

    def _T_operator(self, chunk: int | None = None) -> np.ndarray:
        """Дискретний оператор -(1/2)I + PV int T, форма (3n, 3n).

        Формування виконується блоками рядків. Проміжні масиви ядер
        мають форму (рядки, стовпці, 2, 3, 3), тобто на кожен елемент
        припадає вісімнадцять комплексних чисел. При повній матриці це
        дає близько 288 n^2 байтів на один такий масив, а їх у схемі
        кілька, тому за кількох сотень вузлів і кількох процесів пам'ять
        вичерпується. Обробка блоками зменшує пік до розміру блока,
        лишаючи незмінним лише сам результат.
        """
        c = self.c
        n = self.n
        if chunk is None:
            chunk = self._auto_chunk()
        ds = c.ds * (2.0 * np.pi / n)
        ds_raw = c.ds
        h_par = 2.0 * np.pi / n
        nx_col = np.real(c.normal)[None, :]
        ny_col = np.imag(c.normal)[None, :]
        z = c.z
        t_par = c.t

        Ld_diag, Ds_diag = self._difference_diagonals()
        S = self._cauchy_limit()
        idx = np.arange(n)

        A = np.zeros((n, n, 3, 3), dtype=complex)
        row_sum0 = np.zeros((n, 3, 3), dtype=complex)

        for lo in range(0, n, chunk):
            hi = min(lo + chunk, n)
            rows = np.arange(lo, hi)
            dxy = z[None, :] - z[rows, None]
            dx, dy = np.real(dxy), np.imag(dxy)
            r = np.abs(dxy)
            r[rows - lo, rows] = 1.0
            dx[rows - lo, rows] = 0.0
            dy[rows - lo, rows] = 0.0

            nxb = np.broadcast_to(nx_col, dx.shape)
            nyb = np.broadcast_to(ny_col, dx.shape)

            T0 = np.conj(np.swapaxes(np.nan_to_num(
                modal_traction(dx, dy, nxb, nyb, _GAM_REF, self.nu, self.G)), -1, -2))
            Tg = np.conj(np.swapaxes(np.nan_to_num(
                modal_traction(dx, dy, nxb, nyb, self.gam, self.nu, self.G)), -1, -2))

            Ag = _log_coefficients(dx, dy, r, self.gam, self.nu, self.G)
            dAg = _log_coeff_grad(dx, dy, r, self.gam, self.nu, self.G)
            Lg = _traction_from(Ag, dAg, nxb, nyb, self.gam, self.nu, self.G)
            del Ag, dAg
            A0c = _log_coefficients(dx, dy, r, _GAM_REF, self.nu, self.G)
            dA0c = _log_coeff_grad(dx, dy, r, _GAM_REF, self.nu, self.G)
            L0 = _traction_from(A0c, dA0c, nxb, nyb, _GAM_REF, self.nu, self.G)
            del A0c, dA0c
            Ldiff = np.conj(np.swapaxes(Lg - L0, -1, -2))
            del Lg, L0

            dpar = t_par[None, :] - t_par[rows, None]
            chord = np.abs(2.0 * np.sin(dpar / 2.0))
            rho = np.where(chord > 1e-14, r / np.where(chord > 1e-14, chord, 1.0), 0.0)
            rho[rows - lo, rows] = c.ds[rows]
            R = _log_weights_rows(n, lo, hi)

            Dsm = (Tg - T0) - Ldiff * np.log(r)[..., None, None]
            blk0 = T0 * ds[None, :, None, None]
            blk0[rows - lo, rows] = 0.0
            row_sum0[rows] = blk0.sum(axis=1)

            for a in range(3):
                for b in range(3):
                    aij = Ldiff[..., a, b].copy()
                    aij[rows - lo, rows] = Ld_diag[rows, a, b]
                    sij = Dsm[..., a, b].copy()
                    sij[rows - lo, rows] = Ds_diag[rows, a, b]
                    A[lo:hi, :, a, b] = (blk0[..., a, b]
                                         + (0.5 * R * aij
                                            + h_par * (aij * np.log(rho) + sij))
                                         * ds_raw[None, :])
            del T0, Tg, Ldiff, Dsm, blk0, R, rho, chord, dpar, dx, dy, r, dxy

        for a in range(3):
            for b in range(3):
                d = 1.0 if a == b else 0.0
                # Додавання, а не присвоєння: у діагоналі вже міститься
                # внесок квадратури Кресса від різницевої частини.
                A[idx, idx, a, b] += -0.5 * d - row_sum0[:, a, b]

        M = np.zeros((3 * n, 3 * n), dtype=complex)
        for a in range(3):
            for b in range(3):
                M[a * n:(a + 1) * n, b * n:(b + 1) * n] = A[..., a, b]
        del A
        for a in range(3):
            k = np.arange(a * n, (a + 1) * n)
            M[k, k] -= 0.5

        Ds = _diff_matrix(n)
        inv_ds = 1.0 / c.ds
        for a in range(3):
            for b in range(3):
                M[a * n:(a + 1) * n, b * n:(b + 1) * n] += (
                    (h_par * S[:, a, b] * inv_ds)[:, None] * Ds)
        return M

    def _cauchy_limit(self, eps: float = 1e-6) -> np.ndarray:
        """Коефіцієнт при похідній у границі підінтегральної функції.

        Обчислюється як границя добутку зсуву параметра на ядро тяжіння
        при наближенні точки інтегрування до точки колокації вздовж
        контуру, як півсума однобічних границь.
        """
        c = self.c
        out = np.zeros((c.n, 3, 3), dtype=complex)
        nx, ny = np.real(c.normal), np.imag(c.normal)
        for sgn in (1.0, -1.0):
            step = sgn * eps
            y = c.z + step * c.ds * c.tangent
            dx, dy = np.real(y - c.z), np.imag(y - c.z)
            T = np.conj(np.swapaxes(
                modal_traction(dx, dy, nx, ny, self.gam, self.nu, self.G), -1, -2))
            out = out + 0.5 * step * T * c.ds[:, None, None]
        return out

    def _difference_diagonals(self, eps: float = 1e-5):
        """Границі логарифмічного коефіцієнта та гладкої частини різниці
        ядер тяжіння при збігу точок, обчислені зсувом уздовж дотичної."""
        c = self.c
        off = eps * c.ds
        y = c.z + off * c.tangent
        dx = np.real(y - c.z)
        dy = np.imag(y - c.z)
        r = np.abs(y - c.z)
        nx, ny = np.real(c.normal), np.imag(c.normal)

        Ag = _log_coefficients(dx, dy, r, self.gam, self.nu, self.G)
        dAg = _log_coeff_grad(dx, dy, r, self.gam, self.nu, self.G)
        A0 = _log_coefficients(dx, dy, r, _GAM_REF, self.nu, self.G)
        dA0 = _log_coeff_grad(dx, dy, r, _GAM_REF, self.nu, self.G)
        Lg = _traction_from(Ag, dAg, nx, ny, self.gam, self.nu, self.G)
        L0 = _traction_from(A0, dA0, nx, ny, _GAM_REF, self.nu, self.G)
        Ld = np.conj(np.swapaxes(Lg - L0, -1, -2))

        Tg = np.conj(np.swapaxes(
            modal_traction(dx, dy, nx, ny, self.gam, self.nu, self.G), -1, -2))
        T0 = np.conj(np.swapaxes(
            modal_traction(dx, dy, nx, ny, _GAM_REF, self.nu, self.G), -1, -2))
        Ds = (Tg - T0) - Ld * np.log(r)[..., None, None]
        return Ld, Ds

    def _U_operator(self) -> np.ndarray:
        """Дискретний оператор int U ds з виділенням логарифма."""
        c = self.c
        n = self.n
        h = 2.0 * np.pi / n
        ds = c.ds
        dx, dy, r = _pairs(c)
        dx = np.nan_to_num(dx)
        dy = np.nan_to_num(dy)

        U = np.conj(np.nan_to_num(modal_kelvin(dx, dy, self.gam, self.nu, self.G)))
        A = np.conj(_log_coefficients(dx, dy, r, self.gam, self.nu, self.G))

        t = c.t
        d = t[None, :] - t[:, None]
        chord = np.abs(2.0 * np.sin(d / 2.0))
        rho = np.where(chord > 1e-14, r / np.where(chord > 1e-14, chord, 1.0), 0.0)
        np.fill_diagonal(rho, ds)

        smooth = U - A * np.log(r)[..., None, None]
        R = log_weights(n)

        Aop = np.zeros((n, n, 3, 3), dtype=complex)
        for i in range(3):
            for j in range(3):
                a_ij = A[..., i, j].copy()
                # Діагональ логарифмічного коефіцієнта скінченна й
                # ненульова: при збігу точок I0 -> 1, а доданок з x_a x_b
                # зникає. Занулення діагоналі тут втрачає внесок
                # квадратури Кресса й обмежує збіжність першим порядком.
                np.fill_diagonal(a_ij, self._log_diag(i, j))
                sm = smooth[..., i, j].copy()
                np.fill_diagonal(sm, self._diag_limit(i, j))
                Aop[..., i, j] = (0.5 * R * a_ij + h * (a_ij * np.log(rho) + sm)) * ds[None, :]

        M = np.zeros((3 * n, 3 * n), dtype=complex)
        for i in range(3):
            for j in range(3):
                M[i * n:(i + 1) * n, j * n:(j + 1) * n] = Aop[..., i, j]
        return M

    def _log_diag(self, i: int, j: int) -> complex:
        """Границя коефіцієнта при ln(r) у ядрі U при збігу точок."""
        nu, G = self.nu, self.G
        C = 1.0 / (4.0 * np.pi * (1.0 - nu) * 2.0 * G)
        if i < 2 and j < 2:
            return -C * (3.0 - 4.0 * nu) if i == j else 0.0
        if i == 2 and j == 2:
            return -C * 4.0 * (1.0 - nu)
        return 0.0

    def _diag_limit(self, i: int, j: int) -> np.ndarray:
        """Границя гладкої частини ядра U при збігу точок.

        Доданок x_a x_b / r^2 при наближенні вздовж контуру прямує до
        добутку компонент одиничної дотичної, тому границя залежить від
        напрямку дотичної у вузлі й не є сталою. Це місце спершу було
        реалізоване сталою величиною, через що схема не збігалася.
        """
        nu, G, gam = self.nu, self.G, self.gam
        C = 1.0 / (4.0 * np.pi * (1.0 - nu) * 2.0 * G)
        base = -(0.5772156649015329 + np.log(gam / 2.0))
        tang = self.c.tangent
        tv = [np.real(tang), np.imag(tang)]
        if i < 2 and j < 2:
            d = 1.0 if i == j else 0.0
            return C * ((3.0 - 4.0 * nu) * d * base + tv[i] * tv[j])
        if i == 2 and j == 2:
            return C * (4.0 * (1.0 - nu) * base - 1.0) * np.ones(self.n)
        return np.zeros(self.n)

    # --- розв'язання ----------------------------------------------------------

    def assemble(self) -> None:
        self.LHS = self._T_operator()
        self.RHS_op = self._U_operator()
        self._built = True

    def solve(self, traction: np.ndarray) -> np.ndarray:
        if not self._built:
            self.assemble()
        n = self.n
        t = np.concatenate([traction[:, i] for i in range(3)])
        b = self.RHS_op @ t
        sol = np.linalg.solve(self.LHS, b)
        self.u = np.stack([sol[i * n:(i + 1) * n] for i in range(3)], axis=1)
        return self.u


def source_traction(contour: Contour, src: complex, force: np.ndarray,
                    gam: float, nu: float, G: float = 1.0) -> np.ndarray:
    """Тяжіння на контурі від зосередженої сили в точці src."""
    z, nrm = contour.z, contour.normal
    d = z - src
    T = modal_traction(np.real(d), np.imag(d), np.real(nrm), np.imag(nrm), gam, nu, G)
    return np.einsum("nij,j->ni", T, force)


def source_displacement(points: np.ndarray, src: complex, force: np.ndarray,
                        gam: float, nu: float, G: float = 1.0) -> np.ndarray:
    """Переміщення від того самого джерела."""
    pts = np.atleast_1d(np.asarray(points, dtype=complex))
    d = pts - src
    U = modal_kelvin(np.real(d), np.imag(d), gam, nu, G)
    return np.einsum("nij,j->ni", U, force)


def solve_extrapolated(contour_factory, gam: float, nu: float,
                       traction_factory, n_base: int, levels: int = 2,
                       G: float = 1.0):
    """Розв'язання з екстраполяцією Ричардсона за кількістю вузлів.

    Збіжність схеми чисто перша: похибка спадає рівно вдвічі при
    подвоєнні кількості вузлів. Це дозволяє підвищити порядок
    екстраполяцією. Для двох рівнів

        u* = 2 u(2n) - u(n),

    для трьох рівнів формула застосовується повторно. Результат
    обчислюється у вузлах найгрубішої сітки, куди значення з дрібніших
    переносяться прорідженням.

    contour_factory(n) має повертати контур з n вузлами, узгоджений за
    розташуванням вузлів: вузли грубої сітки мають входити до дрібної.
    traction_factory(contour) має повертати задане тяжіння.
    """
    sols = []
    for k in range(levels + 1):
        n = n_base * 2 ** k
        c = contour_factory(n)
        t = traction_factory(c)
        u = ModalElasticBIE(c, gam, nu, G).solve(t)
        sols.append(u[::2 ** k])

    cur = sols
    for _ in range(levels):
        cur = [2.0 * cur[i + 1] - cur[i] for i in range(len(cur) - 1)]
    return cur[0]


def modal_stress(dx, dy, gam: float, nu: float, G: float = 1.0):
    """Повний тензор напружень від зосередженої сили, форма (..., 3, 3, 3).

    Елемент [..., i, k, j] є компонентою sigma_ik від одиничної сили в
    напрямку j.
    """
    from .kelvin import modal_kelvin_grad

    lam = 2.0 * G * nu / (1.0 - 2.0 * nu)
    U = modal_kelvin(dx, dy, gam, nu, G)
    dU = modal_kelvin_grad(dx, dy, gam, nu, G)
    ig = 1j * gam
    div = dU[..., 0, 0, :] + dU[..., 1, 1, :] + ig * U[..., 2, :]
    shape = U.shape[:-2]
    sig = np.zeros(shape + (3, 3, 3), dtype=complex)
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
                d = 1.0 if i == k else 0.0
                sig[..., i, k, j] = lam * d * div[..., j] + 2.0 * G * eps[..., i, k]
    return sig


def boundary_stress(contour: Contour, u: np.ndarray, t: np.ndarray,
                    gam: float, nu: float, G: float = 1.0):
    """Відновлення напружень на контурі з переміщень і тяжіння.

    У локальному базисі (нормаль, дотична, вісь товщини) відомі три
    компоненти вектора напружень і, після диференціювання переміщень
    уздовж контуру, деформації в дотичному напрямку та за товщиною.
    Решта компонент визначається законом Гука однозначно:

        eps_nn = (sigma_nn - lam*(eps_ss + eps_zz)) / (lam + 2G).

    Повертає sigma_ss, тобто аналог колового напруження, за яким
    визначається коефіцієнт концентрації.
    """
    from .contour import _spectral_derivative

    lam = 2.0 * G * nu / (1.0 - 2.0 * nu)
    n1, n2 = np.real(contour.normal), np.imag(contour.normal)
    s1, s2 = np.real(contour.tangent), np.imag(contour.tangent)
    ds = contour.ds

    # Проєкції комплекснозначних полів на дійсний локальний базис
    # виконуються покомпонентно: запис через комплексне множення чинний
    # лише для дійсних векторів.
    un = n1 * u[:, 0] + n2 * u[:, 1]
    us = s1 * u[:, 0] + s2 * u[:, 1]
    uz = u[:, 2]
    sig_nn = n1 * t[:, 0] + n2 * t[:, 1]

    dus_ds = _spectral_derivative(us) / ds
    eps_ss = dus_ds + contour.curvature * un
    eps_zz = 1j * gam * uz
    S = eps_ss + eps_zz
    eps_nn = (sig_nn - lam * S) / (lam + 2.0 * G)
    tr = eps_nn + S
    return lam * tr + 2.0 * G * eps_ss
