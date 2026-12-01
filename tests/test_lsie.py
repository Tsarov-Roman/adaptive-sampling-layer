"""Перевірка розрахункового ядра на задачах з відомим розв'язком.

Запуск:  python3 -m pytest tests -q      або      python3 tests/test_core.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from lsie.contour import circle, ellipse
from lsie.quadrature import cauchy_pv, cauchy_pv_matrix
from lsie.plane import PlaneHoleSolver, RemoteField


def test_geometry_circle():
    c = circle(1.0, 128)
    assert abs(c.length - 2 * np.pi) < 1e-12
    assert abs(c.area - np.pi) < 1e-12
    assert np.max(np.abs(c.curvature - 1.0)) < 1e-10


def test_geometry_ellipse_inscribed():
    e = ellipse(2.0, 1.0, n=512)
    assert abs(e.inscribed_radius() - 1.0) < 2e-3
    assert abs(e.a_char - 2.0) < 1e-10


def test_cauchy_identity():
    """PV int dtau/(tau - t) = i pi для будь-якого гладкого контуру."""
    for c in (circle(1.0, 64), ellipse(2.0, 1.0, n=128)):
        r = cauchy_pv(c, np.ones(c.n, dtype=complex))
        assert np.max(np.abs(r - 1j * np.pi)) < 1e-12


def test_cauchy_polynomials():
    """PV int tau^k dtau/(tau - t) = i pi t^k."""
    for c in (circle(1.0, 64), ellipse(2.0, 1.0, n=128)):
        for k in (1, 2, 3):
            r = cauchy_pv(c, c.z ** k)
            assert np.max(np.abs(r - 1j * np.pi * c.z ** k)) < 1e-11


def test_cauchy_matrix_matches_action():
    c = ellipse(2.0, 1.0, n=96)
    g = np.exp(c.z) * np.cos(2 * c.z)
    assert np.max(np.abs(cauchy_pv_matrix(c) @ g - cauchy_pv(c, g))) < 1e-11


def _hoop_case(field, exact_fn, n=64, tol=1e-9):
    c = circle(1.0, n)
    s = PlaneHoleSolver(c, field)
    s.solve()
    err = np.max(np.abs(s.hoop_stress() - exact_fn(np.angle(c.z))))
    assert s.residual() < 1e-10, f"нев'язка {s.residual():.2e}"
    assert err < tol, f"похибка поля {err:.2e}"


def test_kirsch_x():
    _hoop_case(RemoteField(1, 0, 0.0), lambda th: 1 - 2 * np.cos(2 * th))


def test_kirsch_y():
    _hoop_case(RemoteField(1, 0, np.pi / 2), lambda th: 1 + 2 * np.cos(2 * th))


def test_biaxial():
    _hoop_case(RemoteField(1, 1, 0.0), lambda th: 2 + 0 * th)


def test_pure_shear():
    _hoop_case(RemoteField(1, -1, 0.0), lambda th: -4 * np.cos(2 * th))


def test_ellipse_kt():
    """Kt = 1 + 2a/b для розтягу поперек великої півосі."""
    for a, b in [(2, 1), (3, 1), (5, 1), (1, 3)]:
        c = ellipse(a, b, n=512)
        s = PlaneHoleSolver(c, RemoteField(1, 0, np.pi / 2))
        s.solve()
        exact = 1 + 2 * a / b
        assert abs(s.stress_concentration() - exact) / exact < 1e-8


def test_spectral_convergence():
    """Похибка має падати щонайменше на два порядки при подвоєнні n."""
    errs = []
    for n in (32, 64, 128):
        c = ellipse(3, 1, n=n)
        s = PlaneHoleSolver(c, RemoteField(1, 0, np.pi / 2))
        s.solve()
        errs.append(abs(s.stress_concentration() - 7.0) / 7.0)
    assert errs[1] < errs[0] / 100
    assert errs[2] < errs[1] / 100


def test_reliability_flags_good_case():
    c = ellipse(3, 1, n=256)
    s = PlaneHoleSolver(c, RemoteField(1, 0, np.pi / 2))
    s.solve()
    assert s.reliability()["trustworthy"]


def test_smoothed_superellipse_converges():
    """Згладжена форма з помірною кривиною має збігатися за n."""
    from lsie.shape import smooth_shape

    sup = lambda t: (np.sign(np.cos(t)) * np.abs(np.cos(t)) ** (2 / 4)
                     + 1j * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** (2 / 4))
    vals = []
    for n in (256, 512):
        c = smooth_shape(sup, k_max=16, n=n)
        s = PlaneHoleSolver(c, RemoteField(1, 0, np.pi / 2))
        s.solve()
        assert s.reliability()["trustworthy"]
        vals.append(s.stress_concentration())
    assert abs(vals[0] - vals[1]) / vals[0] < 1e-6


def test_ellipse_10to1():
    c = ellipse(10, 1, n=512)
    s = PlaneHoleSolver(c, RemoteField(1, 0, np.pi / 2))
    s.solve()
    assert abs(s.stress_concentration() - 21.0) / 21.0 < 1e-8


def test_redistribute_is_worse_than_natural():
    """Зафіксований результат: перерозподіл вузлів точності не додає.

    Тест закріплює висновок, а не вимогу. Якщо колись з'явиться робочий
    перерозподіл, тест впаде і його треба буде переписати.
    """
    from lsie.shape import redistribute

    natural = PlaneHoleSolver(ellipse(5, 1, n=256), RemoteField(1, 0, np.pi / 2))
    natural.solve()
    err_nat = abs(natural.stress_concentration() - 11.0) / 11.0

    rd = PlaneHoleSolver(redistribute(ellipse(5, 1, n=1024), n=256, gamma=0.7),
                         RemoteField(1, 0, np.pi / 2))
    rd.solve()
    err_rd = abs(rd.stress_concentration() - 11.0) / 11.0

    assert err_nat < 1e-10
    assert err_rd > err_nat


def test_smoothed_circle_is_circle():
    from lsie.shape import smooth_shape

    c = smooth_shape(lambda t: np.exp(1j * t), k_max=8, n=128)
    s = PlaneHoleSolver(c, RemoteField(1, 0, 0.0))
    s.solve()
    assert abs(s.stress_concentration() - 3.0) < 1e-8


def test_kress_weights():
    """Ваги Кресса дають нуль на сталій функції."""
    from lsie.modal import log_weights

    R = log_weights(64)
    assert np.max(np.abs(R.sum(axis=1))) < 1e-12


def test_modal_scalar_vs_exact():
    """Модальний розв'язувач проти точного ряду для кругового отвору."""
    from lsie.modal import ModalScalarSolver, exact_circle_modal

    for lam in (0.5, 1.0, 3.0):
        c = circle(1.0, 256)
        th = np.angle(c.z)
        cf = {2: 1.0, -2: 1.0}
        f = np.real(sum(v * np.exp(1j * k * th) for k, v in cf.items()))
        s = ModalScalarSolver(c, lam)
        s.solve(f)
        ex = np.real(exact_circle_modal(1.0, lam, cf, th))
        err = np.max(np.abs(s.potential_on_boundary() - ex)) / np.max(np.abs(ex))
        assert err < 1e-12, f"lam={lam}, похибка {err:.2e}"


def test_modal_spectral_convergence():
    """Модальна схема має давати машинну точність уже при 64 вузлах."""
    from lsie.modal import ModalScalarSolver, exact_circle_modal

    for lam in (0.5, 1.0, 3.0):
        c = circle(1.0, 64)
        th = np.angle(c.z)
        cf = {2: 1.0, -2: 1.0}
        f = np.real(sum(v * np.exp(1j * k * th) for k, v in cf.items()))
        s = ModalScalarSolver(c, lam)
        s.solve(f)
        ex = np.real(exact_circle_modal(1.0, lam, cf, th))
        err = np.max(np.abs(s.potential_on_boundary() - ex)) / np.max(np.abs(ex))
        assert err < 1e-11, f"lam={lam}, похибка {err:.2e}"


def test_modal_high_lambda_needs_resolution():
    """Високі моди потребують роздільності, пропорційної lam."""
    from lsie.modal import ModalScalarSolver, exact_circle_modal

    lam = 30.0
    errs = []
    for n in (256, 512):
        c = circle(1.0, n)
        th = np.angle(c.z)
        cf = {2: 1.0, -2: 1.0}
        f = np.real(sum(v * np.exp(1j * k * th) for k, v in cf.items()))
        s = ModalScalarSolver(c, lam)
        s.solve(f)
        ex = np.real(exact_circle_modal(1.0, lam, cf, th))
        errs.append(np.max(np.abs(s.potential_on_boundary() - ex)) / np.max(np.abs(ex)))
    assert errs[1] < errs[0] / 100


def test_mode_spatial_decay_rate():
    """Показник згасання мод з відстанню має дорівнювати pi*d/h.

    Виміряний показник трохи більший за теоретичний через алгебраїчний
    передекспоненційний множник, тому оцінка є оцінкою зверху.
    """
    from lsie.assembly import ModalProblem

    a = 1.0
    for ha, d in ((0.5, 0.5), (1.0, 1.0), (2.0, 1.0)):
        h = ha * a
        c = circle(a, 256)
        P = ModalProblem(c, h, 12)
        rhs = np.tile(np.cos(np.angle(c.z)), (12, 1))
        P.solve(rhs)
        amp = P.mode_amplitudes(d)
        slope = -np.polyfit(np.arange(1, 8), np.log(amp[1:8] / amp[1]), 1)[0]
        theory = np.pi * d / h
        assert slope > theory, "оцінка має бути зверху"
        assert slope - theory < 0.4, f"розбіжність {slope - theory:.3f}"


def test_required_series_length():
    """Формула M(eps) має давати правильний порядок кількості мод."""
    from lsie.assembly import ModalProblem

    a, eps = 1.0, 1e-6
    for ha, d in ((1.0, 0.5), (2.0, 1.0), (3.0, 1.0)):
        h = ha * a
        c = circle(a, 256)
        P = ModalProblem(c, h, 20)
        P.solve(np.tile(np.cos(np.angle(c.z)), (20, 1)))
        rel = P.mode_amplitudes(d) / P.mode_amplitudes(d)[1]
        idx = np.where(rel[1:] < eps)[0]
        assert len(idx), "порогу не досягнуто"
        measured = idx[0] + 1
        formula = (1.0 / np.pi) * (h / d) * np.log(1.0 / eps)
        assert 0.8 < measured / formula < 1.3, f"{measured} проти {formula:.1f}"


def test_modal_kelvin_satisfies_navier():
    """Модальний фундаментальний розв'язок задовольняє рівняння Ламе."""
    from lsie.kelvin import navier_residual

    cases = [(1.0, 0.0, 1.0, 0.3), (0.7, 0.4, 1.0, 0.3),
             (0.5, -0.9, 2.0, 0.25), (1.5, 0.3, 0.5, 0.4)]
    for dx, dy, gam, nu in cases:
        res = navier_residual(dx, dy, gam, nu)
        assert res < 1e-4, f"нев'язка {res:.2e} при gam={gam}, nu={nu}"


def test_modal_kelvin_matches_fourier_transform():
    """Аналітичні формули проти прямого перетворення Фур'є Кельвіна."""
    from lsie.kelvin import modal_kelvin, modal_kelvin_numeric

    nu = 0.3
    for dx, dy, gam in ((1.0, 0.0, 1.0), (0.7, 0.4, 1.0)):
        A = modal_kelvin(np.array(dx), np.array(dy), gam, nu)
        B = modal_kelvin_numeric(dx, dy, gam, nu, zmax=800.0, nz=1600001)
        err = np.max(np.abs(A - B)) / np.max(np.abs(B))
        assert err < 5e-3, f"розбіжність {err:.2e}"


def test_modal_kelvin_gradient():
    """Аналітичні похідні проти скінченних різниць."""
    from lsie.kelvin import modal_kelvin, modal_kelvin_grad

    nu, h = 0.3, 1e-5
    for dx, dy, gam in ((1.0, 0.0, 1.0), (0.7, 0.4, 1.0), (0.5, -0.9, 2.0)):
        A = modal_kelvin_grad(np.array(dx), np.array(dy), gam, nu)
        fd = np.stack([
            (modal_kelvin(np.array(dx + h), np.array(dy), gam, nu)
             - modal_kelvin(np.array(dx - h), np.array(dy), gam, nu)) / (2 * h),
            (modal_kelvin(np.array(dx), np.array(dy + h), gam, nu)
             - modal_kelvin(np.array(dx), np.array(dy - h), gam, nu)) / (2 * h),
        ])
        assert np.max(np.abs(A - fd)) / np.max(np.abs(fd)) < 1e-8


def test_traction_kernel_normalisation():
    """При gam -> 0 сумарне тяжіння від внутрішнього джерела дає -1.

    Для скінченного gam рівність порушується внеском торцевих площадок,
    які до контурного інтеграла не входять.
    """
    from lsie.kelvin import modal_traction

    nu = 0.3
    c = circle(0.6, 1024)
    ds = c.ds * (2 * np.pi / c.n)
    T = modal_traction(c.z.real, c.z.imag, c.normal.real, c.normal.imag, 0.003, nu)
    F = (T * ds[:, None, None]).sum(axis=0)
    assert abs(F[0, 0].real + 1.0) < 1e-4
    assert abs(F[1, 1].real + 1.0) < 1e-4
    assert abs(F[2, 2].real + 1.0) < 1e-3


def test_traction_kernel_exterior_source():
    """Джерело поза контуром: сумарне тяжіння прямує до нуля з gam."""
    from lsie.kelvin import modal_traction

    nu = 0.3
    c = circle(0.6, 1024)
    ds = c.ds * (2 * np.pi / c.n)
    prev = None
    for gam in (0.03, 0.01, 0.003):
        dx, dy = (c.z - 2.5).real, (c.z - 2.5).imag
        T = modal_traction(dx, dy, c.normal.real, c.normal.imag, gam, nu)
        val = np.max(np.abs((T * ds[:, None, None]).sum(axis=0)))
        if prev is not None:
            assert val < prev
        prev = val
    assert prev < 1e-3


def test_somigliana_identity_off_contour():
    """Тотожність Соміліани для точки поза матеріалом має дати нуль.

    Ключове: фундаментальний розв'язок береться при -gam, що для дійсної
    геометрії зводиться до комплексного спряження разом з транспонуванням
    індексів. Це випливає з теореми Бетті для модальної задачі.
    """
    from lsie.kelvin import modal_kelvin, modal_traction

    nu, gam, n = 0.3, 1.0, 512
    c = circle(1.0, n)
    ds = c.ds * (2 * np.pi / n)
    src, F, x0 = 0.15 + 0.05j, np.array([1.0, 0.5, 0.3]), -0.3 - 0.2j
    nx, ny = np.real(c.normal), np.imag(c.normal)

    d = c.z - src
    t = np.einsum("nij,j->ni", modal_traction(np.real(d), np.imag(d), nx, ny, gam, nu), F)
    u = np.einsum("nij,j->ni", modal_kelvin(np.real(d), np.imag(d), gam, nu), F)

    dd = c.z - x0
    U = np.conj(modal_kelvin(np.real(dd), np.imag(dd), gam, nu))
    T = np.conj(np.swapaxes(modal_traction(np.real(dd), np.imag(dd), nx, ny, gam, nu), -1, -2))

    I1 = np.einsum("nij,nj,n->i", U, t, ds)
    I2 = np.einsum("nij,nj,n->i", T, u, ds)
    assert np.max(np.abs(I1 - I2)) / np.max(np.abs(I1)) < 1e-12


def test_modal_elastic_bie_converges():
    """Розв'язувач має збігатися до точного поля внутрішнього джерела.

    Збіжність поки перша, бо обробка особливостей у ядрі тяжіння
    наближена. Тест закріплює факт збіжності, а не її порядок.
    """
    from lsie.elastic import ModalElasticBIE, source_traction, source_displacement

    nu, gam = 0.3, 1.0
    src, F = 0.2 + 0.1j, np.array([1.0, 0.5, 0.3])
    errs = []
    for n in (128, 512):
        c = circle(1.0, n)
        t = source_traction(c, src, F, gam, nu)
        u = source_displacement(c.z, src, F, gam, nu)
        uc = ModalElasticBIE(c, gam, nu).solve(t)
        errs.append(np.max(np.abs(uc - u)) / np.max(np.abs(u)))
    assert errs[1] < 1e-6, f"{errs}"


def test_against_series_method():
    """Зіставлення з методом рядів: зовнішній еталон з опублікованої роботи.

    Замкнений вираз для колового напруження на контурі кругового отвору
    за умов ковзного защемлення торців, кососиметричне навантаження.
    """
    from scipy.special import kn

    from lsie.elastic import ModalElasticBIE, boundary_stress

    def series(gam, nu, r=1.0):
        s = 1.0 / (1.0 - 2.0 * nu)
        K0, K1 = kn(0, gam * r), kn(1, gam * r)
        num = s * gam ** 2 * r ** 2 * (K0 ** 2 - K1 ** 2) + gam * (1 - s) * K0 * K1
        den = s * gam ** 2 * r ** 2 * (K0 ** 2 - K1 ** 2) - (1 + s) * K1 ** 2
        return num / den - 1.0

    nu = 1.0 / 3.0
    for k in (1, 2, 3):
        gam = (2 * k - 1) * np.pi / 2.0
        c = circle(1.0, 128)
        t = np.zeros((c.n, 3), dtype=complex)
        t[:, 0] = np.real(c.normal)
        t[:, 1] = np.imag(c.normal)
        s = ModalElasticBIE(c, gam, nu)
        u = s.solve(t)
        ours = boundary_stress(c, u, t, gam, nu).real.mean()
        exact = series(gam, nu)
        assert abs(ours - exact) / abs(exact) < 1e-7, f"k={k}"


def test_u_operator_against_adaptive_quadrature():
    """Оператор U проти незалежної адаптивної квадратури."""
    from scipy.integrate import quad

    from lsie.elastic import ModalElasticBIE, source_traction
    from lsie.kelvin import modal_kelvin, modal_traction

    nu, gam = 0.3, 1.0
    src, F = 0.2 + 0.1j, np.array([1.0, 0.5, 0.3])
    x0 = np.exp(0j)

    def integrand(s, i, part):
        y = np.exp(1j * s)
        dzz = 1j * y
        dsv = np.abs(dzz)
        nrm = -1j * dzz / dsv
        d = y - src
        tt = np.einsum("ij,j->i", modal_traction(
            np.array(d.real), np.array(d.imag),
            np.array(nrm.real), np.array(nrm.imag), gam, nu), F)
        dd = y - x0
        U = np.conj(modal_kelvin(np.array(dd.real), np.array(dd.imag), gam, nu))
        v = np.einsum("ij,j->i", U, tt)[i] * dsv
        return v.real if part == 0 else v.imag

    ref = np.array([
        quad(integrand, 1e-12, 2 * np.pi - 1e-12, args=(i, 0), limit=400, epsabs=1e-13)[0]
        + 1j * quad(integrand, 1e-12, 2 * np.pi - 1e-12, args=(i, 1), limit=400, epsabs=1e-13)[0]
        for i in range(3)])

    c = circle(1.0, 256)
    t = source_traction(c, src, F, gam, nu)
    tv = np.concatenate([t[:, i] for i in range(3)])
    mine = (ModalElasticBIE(c, gam, nu)._U_operator() @ tv).reshape(3, c.n).T[0]
    assert np.max(np.abs(ref - mine)) / np.max(np.abs(ref)) < 1e-10


def test_dynamic_kernel_satisfies_navier():
    """Динамічне ядро задовольняє рівняння Ламе з інерційним членом."""
    from lsie.dynamic import navier_residual_dynamic

    nu = 0.3
    for dx, dy, gam, om in ((1.0, 0.0, 1.0, 2.0), (0.7, 0.4, 0.5, 3.0),
                            (0.5, -0.9, 2.0, 1.0), (1.2, 0.3, 0.2, 5.0)):
        assert navier_residual_dynamic(dx, dy, gam, om, nu) < 1e-4


def test_dynamic_kernel_static_limit():
    """При нульовій частоті динамічне ядро переходить у статичне.

    Збіжність квадратична за частотою, як і має бути для розкладу за
    інерційним членом.
    """
    from lsie.dynamic import modal_kelvin_dynamic
    from lsie.kelvin import modal_kelvin

    nu = 0.3
    for gam in (0.5, 1.0, 2.0):
        st = modal_kelvin(np.array(0.7), np.array(0.4), gam, nu)
        errs = []
        for om in (1e-2, 1e-3):
            dy = modal_kelvin_dynamic(np.array(0.7), np.array(0.4), gam, om, nu)
            errs.append(np.max(np.abs(dy - st)) / np.max(np.abs(st)))
        assert errs[1] < errs[0] / 50, f"gam={gam}: {errs}"
        assert errs[1] < 1e-5


def test_dynamic_propagating_and_evanescent():
    """Ядро має бути скінченним і в біжучому, і в згасному режимі."""
    from lsie.dynamic import modal_kelvin_dynamic, wavenumbers

    nu, om = 0.3, 2.0
    kp, ks = wavenumbers(om, nu)
    for gam in (0.5 * kp, 0.5 * (kp + ks), 2.0 * ks):
        U = modal_kelvin_dynamic(np.array(0.8), np.array(0.3), gam, om, nu)
        assert np.all(np.isfinite(U))
        assert np.max(np.abs(U)) > 0


def test_dynamic_gradient():
    """Аналітичні похідні динамічного ядра проти скінченних різниць."""
    from lsie.dynamic import modal_kelvin_dynamic, modal_kelvin_dynamic_grad

    nu, h = 0.3, 1e-5
    for dx, dy, gam, om in ((1.0, 0.0, 1.0, 2.0), (0.7, 0.4, 0.5, 3.0),
                            (0.5, -0.9, 2.0, 1.0)):
        A = modal_kelvin_dynamic_grad(np.array(dx), np.array(dy), gam, om, nu)
        f = lambda a, b: modal_kelvin_dynamic(np.array(a), np.array(b), gam, om, nu)
        fd = np.stack([(f(dx + h, dy) - f(dx - h, dy)) / (2 * h),
                       (f(dx, dy + h) - f(dx, dy - h)) / (2 * h)])
        assert np.max(np.abs(A - fd)) / np.max(np.abs(fd)) < 1e-8


def test_dynamic_traction_static_limit():
    """Динамічне ядро тяжіння переходить у статичне квадратично."""
    from lsie.dynamic import modal_traction_dynamic
    from lsie.kelvin import modal_traction

    nu = 0.3
    c = circle(1.0, 512)
    nx, ny = np.real(c.normal), np.imag(c.normal)
    st = modal_traction(np.real(c.z), np.imag(c.z), nx, ny, 1.0, nu)
    errs = []
    for om in (1e-2, 1e-3):
        dy = modal_traction_dynamic(np.real(c.z), np.imag(c.z), nx, ny, 1.0, om, nu)
        errs.append(np.max(np.abs(dy - st)) / np.max(np.abs(st)))
    assert errs[1] < errs[0] / 50, f"{errs}"


def test_dynamic_traction_equilibrium():
    """Сумарне тяжіння прямує до -1 при нульових частоті й параметрі моди.

    За скінченної частоти рівновага виділеного об'єму включає інерційний
    член, тому відхилення від -1 квадратичне за частотою.
    """
    from lsie.dynamic import modal_traction_dynamic

    nu = 0.3
    c = circle(1.0, 512)
    ds = c.ds * (2 * np.pi / c.n)
    nx, ny = np.real(c.normal), np.imag(c.normal)
    devs = []
    for om in (0.03, 0.01):
        T = modal_traction_dynamic(np.real(c.z), np.imag(c.z), nx, ny, 0.003, om, nu)
        F = (T * ds[:, None, None]).sum(axis=0)
        devs.append(abs(F[0, 0].real + 1.0))
    assert devs[1] < devs[0] / 5, f"{devs}"
    assert devs[1] < 1e-3


def test_dynamic_solver_converges():
    """Динамічний розв'язувач збігається в обох режимах.

    Перевірка методом внутрішнього джерела для згасних і біжучих мод.
    """
    from lsie.dynamic import (DynamicElasticBIE, source_displacement_dynamic,
                              source_traction_dynamic)

    nu = 0.3
    src, F = 0.2 + 0.1j, np.array([1.0, 0.5, 0.3])
    for om, gam in ((1.0, 2.0), (2.0, 1.0), (3.0, 0.5)):
        errs = []
        for n in (128, 512):
            c = circle(1.0, n)
            t = source_traction_dynamic(c, src, F, gam, om, nu)
            u = source_displacement_dynamic(c.z, src, F, gam, om, nu)
            uc = DynamicElasticBIE(c, gam, om, nu).solve(t)
            errs.append(np.max(np.abs(uc - u)) / np.max(np.abs(u)))
        assert errs[1] < errs[0] / 8.0, f"om={om}, gam={gam}: {errs}"
        assert errs[1] < 1e-4


def test_load_balancing_beats_uniform():
    """Балансування за вагою не гірше за рівномірний розподіл."""
    from lsie.parallel import balance_lpt, balance_uniform, mode_cost

    costs = {k: mode_cost(k, 1.0) for k in range(1, 25)}
    for p in (4, 8, 12):
        uni = balance_uniform(costs, p)
        lpt = balance_lpt(costs, p)
        assert lpt.makespan <= uni.makespan
    # у середньому діапазоні виграш має бути помітним
    uni = balance_uniform(costs, 8)
    lpt = balance_lpt(costs, 8)
    assert uni.makespan / lpt.makespan > 1.2


def test_speedup_ceiling():
    """Прискорення не може перевищити відношення суми до найдорожчої моди."""
    from lsie.parallel import balance_lpt, mode_cost

    costs = {k: mode_cost(k, 1.0) for k in range(1, 25)}
    total = sum(costs.values())
    ceiling = total / max(costs.values())
    for p in (32, 64, 128):
        lpt = balance_lpt(costs, p)
        assert total / lpt.makespan <= ceiling + 1e-9


def test_nodes_grow_with_mode():
    """Потрібна дискретизація зростає пропорційно номеру моди."""
    from lsie.parallel import nodes_for_mode

    ns = [nodes_for_mode(k, 1.0) for k in (2, 4, 8, 16)]
    for i in range(len(ns) - 1):
        ratio = ns[i + 1] / ns[i]
        assert 1.8 < ratio < 2.3, ns


def test_shape_code_invariance():
    """Канонізація усуває поворот, зсув, масштаб і напрямок обходу."""
    from lsie.contour import Contour, ellipse
    from lsie.shapecode import canonicalise, shape_distance

    base = ellipse(2.0, 1.0, n=256)
    ref = canonicalise(base)

    def make(f):
        c = Contour(f, 256, "t")
        c._z_func = f
        return c

    cases = {
        "поворот": lambda t: np.exp(1j * 0.65) * base._z_func(t),
        "зсув": lambda t: base._z_func(t) + (3 + 2j),
        "масштаб": lambda t: 5.0 * base._z_func(t),
        "разом": lambda t: 5 * np.exp(1j * 0.65) * base._z_func(t) + (3 + 2j),
        "обхід": lambda t: base._z_func(-t),
        "зсув параметра": lambda t: base._z_func(t + 0.8),
    }
    for name, f in cases.items():
        d = shape_distance(ref, canonicalise(make(f)))
        assert d < 1e-12, f"{name}: {d:.2e}"


def test_shape_code_separates_forms():
    """Різні форми лишаються різними точками простору."""
    from lsie.contour import circle, ellipse
    from lsie.shapecode import canonicalise, shape_distance

    ref = canonicalise(ellipse(2.0, 1.0, n=256))
    d3 = shape_distance(ref, canonicalise(ellipse(3.0, 1.0, n=256)))
    d1 = shape_distance(ref, canonicalise(circle(1.0, 256)))
    assert d3 > 0.1 and d1 > 0.3
    # монотонність: чим далі витягнутість, тим більша відстань
    d15 = shape_distance(ref, canonicalise(ellipse(1.5, 1.0, n=256)))
    assert d15 < d3


def test_shape_code_circle_is_origin():
    """Коло є початком координат: вільних коефіцієнтів немає."""
    from lsie.contour import circle
    from lsie.shapecode import canonicalise

    code = canonicalise(circle(1.0, 128))
    assert np.max(np.abs(code.vector())) < 1e-12


if __name__ == "__main__":
    import sys

    ok = fail = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  ok    {name}")
                ok += 1
            except AssertionError as e:
                print(f"  FAIL  {name}: {e}")
                fail += 1
    print(f"\nпройдено {ok}, не пройдено {fail}")
    sys.exit(1 if fail else 0)
