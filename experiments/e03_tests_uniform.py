"""Табл. 3: адаптивний метод і рівномірна сітка на тестових залежностях;
відношення фактичної похибки в інтервалі до індикатора (п. 5.1).
Запуск: python -m experiments.e03_tests_uniform [коефіцієнт_запасу], за замовчуванням 4."""
import sys, json, numpy as np
from sampling.adapt import Coverage, actual_error, uniform_needed, indicator, spline
from sampling.testfuncs import fixed, control
from sampling.paths import RESULTS


def main(SF=4.0):
    tc = control(); res = []; ratios = {}
    for name, f in fixed().items():
        fc = f(tc)
        for eps in (1e-2, 1e-3, 1e-4):
            c = Coverage(f, 0, 1, eps, s=SF, nmax=4000).run()
            ea = actual_error(c.x, c.y, tc, fc)
            Nr = uniform_needed(f, 0, 1, ea, tc, fc, nmax=4001)
            res.append(dict(cls=name, eps=eps, Na=c.n, ea=ea, Nr=Nr, gain=(Nr/c.n if Nr else None), stop=c.stopped, over=eps/ea))
            xs, mids, eta = indicator(c.x, c.y)
            S = spline(c.x, c.y)
            for i in range(len(mids)):
                t = np.linspace(xs[i], xs[i+1], 41)
                e = np.max(np.abs(S(t)-f(t)))/np.max(np.abs(c.y))
                if eta[i] > 1e-13 and e > 1e-13: ratios.setdefault(name, []).append(e/eta[i])
            print(res[-1], flush=True)
    R = {k: [float(np.median(v)), float(np.percentile(v, 10)), float(np.percentile(v, 90))] for k, v in ratios.items()}
    print(R)
    json.dump(dict(res=res, ratios=R), open(RESULTS/('e03_tests_uniform_s%g.json' % SF), 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 4.0)
