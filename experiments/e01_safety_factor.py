"""Табл. 2, рис. 2: частка порушень вимоги і середня кількість вузлів
залежно від коефіцієнта запасу (60 реалізацій з випадковим положенням особливості)."""
import json, numpy as np
from sampling.adapt import Coverage, actual_error
from sampling.testfuncs import make, control
from sampling.paths import RESULTS


def main():
    tc = control()
    X0 = np.random.default_rng(1).uniform(0.1, 0.9, 60)
    out = {}
    for cls in ('гладка', 'пік', 'перехід', 'злам'):
        for s in (1, 2, 4, 8):
            for eps in (1e-2, 1e-3, 1e-4):
                fails = 0; Ns = []
                for x0 in X0:
                    f = make(cls, x0); fc = f(tc)
                    c = Coverage(f, 0, 1, eps, s=s, n0=5, nmax=5000).run()
                    fails += actual_error(c.x, c.y, tc, fc) > eps; Ns.append(c.n)
                out[f'{cls}|{s}|5|{eps}'] = (fails/len(X0), float(np.mean(Ns)))
        print(cls, {k: v for k, v in out.items() if k.startswith(cls)}, flush=True)
    json.dump(out, open(RESULTS/'e01_safety_factor.json', 'w'), ensure_ascii=False, indent=0)


if __name__ == '__main__':
    main()
