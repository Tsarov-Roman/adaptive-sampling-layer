"""Найбільше перевищення вимоги для зламу (п. 5.1) і вузли для рис. 1."""
import json, numpy as np
from sampling.adapt import Coverage, actual_error
from sampling.testfuncs import make, fixed, control
from sampling.paths import RESULTS


def main():
    tc = control()
    X0 = np.random.default_rng(1).uniform(0.1, 0.9, 60)
    out = {}
    for s in (1, 2, 4, 8):
        for eps in (1e-2, 1e-3):
            r = []
            for x0 in X0:
                f = make('злам', x0); c = Coverage(f, 0, 1, eps, s=s, nmax=5000).run()
                r.append(actual_error(c.x, c.y, tc, f(tc))/eps)
            r = np.array(r)
            out[f'{s}|{eps}'] = (float(r.max()), float(np.median(r[r > 1])) if (r > 1).any() else None)
    print(out)
    json.dump(out, open(RESULTS/'e02_kink_exceedance.json', 'w'))
    fig = {k: sorted(Coverage(f, 0, 1, 1e-3, s=4, nmax=5000).run().x) for k, f in fixed().items()}
    json.dump(fig, open(RESULTS/'fig1_nodes.json', 'w'), ensure_ascii=False)


if __name__ == '__main__':
    main()
