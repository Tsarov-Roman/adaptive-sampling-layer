"""Табл. 4, тестові залежності: найменша кількість розрахунків для цільової похибки
(рівномірна сітка, ієрархічний надлишок з лінійним і кубічним відновленням, запропонований метод)."""
import json
from sampling.adapt import uniform_needed
from sampling.compare import compare
from sampling.testfuncs import fixed, control
from sampling.paths import RESULTS


def main():
    tc = control(); res = {}
    for k, f in fixed().items():
        fc = f(tc)
        res[k] = compare(f, 0, 1, tc, fc, (1e-2, 1e-3, 1e-4),
                         lambda t, f=f, fc=fc: uniform_needed(f, 0, 1, t, tc, fc, nmax=6001))
        print(k, res[k], flush=True)
    json.dump(res, open(RESULTS/'e04_baseline_tests.json', 'w'), ensure_ascii=False, indent=0)


if __name__ == '__main__':
    main()
