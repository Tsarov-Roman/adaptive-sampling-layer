"""Пілотна оцінка похибки дискретизації (6) для шару: розрахунки з 64 і 128 вузлами
в трьох точках 2; 4,5; 7. Результат 2,2486·10^-5 використовується в e09, e10."""
import numpy as np
from sampling.problems import Cached, _layer_args
from sampling.paths import DATA

Z = (2.0, 4.5, 7.0)


def pilot():
    f64 = Cached(_layer_args, DATA/'cache_layer_n64.json', (1.0, 64))(Z)
    f128 = Cached(_layer_args, DATA/'cache_layer_n128.json', (1.0, 128))(Z)
    return float(np.max(np.abs(f64-f128))/np.max(np.abs(f128)))


def main():
    print('nu =', pilot())


if __name__ == '__main__':
    main()
