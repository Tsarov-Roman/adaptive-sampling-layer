"""Логарифмічна особливість на межі згасання моди (п. 5.3, рис. 3, в):
правило найменшої ширини інтервалу на відрізку [1; 8]."""
import json, numpy as np
from sampling.problems import Cached, _layer_args
from sampling.adapt import Coverage, actual_error, uniform_needed_bisect
from sampling.compare import compare
from sampling.paths import DATA, RESULTS
from experiments.e08_pilot import pilot


def main():
    D=np.load(DATA/'ref_layer.npy'); Dd=np.load(DATA/'ref_dense.npy'); A=np.r_[D,Dd]; A=A[np.argsort(A[:,0])]
    f64=Cached(_layer_args,DATA/'cache_layer_n64.json',(1.0,64)); nu=pilot()
    for eps in (1e-2,1e-3):
        c=Coverage(f64,1.0,8.0,eps,s=4,nmax=600,nu=nu,q=3,wmin=1e-6).run()
        fl=np.array(c.flagged); mm=np.abs(A[:,0]-5.87738)>0.02
        print(eps,c.n,c.stopped,fl.min() if len(fl) else None,fl.max() if len(fl) else None,actual_error(c.x,c.y,A[mm,0],A[mm,1]))


if __name__ == '__main__':
    main()
