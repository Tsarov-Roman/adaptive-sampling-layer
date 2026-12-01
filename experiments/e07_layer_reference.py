"""Еталон і контрольні множини для шару (рис. 4): 801 точка на [1; 8] і 321 точка біля
зламу h = π; розрахунки з 128 (еталон) і 64 вузлами. Значення беруться з кешу data/,
відсутні обчислюються (близько 0,15 с на розрахунок)."""
import time, numpy as np
from sampling.problems import Cached, _layer_args
from sampling.paths import DATA


def main():
    tc=1+7*(np.arange(801)+0.37)/801
    t=time.time()
    ref=Cached(_layer_args,DATA/'cache_layer_n128.json',(1.0,128))(tc)
    lo=Cached(_layer_args,DATA/'cache_layer_n64.json',(1.0,64))(tc)
    print(time.time()-t, np.max(np.abs(ref-lo))/np.max(np.abs(ref)), np.median(np.abs(ref-lo))/np.max(np.abs(ref)))
    np.save(DATA/'ref_layer.npy',np.c_[tc,ref,lo])

    d=np.r_[np.logspace(-7,-1.3,60)]
    pts=np.unique(np.r_[np.pi+d,np.pi-d,np.linspace(np.pi-0.05,np.pi+0.05,201)+1.7e-5])
    r=Cached(_layer_args,DATA/'cache_layer_n128.json',(1.0,128))(pts)
    l=Cached(_layer_args,DATA/'cache_layer_n64.json',(1.0,64))(pts)
    np.save(DATA/'ref_dense.npy',np.c_[pts,r,l]); print(len(pts))


if __name__ == '__main__':
    main()
