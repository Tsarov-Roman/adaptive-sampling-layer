"""Обмеження (обговорення): покоординатна адаптація з тензорним добутком для двох
параметрів шару, півтовщина [1; 4] і частота [0,8; 1,4], вимога 10^-2."""
import json, os, numpy as np
from multiprocessing import Pool
from scipy.interpolate import RectBivariateSpline
from sampling.problems import layer
from sampling.adapt import Coverage
from sampling.paths import DATA, RESULTS

CF = DATA/'cache2d.json'
cache = json.load(open(CF)) if os.path.exists(CF) else {}


def _l(a): return layer(a[0], a[1], 64)


def F(pairs):
    k = ['%.10g|%.10g' % p for p in pairs]; need = [p for p, kk in zip(pairs, k) if kk not in cache]
    need = list(dict.fromkeys(need))
    if need:
        with Pool(2) as pl: v = pl.map(_l, need)
        for p, vv in zip(need, v): cache['%.10g|%.10g' % p] = vv
        json.dump(cache, open(CF, 'w'))
    return np.array([cache[kk] for kk in k])


def main():
    ha,hb,wa,wb=1.0,4.0,0.8,1.4
    th=ha+(hb-ha)*(np.arange(41)+0.37)/41; tw=wa+(wb-wa)*(np.arange(21)+0.37)/21
    R=F([(h,w) for h in th for w in tw]).reshape(41,21)
    def err2(H,W):
        H=np.sort(np.unique(H)); W=np.sort(np.unique(W))
        V=F([(h,w) for h in H for w in W]).reshape(len(H),len(W))
        S=RectBivariateSpline(H,W,V,kx=3,ky=3)
        return float(np.max(np.abs(S(th,tw)-R))/np.max(np.abs(R))), len(H), len(W)
    out=[]
    for eps in (1e-2,):
        H=set(); W=set(); line_evals=0
        for w in (0.8,1.1,1.4):
            c=Coverage(lambda hs: F([(h,w) for h in hs]),ha,hb,eps,s=4,nmax=600).run(); H|=set(np.round(c.x,10)); line_evals+=c.n
        for h in (1.5,2.5,3.5):
            c=Coverage(lambda ws: F([(h,w) for w in ws]),wa,wb,eps,s=4,nmax=600).run(); W|=set(np.round(c.x,10)); line_evals+=c.n
        ea,nh,nw=err2(list(H),list(W))
        eu,_,_=err2(np.linspace(ha,hb,nh),np.linspace(wa,wb,nw))
        out.append(dict(eps=eps,nh=nh,nw=nw,tensor=nh*nw,line_evals=line_evals,adapt=ea,unif_same=eu)); print(out[-1])
    json.dump(out,open(RESULTS/'e13_two_param.json','w'),indent=0)


if __name__ == '__main__':
    main()
