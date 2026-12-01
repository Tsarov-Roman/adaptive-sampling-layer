"""Дані для рис. 3 (розміщення вузлів) і рис. 6 (відображення за точним критерієм)."""
import json, numpy as np
from sampling.problems import Cached, _layer_args, kt_ellipse
from sampling.adapt import Coverage
from sampling.paths import DATA, RESULTS
from experiments.e08_pilot import pilot


def main():
    f64=Cached(_layer_args,DATA/'cache_layer_n64.json',(1.0,64))
    D=np.load(DATA/'ref_layer.npy')
    c=Coverage(f64,1.0,5.5,1e-3,s=4,nmax=600).run()
    c2=Coverage(f64,1.0,8.0,1e-3,s=4,nmax=600,nu=pilot(),wmin=1e-6).run()
    # еліпс з e2: вузли за 1e-3, s=4
    lm=json.load(open(RESULTS/'e05_ellipse_map.json'))['lmax']; C=[int(k) for k in lm]
    def nfor(x):
        for n in C:
            if lm[str(n)] is not None and 1/x<=lm[str(n)]+1e-12: return n
    fe=lambda xs: np.array([kt_ellipse(x,nfor(x)) for x in np.atleast_1d(xs)])
    c3=Coverage(fe,0.1,1.0,1e-3,s=4,nmax=600).run()
    json.dump(dict(lay=sorted(c.x),lay_y=[float(v) for v in f64(np.sort(c.x))],sing=sorted(c2.x),ell=sorted(c3.x),ref=D.tolist()),open(RESULTS/'fig3_nodes.json','w'))
    print(len(c.x),len(c2.x),len(c3.x))

    C=[32,48,64,96,128,192,256,384,512]; TAU=1e-8
    def feas(n,l): ex=1+2*l; return abs(kt_ellipse(1/l,n)-ex)/ex<=TAU
    def opt(l):
        for n in C:
            if feas(n,l): return n
    cache={}
    def o(l):
        k=round(l,10)
        if k not in cache: cache[k]=opt(l)
        return cache[k]
    pts=list(np.linspace(1,10,5)); [o(p) for p in pts]
    stack=[(pts[i],pts[i+1]) for i in range(4)]
    while stack:
        a,b=stack.pop()
        if o(a)==o(b): continue
        if b-a<=0.01: continue
        m=0.5*(a+b); o(m); stack+=[(a,m),(m,b)]
    json.dump({str(k):v for k,v in cache.items()},open(RESULTS/'fig6_map.json','w')); print(len(cache))


if __name__ == '__main__':
    main()
