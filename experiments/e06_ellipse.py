"""Табл. 5: коефіцієнт концентрації напружень для еліптичного отвору залежно від
відношення півосей x = b/a на [0,1; 1]. Кількість вузлів на контурі береться з
відображення e05. Еталон: 1 + 2/x. Потребує results/e05_ellipse_map.json."""
import json, numpy as np
from sampling.problems import kt_ellipse
from sampling.adapt import Coverage, actual_error, uniform_needed
from sampling.paths import RESULTS


def main():
    lmax=json.load(open(RESULTS/'e05_ellipse_map.json'))['lmax']
    C=[int(k) for k in lmax]; 
    def nfor(x):
        lam=1/x
        for n in C:
            if lmax[str(n)] is not None and lam<=lmax[str(n)]+1e-12: return n
        return C[-1]
    calls={'n':0,'cost':0.0}
    def f(xs):
        out=[]
        for x in np.atleast_1d(xs):
            n=nfor(x); calls['n']+=1; calls['cost']+= (n/64)**2.4; out.append(kt_ellipse(x,n))
        return np.array(out)
    fex=lambda x: 1+2/np.asarray(x)
    a,b=0.1,1.0
    tc=a+(b-a)*(np.arange(200000)+0.37)/200000; fc=fex(tc)
    res=[]
    for s in (1,4):
      for eps in (1e-2,1e-3,1e-4,1e-5):
        c=Coverage(f,a,b,eps,s=s,nmax=2000).run()
        ea=actual_error(c.x,c.y,tc,fc)
        Nr=uniform_needed(fex,a,b,ea,tc,fc,nmax=20001)
        xs=np.sort(c.x)
        res.append(dict(s=s,eps=eps,Na=c.n,ea=ea,Nr=Nr,gain=Nr/c.n,stop=c.stopped,share_left=float(np.mean(xs<0.2))))
        print(res[-1])
    # окремо: параметризація через lam=a/b на [1,10] (лінійна залежність)
    lam_f=lambda l: f(1/np.asarray(l)); lex=lambda l: 1+2*np.asarray(l)
    tl=1+9*(np.arange(2000)+0.37)/2000
    for eps in (1e-2,1e-4):
        c=Coverage(lam_f,1,10,eps,s=4,nmax=2000).run(); ea=actual_error(c.x,c.y,tl,lex(tl))
        res.append(dict(param='lam',eps=eps,Na=c.n,ea=ea)); print(res[-1])
    json.dump(res,open(RESULTS/'e06_ellipse.json','w'),indent=0)


if __name__ == '__main__':
    main()
