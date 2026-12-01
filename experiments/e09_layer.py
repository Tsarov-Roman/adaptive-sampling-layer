"""Шар з отвором під гармонічним тиском, відрізок півтовщини [1; 5,5]:
табл. 6 (cov), табл. 4 для шару (cmp), табл. 7 (q), рис. 5 (bud).
Значення з 64 вузлами беруться з кешу; без кешу один розрахунок триває близько 0,15 с."""
import json, numpy as np
from sampling.problems import Cached, _layer_args
from sampling.adapt import Coverage, actual_error, uniform_needed_bisect
from sampling.compare import compare
from sampling.paths import DATA, RESULTS
from experiments.e08_pilot import pilot


def main():
    D=np.load(DATA/'ref_layer.npy'); Dd=np.load(DATA/'ref_dense.npy')
    A=np.r_[D[(D[:,0]>=1)&(D[:,0]<=5.5)],Dd]; A=A[np.argsort(A[:,0])]
    tc,ref,lo=A[:,0],A[:,1],A[:,2]
    print('control',len(tc),'bias max',np.max(np.abs(lo-ref))/np.max(np.abs(ref)))
    f64=Cached(_layer_args,DATA/'cache_layer_n64.json',(1.0,64))
    nu=pilot(); out={}
    def unif(t): 
        xu=np.linspace(1,5.5,2049); eu=actual_error(xu,f64(xu),tc,ref)
        return uniform_needed_bisect(f64,1.0,5.5,t,tc,ref,nmax=2049) if eu<=t else None
    res=[]
    for s in (1,4,8):
      for eps in (1e-2,1e-3):
        c=Coverage(f64,1.0,5.5,eps,s=s,nmax=600,nu=nu).run(); ea=actual_error(c.x,c.y,tc,ref)
        Nr=unif(ea); xs=np.sort(c.x)
        res.append(dict(s=s,eps=eps,Na=c.n,ea=ea,Nr=Nr,near=float(np.mean(np.abs(xs-np.pi)<0.25)))); print(res[-1]); 
    out['cov']=res
    xu=np.linspace(1,5.5,2049); print('uniform2049',actual_error(xu,f64(xu),tc,ref))
    out['cmp']=compare(f64,1.0,5.5,tc,ref,(1e-2,1e-3,1e-4),unif,nmax=1500); print(out['cmp']); 
    q=[]
    for qq in (0,1,3,10,30):
        c=Coverage(f64,1.0,5.5,1e-6,s=4,nmax=600,nu=(nu if qq else 0),q=max(qq,1)).run()
        q.append(dict(q=qq,N=c.n,ea=actual_error(c.x,c.y,tc,ref),e64=actual_error(c.x,c.y,tc,lo),stop=c.stopped)); print(q[-1])
    out['q']=q
    bud=[]
    for B in (15,25,40,60,90,130,180,250):
        c=Coverage(f64,1.0,5.5,1e-12,s=1,nmax=B,batch=max(1,B//10)).run(200)
        xu=np.linspace(1,5.5,B); bud.append(dict(B=B,adapt=actual_error(c.x,c.y,tc,ref),unif=actual_error(xu,f64(xu),tc,ref))); print(bud[-1])
    out['bud']=bud
    json.dump(out,open(RESULTS/'e09_layer.json','w'),indent=0)


if __name__ == '__main__':
    main()
