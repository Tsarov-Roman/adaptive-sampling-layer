"""Табл. 8: межі допустимості конфігурацій розв'язувача (кількість вузлів на контурі)
для еліптичного отвору; перевірка монотонності допустимості."""
import json, time, numpy as np
from sampling.problems import kt_ellipse
from sampling.paths import RESULTS


def main():
    C=[32,48,64,96,128,192,256,384,512]
    TAU=1e-8
    def err(n,lam):
        x=1.0/lam; ex=1+2*lam; return abs(kt_ellipse(x,n)-ex)/ex
    calls={'solves':0}
    def feas(n,lam): calls['solves']+=1; return err(n,lam)<=TAU
    def opt(lam):
        for n in C:
            if feas(n,lam): return n
        return None
    t=time.time()
    # 1) межі допустимості кожної конфігурації (істина) поділом навпіл, точність 1e-4
    lmax={}
    for n in C:
        lo,hi=1.0,10.0
        if feas(n,hi): lmax[n]=hi; continue
        if not feas(n,lo): lmax[n]=None; continue
        while hi-lo>1e-4:
            m=0.5*(lo+hi)
            if feas(n,m): lo=m
            else: hi=m
        lmax[n]=lo
    print('lmax',lmax,time.time()-t)
    # 2) перевірка монотонності допустимості на сітці
    grid=np.round(np.arange(1,10.0001,0.1),4); viol=0; E={}
    for lam in grid:
        row=[err(n,lam) for n in C]; E[str(lam)]=row
        ok=[e<=TAU for e in row]
        for i,n in enumerate(C):
            if ok[i] and lmax[n] is not None and lam>lmax[n]+1e-4: viol+=1
            if (not ok[i]) and lmax[n] is not None and lam<lmax[n]-1e-4: viol+=1
    print('violations',viol,time.time()-t)
    # 3) поділ навпіл за твердженням (кінці з різними конфігураціями)
    def bisect_map(tol, n0=5):
        cache={}
        def o(l):
            k=round(l,10)
            if k not in cache: cache[k]=opt(l)
            return cache[k]
        pts=list(np.linspace(1,10,n0)); [o(p) for p in pts]
        stack=[(pts[i],pts[i+1]) for i in range(len(pts)-1)]; bounds=[]
        while stack:
            a,b=stack.pop()
            if o(a)==o(b): continue
            if b-a<=tol: bounds.append((a,b,o(a),o(b))); continue
            m=0.5*(a+b); o(m); stack+= [(a,m),(m,b)]
        return len(cache), sorted(bounds)
    res={}
    for tol in (0.01,0.001):
        for n0 in (5,9):
            cnt,b=bisect_map(tol,n0); res[f'{tol}|{n0}']=dict(evals=cnt,found=len(b),maxerr=max(min(abs(lmax[bb[2]]-bb[0]),abs(lmax[bb[2]]-bb[1])) for bb in b))
    print(res)
    # рівномірна сітка
    def uni(step):
        g=np.arange(1,10+1e-9,step); ops=[opt(l) for l in g]; sw=sum(1 for i in range(len(g)-1) if ops[i]!=ops[i+1]); return len(g),sw
    true_sw=len([n for n in C if lmax[n] is not None and lmax[n]<10])
    print('true switches',true_sw)
    U={}
    for st in (0.5,0.25,0.1):
        U[str(st)]=uni(st); print(st,U[str(st)])
    json.dump(dict(lmax=lmax,viol=viol,res=res,uni=U,true_sw=true_sw,E=E,C=C,tau=TAU),open(RESULTS/'e05_ellipse_map.json','w'),indent=0)
    print('t',time.time()-t)


if __name__ == '__main__':
    main()
