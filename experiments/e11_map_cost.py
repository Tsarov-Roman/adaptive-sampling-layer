"""Табл. 9, п. 5.5: вартість побудови відображення «відношення півосей – кількість
вузлів на контурі» поділом навпіл з практичним критерієм допустимості і рівномірними сітками."""
import json, time, numpy as np
from sampling.problems import kt_ellipse
from sampling.paths import RESULTS


def main():
    C=[32,48,64,96,128,192,256,384,512,768]; TAU=1e-8
    K={}
    def k(n,l):
        key=(n,round(l,10))
        if key not in K: K[key]=kt_ellipse(1/l,n)
        return K[key]
    def feas_p(i,l):  # практичний критерій: порівняння з наступною конфігурацією
        a=k(C[i],l); b=k(C[i+1],l); return abs(a-b)/abs(b)<=TAU
    def feas_e(i,l): ex=1+2*l; return abs(k(C[i],l)-ex)/ex<=TAU
    def opt(l,feas):
        for i in range(len(C)-1):
            if feas(i,l): return i
        return None
    # час одного розв'язання для кожного n
    T={}
    kt_ellipse(0.3,32)
    for n in C:
        t=time.time(); kt_ellipse(0.3,n); T[n]=time.time()-t
    print('T',T)
    # межі за практичним критерієм (поділ навпіл) і за точним
    lim={}
    for nm,feas in (('p',feas_p),('e',feas_e)):
        L={}
        for i in range(len(C)-1):
            lo,hi=1.0,10.0
            if feas(i,hi): L[C[i]]=10.0; continue
            if not feas(i,lo): L[C[i]]=None; continue
            while hi-lo>1e-4:
                mid=0.5*(lo+hi)
                if feas(i,mid): lo=mid
                else: hi=mid
            L[C[i]]=lo
        lim[nm]=L; print(nm,L)
    # монотонність практичного критерію на сітці 0.1
    viol=0
    for l in np.round(np.arange(1,10.0001,0.1),4):
        for i in range(len(C)-1):
            ok=feas_p(i,l); Lm=lim['p'][C[i]]
            if Lm is None: continue
            if ok and l>Lm+1e-4: viol+=1
            if (not ok) and l<Lm-1e-4: viol+=1
    print('viol',viol)
    # вартість обчислення відображення в точці: розв'язання C[0..opt+1]
    def cost_point(l,feas):
        i=opt(l,feas); idx=range(0,(i if i is not None else len(C)-2)+2); return len(idx), sum(T[C[j]] for j in idx)
    def bisect(tol,feas):
        cache={}
        def o(l):
            kk=round(l,10)
            if kk not in cache: cache[kk]=opt(l,feas)
            return cache[kk]
        pts=list(np.linspace(1,10,5)); [o(p) for p in pts]
        st=[(pts[i],pts[i+1]) for i in range(4)]; b=[]
        while st:
            a,c=st.pop()
            if o(a)==o(c): continue
            if c-a<=tol: b.append((a,c,o(a))); continue
            m=0.5*(a+c); o(m); st+=[(a,m),(m,c)]
        solves=sum(cost_point(l,feas)[0] for l in cache); tt=sum(cost_point(l,feas)[1] for l in cache)
        return dict(points=len(cache),bounds=len(b),solves=solves,time=tt)
    res={}
    for tol in (0.01,0.001): res['bis%g'%tol]=bisect(tol,feas_p)
    for st in (0.5,0.25,0.01):
        g=np.arange(1,10+1e-9,st)
        # для кроку 0.01 вартість рахуємо за межами (без розв'язань у кожній точці)
        def idx(l):
            for i in range(len(C)-1):
                Lm=lim['p'][C[i]]
                if Lm is not None and l<=Lm+1e-9: return i
            return len(C)-3
        ops=[idx(l) for l in g]; sw=sum(1 for i in range(len(g)-1) if ops[i]!=ops[i+1])
        res['uni%g'%st]=dict(points=len(g),bounds=sw,solves=sum(i+2 for i in ops),time=sum(sum(T[C[j]] for j in range(i+2)) for i in ops))
    print(res)
    json.dump(dict(T=T,lim=lim,viol=viol,res=res),open(RESULTS/'e11_map_cost.json','w'),indent=0)


if __name__ == '__main__':
    main()
