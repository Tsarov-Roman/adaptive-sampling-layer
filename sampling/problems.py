"""Прикладні задачі: еліптичний отвір (плоска задача) і шар з отвором під гармонічним тиском."""
import os, json, numpy as np
from multiprocessing import Pool
from lsie.contour import circle, ellipse
from lsie.plane import PlaneHoleSolver, RemoteField
from lsie.dynamic import solve_pressure_problem

def kt_ellipse(x, n):
    """Коефіцієнт концентрації для еліпса з півосями 1 і x, розтяг уздовж y."""
    s=PlaneHoleSolver(ellipse(1.0,float(x),0.0,int(n)),RemoteField(1.0,0.0,np.pi/2)); s.solve()
    return float(s.stress_concentration())

def layer(h, om=1.0, n=64):
    """Найбільша амплітуда колового напруження на контурі отвору одиничного радіуса;
    h - півтовщина шару, om - частота, n - кількість вузлів на контурі, дві моди."""
    c=circle(1.0,int(n)); h=float(h)
    out=solve_pressure_problem(c,h=h,omega=float(om),nu=0.3,profile=lambda z:0.5*(1+np.cos(np.pi*z/h)),n_modes=2)
    return float(np.max(np.abs(out.sum(0))))

def _layer_args(a): return layer(*a)
def _kt_args(a): return kt_ellipse(*a)

class Cached:
    """Обчислення з кешем і лічильником повних розрахунків; пакетне виконання на 2 процесах."""
    def __init__(self, fn, path, extra=()):
        self.fn=fn; self.extra=tuple(extra); self.calls=0
        self.path=str(path); self.cache=json.load(open(path)) if os.path.exists(path) else {}
    def key(self,x): return '%.12g'%x
    def __call__(self, xs):
        xs=np.atleast_1d(xs); need=[x for x in xs if self.key(x) not in self.cache]
        need=list(dict.fromkeys(need))
        if need:
            with Pool(2) as p: vals=p.map(self.fn,[(x,)+self.extra for x in need])
            for x,v in zip(need,vals): self.cache[self.key(x)]=v
            json.dump(self.cache,open(self.path,'w'))
        self.calls+=len(xs)
        return np.array([self.cache[self.key(x)] for x in xs])
