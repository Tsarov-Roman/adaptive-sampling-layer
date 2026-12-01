"""Порівняння за найменшою кількістю розрахунків для цільової похибки (табл. 4)."""
import numpy as np
from .adapt import *
from .surplus import Surplus
def lin_err(x,y,tc,fc):
    o=np.argsort(x); return float(np.max(np.abs(np.interp(tc,np.array(x)[o],np.array(y)[o])-fc))/np.max(np.abs(fc)))
def nmin(runs,t):
    ok=[n for n,e in runs if e<=t]; return min(ok) if ok else None
def compare(f,a,b,tc,fc,targets,uni,nmax=5000):
    eps_grid=10**np.arange(-1,-8.01,-0.25)
    R={'ours':[], 'sur_lin':[], 'sur_cub':[]}
    for e in eps_grid:
        c=Coverage(f,a,b,e,s=4,nmax=nmax).run(); R['ours'].append((c.n,actual_error(c.x,c.y,tc,fc)))
        s=Surplus(f,a,b,e,nmax=nmax).run(); R['sur_lin'].append((len(s.x),lin_err(s.x,s.y,tc,fc))); R['sur_cub'].append((len(s.x),actual_error(s.x,s.y,tc,fc)))
    out={}
    for t in targets:
        out[str(t)]=dict(ours=nmin(R['ours'],t),sur_lin=nmin(R['sur_lin'],t),sur_cub=nmin(R['sur_cub'],t),uni=uni(t))
    return out
