"""Метод порівняння: ієрархічний надлишок з кусково-лінійним базисом (1D).
Вузли рівня l мають крок (b-a)/2^l. Надлишок нового вузла - різниця значення і
лінійної інтерполяції за вузлами попередніх рівнів. Нащадки вузла додаються, якщо
|надлишок|/max|f| > tol.
Джерело методу: Ma X., Zabaras N., J. Comput. Phys. 2009, 228(8), 3084-3113.
Перші три рівні заповнюються повністю."""
import numpy as np
class Surplus:
    def __init__(self,f,a,b,tol,nmax=5000):
        self.f,self.a,self.b,self.tol,self.nmax=f,a,b,tol,nmax
    def run(self):
        a,b=self.a,self.b
        X=[a,b]; Y=list(self.f(np.array(X)))
        front=[(0.5*(a+b),1)]
        while front and len(X)<self.nmax:
            xs=np.array([p for p,_ in front]); o=np.argsort(X)
            interp=np.interp(xs,np.array(X)[o],np.array(Y)[o])
            ys=self.f(xs); sc=max(np.max(np.abs(Y)),np.max(np.abs(ys)),1e-300)
            new=[]
            for (x,l),y,yi in zip(front,ys,interp):
                X.append(x); Y.append(y)
                if l<3 or abs(y-yi)/sc>self.tol:
                    h=(b-a)/2**(l+1)
                    for c in (x-h,x+h):
                        if a<c<b: new.append((c,l+1))
            front=new[:max(0,self.nmax-len(X))]
        self.x,self.y=X,Y; return self
