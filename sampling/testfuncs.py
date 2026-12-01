"""Тестові залежності з особливістю в точці x0 на відрізку [0, 1]."""
import numpy as np


def make(cls, x0):
    if cls == 'пік': return lambda x: 1/(1+((x-x0)/0.02)**2)
    if cls == 'перехід': return lambda x: np.tanh((x-x0)/0.01)
    if cls == 'примежовий': return lambda x: np.exp(-x/0.01)+x   # без зсуву
    if cls == 'злам': return lambda x: np.sqrt(np.abs(x-x0))
    if cls == 'гладка': return lambda x: np.sin(2*np.pi*(x-x0))+x
    raise ValueError(cls)


# екземпляри, використані для рис. 1 і табл. 3, 4
FIXED = {'гладка': ('гладка', 0.0), 'пік': ('пік', 0.6), 'перехід': ('перехід', 0.4),
         'примежовий': ('примежовий', 0.0), 'злам': ('злам', 0.5371)}


def fixed():
    return {k: make(*v) for k, v in FIXED.items()}


# контрольна множина для тестових залежностей (200 000 точок, зсув 0,37)
def control(n=200000):
    return (np.arange(n)+0.37)/n
