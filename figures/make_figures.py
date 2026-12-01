"""Рисунки 1-6 статті (Times New Roman 14 pt, 300 dpi). Запуск з кореня:
python -m figures.make_figures"""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
plt.rcParams.update({'font.family':['Times New Roman','DejaVu Serif'],'font.size':14,'axes.titlesize':14,'axes.labelsize':14,
 'xtick.labelsize':14,'ytick.labelsize':14,'legend.fontsize':14,'mathtext.fontset':'custom','mathtext.rm':'Times New Roman',
 'mathtext.it':'Times New Roman:italic','axes.unicode_minus':False})
from sampling.paths import RESULTS, DATA, FIGURES
from sampling.testfuncs import make
C=str(RESULTS)+'/'; O=str(FIGURES)+'/'
def save(fig,name): fig.savefig(O+name+'.png',dpi=300,bbox_inches='tight'); plt.close(fig)
def comma(ax):
    import matplotlib.ticker as mt
    f=mt.FuncFormatter(lambda v,p: ('%g'%v).replace('.',',').replace('-','−'))
    ax.xaxis.set_major_formatter(f); ax.yaxis.set_major_formatter(f)

# Рис. 1 тестові залежності з вузлами
F1=json.load(open(C+'fig1_nodes.json'))
fs={'гладка':make('гладка',0.0),'пік':make('пік',0.6),'перехід':make('перехід',0.4),'примежовий':make('примежовий',0),'злам':make('злам',0.5371)}
names={'гладка':'а','пік':'б','перехід':'в','примежовий':'г','злам':'д'}
fig,axs=plt.subplots(3,2,figsize=(11,9)); axs=axs.ravel(); axs[-1].axis('off')
t=np.linspace(0,1,4001)
for ax,(k,f) in zip(axs,fs.items()):
    x=np.array(F1[k]); ax.plot(t,f(t),'k-',lw=1); ax.plot(x,f(x),'o',ms=3.5,mfc='white',mec='k')
    n=len(x); w='вузол' if n%10==1 and n%100!=11 else ('вузли' if n%10 in (2,3,4) and n%100 not in (12,13,14) else 'вузлів'); ax.set_title('%s – %d %s'%(names[k],n,w)); comma(ax)
[a.set_xlabel('Параметр') for a in axs[3:5]]; fig.tight_layout()
save(fig,'fig1')

# Рис. 2 частка невиконання і кількість вузлів від коефіцієнта запасу (злам)
d=json.load(open(C+'e01_safety_factor.json'))
fig,(a1,a2)=plt.subplots(1,2,figsize=(11,4.3))
S=[1,2,4,8]; mk={0.01:'o-',0.001:'s--',0.0001:'^:'}
lab={0.01:'вимога 10⁻²',0.001:'вимога 10⁻³',0.0001:'вимога 10⁻⁴'}
for e in (0.01,0.001,0.0001):
    a1.plot(S,[100*d[f'злам|{s}|5|{e}'][0] for s in S],mk[e],color='k',mfc='white',label=lab[e])
for cls,m,lb in (('гладка','o-','гладка'),('пік','s--','локальний пік'),('перехід','d-.','різкий перехід'),('злам','^:','злам')):
    base=d[f'{cls}|4|5|0.001'][1]
    a2.plot(S,[d[f'{cls}|{s}|5|0.001'][1]/base for s in S],m,color='k',mfc='white',label=lb)
a1.set_xscale('log',base=2); a2.set_xscale('log',base=2)
for a in (a1,a2): a.set_xticks(S); a.set_xticklabels([str(s) for s in S]); a.set_xlabel('Коефіцієнт запасу')
a1.set_ylabel('Частка невиконання, %'); a2.set_ylabel('Відносна кількість вузлів')
a1.legend(frameon=False); a2.legend(frameon=False)
a1.text(-0.18,1.02,'а',transform=a1.transAxes); a2.text(-0.18,1.02,'б',transform=a2.transAxes)
import matplotlib.ticker as mt
a2.yaxis.set_major_formatter(mt.FuncFormatter(lambda v,p:('%g'%v).replace('.',',')))
save(fig,'fig2')

# Рис. 6 відображення
m=json.load(open(C+'e05_ellipse_map.json')); lmax={int(k):v for k,v in m['lmax'].items()}
pts=json.load(open(C+'fig6_map.json'))
Cn=[32,48,64,96,128,192,256,384]
fig,(a1,a2)=plt.subplots(2,1,figsize=(9,8),sharex=True)
edges=[1.0]+[lmax[n] for n in Cn[:-1]]+[10.0]
for i,n in enumerate(Cn):
    a1.hlines(n,edges[i],edges[i+1],colors='k',lw=2)
for n in Cn[:-1]: a1.axvline(lmax[n],color='0.6',ls=':',lw=1)
a1.set_yscale('log',base=2); a1.set_yticks(Cn); a1.set_yticklabels([str(n) for n in Cn]); a1.set_ylabel('Вузлів контуру')
x=np.array(sorted(float(k) for k in pts)); y=[pts[str(v) if str(v) in pts else ('%r'%v)] for v in x] if False else None
xs=np.array([float(k) for k in pts]); ns=np.array([pts[k] for k in pts])
a2.plot(xs,ns,'o',ms=4,mfc='white',mec='k'); a2.set_yscale('log',base=2); a2.set_yticks(Cn); a2.set_yticklabels([str(n) for n in Cn])
for n in Cn[:-1]: a2.axvline(lmax[n],color='0.6',ls=':',lw=1)
a2.set_xlabel('Відношення більшої півосі до меншої'); a2.set_ylabel('Вузлів контуру')
for a,l in ((a1,'а'),(a2,'б')):
    a.text(0.01,0.9,l,transform=a.transAxes)
    a.xaxis.set_major_formatter(mt.FuncFormatter(lambda v,p:('%g'%v).replace('.',',')))
a1.minorticks_off(); a2.minorticks_off()
save(fig,'fig6')

# Рис. 3 а: еліпс (вузли за вимоги 1e-3, запас 4)  б: шар (заповнюється пізніше)

G=json.load(open(C+'fig3_nodes.json'))
R=np.array(G['ref'])
fig,axs=plt.subplots(3,1,figsize=(10,10))
xe=np.linspace(0.1,1,1000); x=np.array(G['ell'])
axs[0].plot(xe,1+2/xe,'k-',lw=1); axs[0].plot(x,1+2/x,'o',ms=4,mfc='white',mec='k')
axs[0].set_xlabel('Відношення меншої півосі до більшої'); axs[0].set_ylabel('Коефіцієнт концентрації')
m=R[:,0]<=5.5
axs[1].plot(R[m,0],R[m,1],'k-',lw=1); xl=np.array(G['lay']); axs[1].plot(xl,G['lay_y'],'o',ms=4,mfc='white',mec='k')
axs[1].axvline(np.pi,color='0.6',ls=':',lw=1)
axs[1].set_xlabel('Півтовщина шару'); axs[1].set_ylabel('Колове напруження')
axs[2].plot(R[:,0],R[:,1],'k-',lw=1); xs=np.array(G['sing'])
axs[2].plot(xs,np.interp(xs,R[:,0],R[:,1]),'|',ms=10,color='k')
axs[2].axvline(np.pi,color='0.6',ls=':',lw=1); axs[2].axvline(5.877382,color='0.6',ls=':',lw=1)
axs[2].set_xlabel('Півтовщина шару'); axs[2].set_ylabel('Колове напруження')
for a,l in zip(axs,'абв'):
    a.text(0.01,0.88,l,transform=a.transAxes); comma(a)
fig.tight_layout(); save(fig,'fig3')

B=json.load(open(C+'e09_layer.json'))['bud']
fig,ax=plt.subplots(figsize=(8,5))
ax.loglog([b['B'] for b in B],[b['adapt'] for b in B],'o-',color='k',mfc='white',label='адаптивно')
ax.loglog([b['B'] for b in B],[b['unif'] for b in B],'s--',color='k',mfc='white',label='рівномірно')
ax.axhline(2.64e-5,color='0.5',ls=':',lw=1)
ax.set_xlabel('Кількість повних розрахунків'); ax.set_ylabel('Фактична похибка'); ax.legend(frameon=False)
ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v,p:'%g'%v))
ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v,p:'10'+''.join('⁰¹²³⁴⁵⁶⁷⁸⁹'[int(c)] if c.isdigit() else '⁻' for c in str(int(round(np.log10(v))))) if v>0 else ''))
ax.set_xticks([15,25,40,60,90,130,180,250]); ax.minorticks_off()
save(fig,'fig5')


D=np.load(DATA/'ref_layer.npy'); h,r,l=D.T; m=h<=5.5
fig,ax=plt.subplots(figsize=(8,4.5))
ax.plot(h[m],(l-r)[m]/np.max(np.abs(r[m]))*1e5,'k-',lw=1.2)
ax.axvline(np.pi,color='0.6',ls=':',lw=1)
ax.set_xlabel('Півтовщина шару'); ax.set_ylabel('Відносна різниця, ×10⁻⁵'); comma(ax)
save(fig,'fig4')
