"""Separa sesgo medio y dispersión horaria del modelo y de PVSPEC en Golden, y cambia la escala de la medición.

Ejecuta una copia en memoria de `validate_ground.py` que guarda las series horarias; escribe en una carpeta temporal
y no toca `results/`. Uso: python3 revision/pvspec2_bias_check.py > results/pvspec2_bias_check.txt
"""
import sys, tempfile; from pathlib import Path
A=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(A)); import numpy as np
src=(A/'validate_ground.py').read_text().split('if __name__')[0].replace('Path(__file__).resolve().parent',f'Path({str(A)!r})')
k="        for k in sq:\n            if k != \"model\":"; assert src.count(k)==1
src=src.replace(k,"        DUMP[t]=dict(v={**ours,**std[t]},m=m_h,w=w_all,wk=day,q=tot_w/ghi_m)\n"+k)
g=dict(DUMP={},__name__='x'); exec(src,g); g['run'](A/'data',Path(tempfile.mkdtemp()))
for t in('cSi','g175'):
    D=g['DUMP'][t];m,w=D['m'],D['w'];wk=np.unique(D['wk']);r=np.random.default_rng(1)
    c=np.array([np.bincount(r.integers(0,len(wk),len(wk)),minlength=len(wk)) for _ in range(4000)])
    ad=lambda x:np.array([x[D['wk']==k].sum() for k in wk])
    def sd(k,s=1.):
        e=D['v'][k]-m*s; a,b,d=ad(w*e),ad(w*e*e),ad(w)
        f=lambda C:(np.sqrt(C@b/(C@d)),np.sqrt(C@b/(C@d)-(C@a/(C@d))**2),C@a/(C@d))
        return f(np.ones(len(wk))),f(c)
    M=sd('model')
    for k in('model','uncorrected','pvspec','pvspec2'):
        P=sd(k); print(t,k,'rmse %.4f sd %.4f bias %.4f'%P[0],'modelo/k-1 sin sesgo %.3f'%(M[0][1]/P[0][1]-1),np.percentile(M[1][1]/P[1][1]-1,[2.5,97.5]).round(3))
    for s in(1,1.0025,1.005,1.01,1.02):
        x,y=sd('model',s),sd('pvspec2',s); print('  medición x',s,'rmse modelo %.4f pvspec2 %.4f'%(x[0][0],y[0][0]),'cambio',round(x[0][0]/y[0][0]-1,3),np.percentile(x[1][0]/y[1][0]-1,[2.5,97.5]).round(3))
