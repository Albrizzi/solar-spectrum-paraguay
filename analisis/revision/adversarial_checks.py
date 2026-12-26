"""Comprobaciones de REVISION_CLAUDE.md. Necesita sympy. Uso: python revision/adversarial_checks.py . (unos 30 s)"""
import sys; sys.path.insert(0,sys.argv[1])
import numpy as np, sympy as sp, model as M, sensitivity as Z, run_analysis as R
from analyse import crossing
L=M.LAM; W=M.W; s0=R.S['cSi']; C=M.CFG; g=-C['pv']['gamma_per_K']; eta=.2
# algebra: ec.1 frente a EDO; derivada pi
t,g1,g2,rho,x=sp.symbols('t g1 g2 rho x',positive=True); k=sp.sqrt(g1**2-g2**2)
# F' = -g1 F + g2 U ; U' = g1 U - g2 F (x hacia abajo), U(t)=rho F(t), F(0)=1
T=1/(sp.cosh(k*t)+(g1-rho*g2)*sp.sinh(k*t)/k)
y=t-x; Fx=T*(sp.cosh(k*y)+(g1-rho*g2)*sp.sinh(k*y)/k); Ux=T*(rho*sp.cosh(k*y)+(g2-rho*g1)*sp.sinh(k*y)/k)
v={g1:1.3,g2:.2,rho:.15,t:3.,x:1.1}
print('EDO F',sp.N((sp.diff(Fx,x)+g1*Fx-g2*Ux).subs(v)),'U',sp.N((sp.diff(Ux,x)-g1*Ux+g2*Fx).subs(v)),'BC',sp.N(Fx.subs(x,0).subs(v)),sp.N((Ux-rho*Fx).subs(x,t).subs(v)))
d=Z.sample(30000,C['seed']+7); h=R.inputs(d); par=d.ALLSKY_SFC_PAR_TOT.to_numpy(float)
sm=M.Spectra(); b,df,info=sm(h); b,df,*_=M.project(b,df,par); E=M.tilt(b,df,h['zen'],h['aoi'],M.ground_albedo(),23.)
G=W@E; Rt,f,tc=M.pv_state(G,h['ta'],h['ws']); J=(W*s0)@E; print('Tc ponderada',(tc*G).sum()/G.sum())
def rep(n,m,pv):
    ls=crossing(m); w=M.band_weights(ls,4000); print(f'{n:38s} l*={ls:.1f} perdida={-(w@m)/(W@pv)*100:.3f} beyond={w@E.sum(1)/G.sum()*100:.2f}')
A1=E@f
rep('base',s0*A1-E@(g*Rt*J),s0*A1)
# borde desplazado con Tc
import pvlib
sr=pvlib.spectrum.get_example_spectral_response(); xs=sr.index.to_numpy(float); ys=sr.to_numpy(); nrm=(s0[60]/np.interp(L[60],xs,ys))
lam=L[:,None]; sh=.293*(tc-25)
edge=lambda lo:np.where(lam>lo,1,0)
Sh=np.interp(np.clip(lam-sh,300,4000),xs,ys,right=0)*nrm; Sh=np.where(lam>1000,np.maximum(Sh,0),s0[:,None])
J2=(W[:,None]*Sh*E).sum(0); rep('borde desplazado',(Sh*E)@f-E@(g*Rt*J2),(Sh*E)@f); print('  dJ/J',J2.sum()/J.sum()-1)
# balance de calor: Tc=Ta+R'(sum a E - P), R'=R/(.93-.19)
for asub in (.9,.7,.5,.3):
    a=np.interp(L,[300,1100,1200,4000],[.93,.93,asub,asub]); Rp=Rt/(.93-eta*.95)
    # P=eta J (1-g(Ta+Rp(aE-P)-25)) lineal en P
    aE=(W*a)@E; c0=1-g*(h['ta']+Rp*aE-25); P=eta*J*c0/(1-eta*J*g*Rp)
    # dP/dE = [eta s phi - eta J g Rp a]/(1-eta J g Rp)
    den=1-eta*J*g*Rp; phi=1-g*(h['ta']+Rp*(aE-P)-25)
    m=eta*(s0*(E@(phi/den))-a*(E@(J*g*Rp/den))); rep(f'balance, a_sub={asub}',m,eta*s0*(E@phi))
# horas recortadas
def bands(E): return [round(float(M.band_weights(p,q)@E.sum(1)/(W@E.sum(1))*100),2) for p,q in((300,400),(400,700),(700,1100),(1100,4000))]
cl=info['clipped']; print('recortadas: horas',cl.mean(),'energia',G[cl].sum()/G.sum(),'bandas todas',bands(E),'sin ellas',bands(E[:,~cl]),'ellas',bands(E[:,cl]))
sc=M.Spectra(mode='clear'); b2,d2,_=sc(h); b2,d2,*_=M.project(b2,d2,par); E2=M.tilt(b2,d2,h['zen'],h['aoi'],M.ground_albedo(),23.); E3=np.where(cl,E2,E); print('  con forma despejada',bands(E3),'  target>1:',(cl).sum())
J3=(W*s0)@E3; print('  M',J.sum()/G.sum(),J3.sum()/G.sum())
# reparto: conjuntos generales por punto fijo desde arranques aleatorios
e=E[:,:6000]; ta,ws=h['ta'][:6000],h['ws'][:6000]; Rh=1/(25+6.84*ws); F=.92; chi=R.OPT; loss=F*3.8*(50-ta)
def val(th,w):
    p=th[:,None]*e; Gp=W@p; Jp=(W*s0)@p; q=np.maximum(F*((W*chi)@(e-p))-loss,0); return (eta*Jp*(1-g*(ta+Rh*Gp-25))).sum()+w*q.sum(),Jp,Gp,q
rng=np.random.default_rng(1)
for w in (.0805,.3,.33,.5,1.):
    best=[]
    for s in range(12):
        th=rng.integers(0,2,len(L)).astype(float) if s>1 else np.full(len(L),float(s)); V=val(th,w)[0]
        for it in range(200):
            _,Jp,Gp,q=val(th,w); D=eta*(s0*(e@(1-g*(ta+Rh*Gp-25)))-e@(g*Rh*Jp))-w*F*chi*(e@(q>0))
            nw=(D>0).astype(float); bad=np.where(nw!=th)[0]
            if len(bad)==0: break
            i=bad[np.argsort(-abs(D[bad]*W[bad]))][:max(1,len(bad)//3)]; t2=th.copy(); t2[i]=nw[i]; V2=val(t2,w)[0]
            if V2<=V:
                ok=False
                for j in i[:8]:
                    t2=th.copy(); t2[j]=nw[j]; V2=val(t2,w)[0]
                    if V2>V: ok=True; break
                if not ok: break
            th,V=t2,V2
        best.append((V,th))
    V,th=max(best,key=lambda z:z[0]); on=L[th>0]; bb=(-1,)
    for i in range(0,len(L),1):
        for j in range(max(i,60),len(L)) if L[i]<1200 else []:
            if L[j]>1300: break
            t3=((L>=L[i])&(L<=L[j])).astype(float)
            if (i%3==0): 
                vv=val(t3,w)[0]; bb=max(bb,(vv,L[i],L[j]))
    print('w',w,'general',V,'rango',(on.min(),on.max(),len(on)) if len(on) else 'vacio','contiguo',bool(len(on)==0 or np.ptp(np.where(th>0)[0])+1==len(on)),'mejor banda',bb, 'extremos',val(np.ones(len(L)),w)[0],val(np.zeros(len(L)),w)[0])
