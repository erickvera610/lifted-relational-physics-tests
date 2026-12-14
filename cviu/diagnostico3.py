"""Exploratorio (réplica 5026): EE coherente con el estimador (lift con profundidad suavizada) en componentes laterales."""
import io, sys, numpy as np, pandas as pd
sys.path.insert(0, "."); import analisis_cviu as A
from diagnostico_deg import depth_minor, depth_area_corr
from diagnostico2 import shared_fit
W, H = 320, 240
def Qlat(x, y, Zs, WACC, HAT, extra=None):
    L = np.stack([Zs*(x-W/2)/W, Zs*(y-H/2)/W], -1)
    a = np.einsum("t,vtbd->vbd", WACC, L); e = L - np.einsum("st,vtbd->vsbd", HAT, L)
    T = x.shape[1]; v = (e**2).sum(1)/(T-3)*np.linalg.norm(WACC)**2
    if extra is not None: v = v + extra
    return np.sqrt((((a[:,0]-a[:,1])**2)/(v[:,0]+v[:,1]+1e-30)).sum(-1))
def run(cond, path):
    z=np.load(path); meta=pd.read_json(io.StringIO(str(z["meta"]))); meta["valid"]=meta.kappa.eq(1.0)
    M=z[cond]; keep=~np.isnan(M).any((1,2,3)); M=M[keep]; meta=meta[keep].reset_index(drop=True)
    T=M.shape[1]; WACC,HAT=A.mats(T); x,y=M[...,0],M[...,1]
    ind=lambda Z: np.einsum("st,vtb->vsb",HAT,Z)
    V={}
    for nm,Z in [("eje menor",depth_minor(M)),("área corr.",depth_area_corr(M,x,y))]:
        V[f"{nm}: lateral, EE coherente"]=Qlat(x,y,ind(Z),WACC,HAT)
        V[f"{nm}: lateral, EE coherente, curv. compartida"]=Qlat(x,y,shared_fit(Z,T),WACC,HAT)
    df=pd.concat([meta,pd.DataFrame(V)],axis=1)
    print(f"== {cond} ({path})")
    print(pd.DataFrame([dict(variante=m,**{k:round(v,3) for k,v in A.metrics(df,m).items() if k!='n_valid_libre'}) for m in V]).to_string(index=False))
if __name__=="__main__":
    for c in ["mask","seg","deg","low"]: run(c,"datos_5026.npz")
