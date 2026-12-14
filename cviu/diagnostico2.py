"""Exploratorio (réplica 5026): curvatura de profundidad compartida bajo H0 y estadístico lateral."""
import io, sys, numpy as np, pandas as pd
sys.path.insert(0, "."); import analisis_cviu as A
from diagnostico_deg import depth_minor, depth_area_corr
W, H = 320, 240

def shared_fit(Z, T):
    t = np.arange(T, dtype=float)
    # columnas: [1_1, t_1, 1_2, t_2, t^2 compartido]
    X = np.zeros((2*T, 5)); X[:T,0]=1; X[:T,1]=t; X[T:,2]=1; X[T:,3]=t; X[:,4]=np.r_[t**2,t**2]
    Pm = np.linalg.pinv(X); y = np.concatenate([Z[:,:,0], Z[:,:,1]], 1)   # (V,2T)
    fit = y @ (X @ Pm).T
    return np.stack([fit[:, :T], fit[:, T:]], -1)

def stat_lat(x, y, Zs, Zraw, WACC, HAT, dims=(0,1)):
    lift = lambda Zz: np.stack([Zz*(x - W/2)/W, Zz*(y - H/2)/W, Zz], -1)
    aL = np.einsum("t,vtbd->vbd", WACC, lift(Zs))
    Lb = lift(Zraw); e = Lb - np.einsum("st,vtbd->vsbd", HAT, Lb)
    T = x.shape[1]; se = np.sqrt((e**2).sum(1)/(T-3))*np.linalg.norm(WACC)
    d = list(dims)
    return np.sqrt((((aL[:,0,d]-aL[:,1,d])**2)/(se[:,0,d]**2+se[:,1,d]**2+1e-30)).sum(-1))

def run(cond, path="datos_5026.npz"):
    z = np.load(path); meta = pd.read_json(io.StringIO(str(z["meta"]))); meta["valid"]=meta.kappa.eq(1.0)
    M = z[cond]; keep = ~np.isnan(M).any((1,2,3)); M=M[keep]; meta=meta[keep].reset_index(drop=True)
    T=M.shape[1]; WACC,HAT=A.mats(T); x,y=M[...,0],M[...,1]
    Zb=depth_minor(M); Za=depth_area_corr(M,x,y)
    ind = lambda Z: np.einsum("st,vtb->vsb", HAT, Z)
    V = {}
    for nm,Z in [("eje menor",Zb),("área corr.",Za)]:
        V[f"{nm}: propuesta original (3 ejes)"] = stat_lat(x,y,ind(Z),Z,WACC,HAT,(0,1,2))
        V[f"{nm}: independiente, lateral"] = stat_lat(x,y,ind(Z),Z,WACC,HAT,(0,1))
        V[f"{nm}: curvatura compartida, 3 ejes"] = stat_lat(x,y,shared_fit(Z,T),Z,WACC,HAT,(0,1,2))
        V[f"{nm}: curvatura compartida, lateral"] = stat_lat(x,y,shared_fit(Z,T),Z,WACC,HAT,(0,1))
    df = pd.concat([meta,pd.DataFrame(V)],axis=1)
    print(f"== {cond}")
    print(pd.DataFrame([dict(variante=m,**{k:round(v,3) for k,v in A.metrics(df,m).items() if k!='n_valid_libre'}) for m in V]).to_string(index=False))
for c in ["mask","seg","deg","low"]: run(c)
