#!/usr/bin/env python3
"""Diagnóstico exploratorio (solo réplica 5026 = datos de desarrollo): ¿de dónde viene la pérdida de potencia
con degradación? Se combinan centroides y profundidades medidas o verdaderas, y se prueban variantes del
estimador del error estándar y del instrumento de profundidad."""
import io, sys, pathlib
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); import analisis_cviu as A

W, H = 320, 240


def depth_minor(M):
    lam = 0.5*(M[..., 3] + M[..., 4]) - np.sqrt(0.25*(M[..., 3] - M[..., 4])**2 + M[..., 5]**2) - 1/12
    return 1/(2*np.sqrt(np.clip(lam, 1e-6, None)))


def depth_area_corr(M, x, y):
    r = np.sqrt(M[..., 2]/np.pi); f = float(W)
    cosphi = 1/np.sqrt(1 + ((x - W/2)**2 + (y - H/2)**2)/f**2)
    return 1/(r*np.sqrt(cosphi))


def stat(x, y, Z, WACC, HAT, se_mode="raw", Zraw=None):
    lift = lambda Zz: np.stack([Zz*(x - W/2)/W, Zz*(y - H/2)/W, Zz], -1)
    Zs = np.einsum("st,vtb->vsb", HAT, Z)
    aL = np.einsum("t,vtbd->vbd", WACC, lift(Zs))
    Lb = lift(Z if se_mode == "raw" else Zs)
    e = Lb - np.einsum("st,vtbd->vsbd", HAT, Lb)
    T = x.shape[1]; se = np.sqrt((e**2).sum(1)/(T - 3))*np.linalg.norm(WACC)
    return np.sqrt((((aL[:, 0] - aL[:, 1])**2)/(se[:, 0]**2 + se[:, 1]**2 + 1e-30)).sum(-1))


def main(cond="deg", path="datos_5026.npz"):
    z = np.load(path); meta = pd.read_json(io.StringIO(str(z["meta"]))); meta["valid"] = meta.kappa.eq(1.0)
    M = z[cond]; Mm = z["mask"]; PC = z["PC"]; keep = ~np.isnan(M).any((1, 2, 3))
    M, Mm, PC, meta = M[keep], Mm[keep], PC[keep], meta[keep].reset_index(drop=True)
    T = M.shape[1]; WACC, HAT = A.mats(T)
    x, y = M[..., 0], M[..., 1]; xm, ym = Mm[..., 0], Mm[..., 1]
    Ztrue = PC[..., 2]
    Zb = depth_minor(M); Zbm = depth_minor(Mm); Za = depth_area_corr(M, x, y)
    Zgeo = np.sqrt(Zb*Za)
    variants = {
        "propuesta (medido)": stat(x, y, Zb, WACC, HAT),
        "centroides medidos + Z verdadera": stat(x, y, Ztrue, WACC, HAT),
        "centroides exactos + Z medida": stat(xm, ym, Zb, WACC, HAT),
        "Z de máscara exacta + centroides medidos": stat(x, y, Zbm, WACC, HAT),
        "EE con profundidad suavizada": stat(x, y, Zb, WACC, HAT, "smooth"),
        "Z por área con corrección fuera de eje": stat(x, y, Za, WACC, HAT),
        "Z por área corregida, EE suavizado": stat(x, y, Za, WACC, HAT, "smooth"),
        "Z media geométrica eje menor y área": stat(x, y, Zgeo, WACC, HAT),
        "Z media geométrica, EE suavizado": stat(x, y, Zgeo, WACC, HAT, "smooth"),
    }
    df = pd.concat([meta, pd.DataFrame(variants)], axis=1)
    rows = [dict(variante=m, **{k: round(v, 3) for k, v in A.metrics(df, m).items() if k != "n_valid_libre"}) for m in variants]
    # ruido del instrumento: desviación de log Z medido respecto a log Z verdadero (sin la media por objeto)
    for nm, Zx in [("eje menor", Zb), ("área corregida", Za), ("media geométrica", Zgeo)]:
        d = np.log(Zx) - np.log(Ztrue); d = d - d.mean(1, keepdims=True)
        print(f"ruido por cuadro de log Z, {nm}: {d.std():.4f}")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
