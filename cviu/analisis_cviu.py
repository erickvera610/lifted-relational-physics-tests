#!/usr/bin/env python3
"""Análisis de la ronda 6: réplicas, condiciones de observación, ablaciones y sensibilidad.
Uso: python analisis_cviu.py datos_5026.npz datos_6026.npz datos_7026.npz
"""
import sys, io, pathlib
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu

W, H = 320, 240
OUT = pathlib.Path(__file__).resolve().parent / "resultados"; OUT.mkdir(exist_ok=True)
CONDS = ["mask", "seg", "deg", "low"]


def mats(T):
    k = np.arange(T, dtype=float); A = np.vstack([np.ones(T), k, k**2]).T; P = np.linalg.pinv(A)
    return 2 * P[2], A @ P


def Dstat(a):
    return np.linalg.norm(a[:, 0] - a[:, 1], axis=-1) / (np.linalg.norm(a[:, 0], axis=-1) + np.linalg.norm(a[:, 1], axis=-1))


def studentize(S, WACC, HAT):
    """S: (V,T,bola,dim). Devuelve Q con error estándar estimado por los residuos del ajuste cuadrático."""
    T = S.shape[1]; a = np.einsum("t,vtbd->vbd", WACC, S)
    e = S - np.einsum("st,vtbd->vsbd", HAT, S)
    se = np.sqrt((e**2).sum(1) / (T - 3)) * np.linalg.norm(WACC)
    return np.sqrt((((a[:, 0] - a[:, 1])**2) / (se[:, 0]**2 + se[:, 1]**2 + 1e-30)).sum(-1)), a


def tests(MEAS, PC, frames=None):
    if frames is not None:
        MEAS, PC = MEAS[:, frames], PC[:, frames]
    T = MEAS.shape[1]; WACC, HAT = mats(T)
    acc = lambda S: np.einsum("t,vtbd->vbd", WACC, S)
    x, y = MEAS[..., 0], MEAS[..., 1]
    mu20, mu02, mu11 = MEAS[..., 3], MEAS[..., 4], MEAS[..., 5]
    lam = 0.5*(mu20 + mu02) - np.sqrt(0.25*(mu20 - mu02)**2 + mu11**2) - 1/12.0
    Zb = 1 / (2*np.sqrt(np.clip(lam, 1e-6, None)))
    Za = 1 / np.sqrt(MEAS[..., 2] / np.pi)
    lift = lambda Z: np.stack([Z*(x - W/2)/W, Z*(y - H/2)/W, Z], -1)
    smooth = lambda Z: np.einsum("st,vtb->vsb", HAT, Z)
    apix = acc(np.stack([x, y], -1))
    F = (y[:, -1] - y[:, 0]) / (T - 1)**2
    Q, aL_raw = studentize(lift(Zb), WACC, HAT)                 # Q usa la trayectoria sin suavizar para el EE
    aL = acc(lift(smooth(Zb)))
    # propuesta: diferencia con profundidad suavizada, EE con residuos de la elevación cuadro a cuadro (como ronda 5)
    Ln = lift(Zb); e = Ln - np.einsum("st,vtbd->vsbd", HAT, Ln)
    se = np.sqrt((e**2).sum(1)/(T - 3)) * np.linalg.norm(WACC)
    Qprop = np.sqrt((((aL[:, 0] - aL[:, 1])**2) / (se[:, 0]**2 + se[:, 1]**2 + 1e-30)).sum(-1))
    Qnosmooth = Q
    Qpix, _ = studentize(np.stack([x, y], -1), WACC, HAT)
    LnA = lift(Za); aLA = acc(lift(smooth(Za)))
    eA = LnA - np.einsum("st,vtbd->vsbd", HAT, LnA); seA = np.sqrt((eA**2).sum(1)/(T - 3)) * np.linalg.norm(WACC)
    QA = np.sqrt((((aLA[:, 0] - aLA[:, 1])**2) / (seA[:, 0]**2 + seA[:, 1]**2 + 1e-30)).sum(-1))
    Do = Dstat(acc(PC))
    return pd.DataFrame({
        "Principia (píxeles, extremos)": np.abs(F[:, 0] - F[:, 1]) / (np.abs(F[:, 0]) + np.abs(F[:, 1])),
        "Píxeles (ajuste cuadrático)": Dstat(apix),
        "Píxeles studentizada (sin elevar)": Qpix,
        "Corrección de primer orden": Dstat(apix * Zb.mean(1)[:, :, None]),
        "3D sin studentizar": Dstat(aL),
        "3D studentizada sin suavizar": Qnosmooth,
        "3D studentizada, área": QA,
        "Propuesta (3D studentizada, eje menor)": Qprop,
        "Oráculo 3D": np.where(Do < 1e-9, 0.0, Do),
    })


def thr(D, alpha):
    n = len(D); q = int(np.ceil((n + 1)*(1 - alpha))); return np.sort(D)[min(q, n) - 1]


def auroc(neg, pos):
    return mannwhitneyu(pos, neg, alternative="two-sided").statistic / (len(pos)*len(neg))


def metrics(df, m, alpha=0.05, cal_idx=None):
    cc = df.loc[df.set.eq("ctrl_cal"), m].values
    if cal_idx is not None:
        cc = cc[cal_idx]
    qc = thr(cc, alpha); qw = thr(df.loc[df.set.eq("wild_cal"), m].values, alpha)
    wt = df[df.set.eq("wild_test")]; ct = df[df.set.eq("ctrl_test")]; cm = df[df.set.eq("camo")]
    return dict(fpr_transferida=(wt.loc[wt.valid, m] > qc).mean(),
                fpr_controlado=(ct.loc[ct.valid, m] > qc).mean(),
                fpr_libre=(wt.loc[wt.valid, m] > qw).mean(),
                auroc_libre=auroc(wt.loc[wt.valid, m].values, wt.loc[~wt.valid, m].values),
                auroc_controlado=auroc(ct.loc[ct.valid, m].values, ct.loc[~ct.valid, m].values),
                deteccion_camuflaje=(cm[m] > qw).mean(),
                n_valid_libre=int(wt.valid.sum()))


def load(path):
    z = np.load(path, allow_pickle=False); meta = pd.read_json(io.StringIO(str(z["meta"])))
    meta["valid"] = meta.kappa.eq(1.0)
    return z, meta


def main(paths):
    rows, abl, sens, cal, fails, per_video = [], [], [], [], [], []
    for path in paths:
        z, meta = load(path); seed = int(pathlib.Path(path).stem.split("_")[1])
        for c in CONDS:
            bad = meta[f"fail_{c}"].values | np.isnan(z[c]).any((1, 2, 3))
            fails.append(dict(semilla=seed, condicion=c, fallos=int(bad.sum()), total=len(bad),
                              **{f"fallos_{s}": int(bad[meta.set.eq(s).values].sum()) for s in meta.set.unique()}))
            keep = ~bad
            for fr_name, fr in [("16 cuadros", None), ("8 cuadros", np.arange(0, 16, 2))]:
                if fr is not None and c != "mask":
                    continue
                df = pd.concat([meta[keep].reset_index(drop=True), tests(z[c][keep], z["PC"][keep], fr)], axis=1)
                for m in df.columns[len(meta.columns):]:
                    r = metrics(df, m)
                    rec = dict(semilla=seed, condicion=c, cuadros=fr_name, metodo=m, **r)
                    (rows if fr is None else abl).append(rec)
                    if c == "mask" and fr is None:
                        for al in (0.01, 0.05, 0.10):
                            sens.append(dict(semilla=seed, metodo=m, alpha=al, **metrics(df, m, al)))
                if c == "mask" and fr is None:
                    mprop = "Propuesta (3D studentizada, eje menor)"
                    rng = np.random.default_rng(seed); ncal = int(df.set.eq("ctrl_cal").sum())
                    for nc in (100, 200, 400, 800):
                        vals = [metrics(df, mprop, 0.05, rng.choice(ncal, min(nc, ncal), replace=False))["fpr_transferida"]
                                for _ in range(50 if nc < ncal else 1)]
                        cal.append(dict(semilla=seed, n_calibracion=nc, fpr_transferida_media=np.mean(vals),
                                        fpr_transferida_p95=np.percentile(vals, 95)))
                    per_video.append(df.assign(semilla=seed))
    R = pd.DataFrame(rows); A = pd.DataFrame(abl); S = pd.DataFrame(sens); C = pd.DataFrame(cal); Fl = pd.DataFrame(fails)
    R.to_csv(OUT / "metricas_por_replica.csv", index=False); A.to_csv(OUT / "ablacion_cuadros.csv", index=False)
    S.to_csv(OUT / "sensibilidad_alpha.csv", index=False); C.to_csv(OUT / "tamano_calibracion.csv", index=False)
    Fl.to_csv(OUT / "fallos_segmentacion.csv", index=False)
    pd.concat(per_video).to_csv(OUT / "estadisticos_por_video_mask.csv.gz", index=False)
    agg = R.drop(columns=["semilla", "cuadros"]).groupby(["condicion", "metodo"]).agg(["mean", "std"])
    agg.to_csv(OUT / "metricas_media_de.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    for c in CONDS:
        print(f"\n=== {c} (media de réplicas) ===")
        print(R[R.condicion.eq(c)].groupby("metodo")[["fpr_transferida", "fpr_controlado", "fpr_libre", "auroc_libre",
                                                         "auroc_controlado", "deteccion_camuflaje"]].mean().round(3))
    print("\n=== fallos ===\n", Fl.to_string(index=False))
    print("\n=== 8 cuadros (mask) ===\n", A.groupby("metodo")[["fpr_transferida", "auroc_libre", "deteccion_camuflaje"]].mean().round(3))
    print("\n=== alpha (propuesta) ===\n", S[S.metodo.str.startswith("Propuesta")].groupby("alpha")[["fpr_transferida", "fpr_controlado", "auroc_libre", "deteccion_camuflaje"]].agg(["mean", "std"]).round(3))
    print("\n=== calibración ===\n", C.groupby("n_calibracion").mean().round(3))
    print("\n=== por réplica (propuesta y Principia) ===\n",
          R[R.metodo.str.startswith(("Propuesta", "Principia"))][["semilla", "condicion", "metodo", "fpr_transferida", "fpr_controlado", "auroc_libre", "deteccion_camuflaje"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
