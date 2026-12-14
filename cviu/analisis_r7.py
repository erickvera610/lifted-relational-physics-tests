#!/usr/bin/env python3
"""Análisis confirmatorio de la ronda 7. Uso: python analisis_r7.py datos_8026.npz datos_9026.npz datos_10026.npz"""
import io, sys, pathlib
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import analisis_cviu as A, metodo_v2 as V

OUT = pathlib.Path(__file__).resolve().parent / "resultados_r7"; OUT.mkdir(exist_ok=True)
CONDS = ["mask", "seg", "deg", "low"]; SIGMAS = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12]
KEEP = ["Principia (píxeles, extremos)", "Píxeles (ajuste cuadrático)", "Corrección de primer orden",
        "Propuesta (3D studentizada, eje menor)", "Oráculo 3D"]


def main(paths):
    rows, noise, curve, pervideo = [], [], [], []
    for p in paths:
        seed = int(pathlib.Path(p).stem.split("_")[1]); z = np.load(p)
        meta = pd.read_json(io.StringIO(str(z["meta"]))); meta["valid"] = meta.kappa.eq(1.0)
        for c in CONDS:
            M = z[c]; k = ~np.isnan(M).any((1, 2, 3)); Mk = M[k]; PC = z["PC"][k]; mk = meta[k].reset_index(drop=True)
            base = A.tests(Mk, PC)[KEEP]
            Z = V.depth_area_offaxis(Mk); Zt = PC[..., 2]
            sh, st = V.noise_gt_free(Z), V.noise_truth(Z, Zt)
            rng = np.random.default_rng(seed * 10 + CONDS.index(c))
            eq = V.q_lateral(Mk[..., 0], Mk[..., 1], V.shared_curvature_fit(Zt * np.exp(sh * rng.standard_normal(Zt.shape))))
            df = pd.concat([mk, base], axis=1).assign(**{"v2": V.statistic_v2(Mk), "v2 instrumento equivalente": eq})
            for m in list(KEEP) + ["v2", "v2 instrumento equivalente"]:
                rows.append(dict(semilla=seed, condicion=c, metodo=m, **A.metrics(df, m)))
            noise.append(dict(semilla=seed, condicion=c, sigma_sin_verdad=sh, sigma_con_verdad=st, excluidos=int((~k).sum())))
            if c == "mask":
                for s in SIGMAS:
                    q = V.q_lateral(Mk[..., 0], Mk[..., 1], V.shared_curvature_fit(Zt * np.exp(s * rng.standard_normal(Zt.shape))))
                    curve.append(dict(semilla=seed, sigma=s, **A.metrics(df.assign(q=q), "q")))
            pervideo.append(df[["set", "kappa", "valid", "v2"] + KEEP].assign(semilla=seed, condicion=c))
    R = pd.DataFrame(rows); N = pd.DataFrame(noise); C = pd.DataFrame(curve)
    R.to_csv(OUT / "metricas_r7.csv", index=False); N.to_csv(OUT / "ruido_instrumento_r7.csv", index=False)
    C.to_csv(OUT / "curva_ruido_r7.csv", index=False); pd.concat(pervideo).to_csv(OUT / "estadisticos_por_video_r7.csv.gz", index=False)
    pd.set_option("display.width", 250)
    cols = ["fpr_transferida", "fpr_controlado", "auroc_libre", "auroc_controlado", "deteccion_camuflaje"]
    for c in CONDS:
        print(f"\n=== {c} ===\n", R[R.condicion.eq(c)].groupby("metodo")[cols].agg(["mean", "std"]).round(3).to_string())
    print("\n=== ruido ===\n", N.groupby("condicion")[["sigma_sin_verdad", "sigma_con_verdad", "excluidos"]].mean().round(4))
    print("\n=== curva (mask, instrumento equivalente) ===\n", C.groupby("sigma")[["fpr_transferida", "auroc_libre", "deteccion_camuflaje"]].mean().round(3))
    # predicciones
    g = lambda c, m: R[(R.condicion == c) & (R.metodo == m)]
    v1 = "Propuesta (3D studentizada, eje menor)"
    print("\nP25", [(c, round(g(c, 'v2').fpr_transferida.mean(), 3), round(g(c, 'v2').fpr_transferida.max(), 3)) for c in CONDS])
    print("P26", [(c, round(g(c, 'v2').auroc_libre.mean(), 3), round(g(c, v1).auroc_libre.mean(), 3)) for c in CONDS])
    print("P27", [(c, round(g(c, 'v2').auroc_libre.mean(), 3), round(g(c, 'v2').deteccion_camuflaje.mean(), 3)) for c in ["mask", "seg"]])
    print("P28", round(g("deg", "v2").auroc_libre.mean(), 3))
    nm = N.groupby("condicion").mean(numeric_only=True)
    print("P29", [(c, round(nm.loc[c, 'sigma_sin_verdad'] / nm.loc[c, 'sigma_con_verdad'] - 1, 3)) for c in CONDS])
    print("P30", [(c, round(g(c, 'v2 instrumento equivalente').auroc_libre.mean() - g(c, 'v2').auroc_libre.mean(), 3)) for c in CONDS])
    print("P31", [(c, round(g(c, 'Corrección de primer orden').fpr_transferida.mean(), 3)) for c in CONDS])
    pix = R[R.metodo.isin(KEEP[:2])]; print("P32 mínimo", round(pix.fpr_transferida.min(), 3))


if __name__ == "__main__":
    main(sys.argv[1:])
