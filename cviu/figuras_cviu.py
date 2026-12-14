#!/usr/bin/env python3
"""Figuras del manuscrito para CVIU. Lee resultados/ (de analisis_cviu.py) y datos_5026.npz."""
import io, pathlib, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent; RES = HERE / "resultados"; FIG = HERE / "manuscrito" / "figuras"; FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE)); import analisis_cviu as A

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False, "font.family": "DejaVu Sans"})
STY = {  # color, marcador, etiqueta en inglés
    "Principia (píxeles, extremos)": ("#f47230", "s", "Image-plane (Principia-style)"),
    "Píxeles (ajuste cuadrático)": ("#f2a600", "o", "Image-plane, quadratic fit"),
    "Corrección de primer orden": ("#00b894", "^", "First-order depth rescaling"),
    "Propuesta (3D studentizada, eje menor)": ("#257de0", "D", "Lifted, studentized (ours)"),
    "Oráculo 3D": ("#191919", "x", "3D oracle (true depth)"),
}
COND_EN = {"mask": "Exact masks", "seg": "RGB segmentation", "deg": "Blur + noise + JPEG 50", "low": "Half resolution + JPEG 60"}


def fig_perspective():
    z = np.load(HERE / "datos_5026.npz"); meta = pd.read_json(io.StringIO(str(z["meta"])))
    sel = (meta.set.eq("wild_test") & meta.kappa.eq(1.0)).values | (meta.set.eq("wild_cal")).values
    M = z["mask"][sel]; PC = z["PC"][sel]; T = M.shape[1]; WACC, HAT = A.mats(T)
    acc = lambda S: np.einsum("t,vtbd->vbd", WACC, S)
    x, y = M[..., 0], M[..., 1]
    lam = 0.5*(M[..., 3] + M[..., 4]) - np.sqrt(0.25*(M[..., 3] - M[..., 4])**2 + M[..., 5]**2) - 1/12
    Zb = 1/(2*np.sqrt(lam)); Zs = np.einsum("st,vtb->vsb", HAT, Zb)
    ap = np.linalg.norm(acc(np.stack([x, y], -1)), axis=-1)
    aL = np.linalg.norm(acc(np.stack([Zs*(x-160)/320, Zs*(y-120)/320, Zs], -1)), axis=-1)
    Zt = PC[..., 2].mean(1); lz = np.log(Zt[:, 1]/Zt[:, 0])
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    ax.scatter(lz, np.log(ap[:, 0]/ap[:, 1]), s=6, c="#f47230", marker="o", alpha=0.5, lw=0, label="Image plane")
    ax.scatter(lz, np.log(aL[:, 0]/aL[:, 1]), s=6, c="#257de0", marker="D", alpha=0.5, lw=0, label="Lifted (ours)")
    g = np.linspace(lz.min(), lz.max(), 10)
    ax.plot(g, g, "--", c="#666666", lw=1, label="Theory, image plane (slope 1)"); ax.plot(g, 0*g, ":", c="#191919", lw=1, label="Theory, lifted (slope 0)")
    b1 = np.polyfit(lz, np.log(ap[:, 0]/ap[:, 1]), 1)[0]; b2 = np.polyfit(lz, np.log(aL[:, 0]/aL[:, 1]), 1)[0]
    ax.set_xlabel("log(Z₂/Z₁), true depth ratio"); ax.set_ylabel("log(|a₁|/|a₂|)")
    ax.set_title(f"Valid unconstrained videos (n = {sel.sum():,})\nfitted slopes: image plane {b1:.3f}, lifted {b2:.3f}".replace("-", "\u2212"), fontsize=8)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, markerscale=2)
    fig.tight_layout(); fig.savefig(FIG / "fig1_perspective.png", dpi=300); plt.close(fig)
    return b1, b2, int(sel.sum())


def fig_transfer():
    R = pd.read_csv(RES / "metricas_por_replica.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    conds = list(COND_EN)
    for ax, metric, title in zip(axs, ["fpr_transferida", "auroc_libre", "deteccion_camuflaje"],
                                 ["Transferred false-alarm rate\n(α = 0.05)", "AUROC,\nunconstrained scenes", "Detection of\ncamouflaged violations"]):
        for j, (m, (col, mk, lab)) in enumerate(STY.items()):
            for i, c in enumerate(conds):
                v = R[(R.condicion == c) & (R.metodo == m)][metric].values
                yy = i + (j - 2)*0.13
                ax.plot(v, [yy]*len(v), mk, ms=3.2, color=col, alpha=0.45, mew=0.8)
                ax.plot([v.mean()], [yy], mk, ms=5.5, color=col, mew=1.2, label=lab if i == 0 else None)
        if metric == "fpr_transferida":
            ax.axvline(0.05, ls="--", c="#666666", lw=0.8)
        ax.set_xlim(-0.03, 1.03); ax.set_title(title, fontsize=7.5)
    axs[0].set_yticks(range(len(conds))); axs[0].set_yticklabels([COND_EN[c] for c in conds]); axs[0].invert_yaxis()
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, fontsize=7)
    fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(FIG / "fig2_transfer.png", dpi=300); plt.close(fig)


STY7 = dict(STY); STY7.pop("Píxeles (ajuste cuadrático)")
STY7 = {**{k: v for k, v in STY7.items() if not k.startswith("Propuesta")},
        "Propuesta (3D studentizada, eje menor)": ("#6a4ce2", "v", "Lifted v1 (minor axis)"),
        "v2": ("#257de0", "D", "Lifted v2 (ours)")}


def fig_transfer7():
    R = pd.read_csv(HERE / "resultados_r7" / "metricas_r7.csv"); conds = list(COND_EN); n = len(STY7)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True)
    for ax, metric, title in zip(axs, ["fpr_transferida", "auroc_libre", "deteccion_camuflaje"],
                                 ["Transferred false-alarm rate\n(α = 0.05)", "AUROC,\nunconstrained scenes", "Detection of\ncamouflaged violations"]):
        for j, (m, (col, mk, lab)) in enumerate(STY7.items()):
            for i, c in enumerate(conds):
                v = R[(R.condicion == c) & (R.metodo == m)][metric].values; yy = i + (j - (n-1)/2)*0.14
                ax.plot(v, [yy]*len(v), mk, ms=3, color=col, alpha=0.4, mew=0.8)
                ax.plot([v.mean()], [yy], mk, ms=5.5, color=col, mew=1.2, label=lab if i == 0 else None)
        if metric == "fpr_transferida":
            ax.axvline(0.05, ls="--", c="#666666", lw=0.8)
        ax.set_xlim(-0.03, 1.03); ax.set_title(title, fontsize=7.5)
    axs[0].set_yticks(range(len(conds))); axs[0].set_yticklabels([COND_EN[c] for c in conds]); axs[0].invert_yaxis()
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, fontsize=7)
    fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(FIG / "fig2_transfer.png", dpi=300); plt.close(fig)


def fig_noise():
    C = pd.read_csv(HERE / "resultados_r7" / "curva_ruido_r7.csv").groupby("sigma").mean(numeric_only=True)
    R = pd.read_csv(HERE / "resultados_r7" / "metricas_r7.csv"); N = pd.read_csv(HERE / "resultados_r7" / "ruido_instrumento_r7.csv")
    fig, ax = plt.subplots(figsize=(3.4, 3.3))
    ax.plot(C.index, C.auroc_libre, "-", color="#257de0", marker="D", ms=4, lw=1.4, label="Equivalent instrument: AUROC")
    ax.plot(C.index, C.deteccion_camuflaje, "--", color="#257de0", marker="d", ms=4, lw=1, label="Equivalent instrument: camouflage")
    mks = {"mask": "o", "seg": "s", "deg": "^", "low": "v"}
    for c in COND_EN:
        s = N[N.condicion == c].sigma_sin_verdad.mean(); a = R[(R.condicion == c) & (R.metodo == "v2")].auroc_libre.mean()
        ax.plot([s], [a], mks[c], color="#191919", ms=6, mfc="white", mew=1.2)
        ax.annotate(COND_EN[c], (s, a), xytext=(6, -10 if c == "seg" else 3), textcoords="offset points", fontsize=7, color="#191919")
    ax.axvspan(0, 0.02, color="#e6e6e6", lw=0, zorder=0); ax.text(0.001, 0.12, "≤ 2 %:\nAUROC ≥ 0.92", fontsize=7, color="#666666")
    ax.set_xlabel("Per-frame RMS noise of log depth, σ̂"); ax.set_ylabel("AUROC / detection rate")
    ax.set_ylim(0.08, 1.04); ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1); ax.set_title("v2 AUROC vs depth-instrument noise\n(open markers: real pipeline, mean of 3 replicates)", fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "fig4_noise.png", dpi=300); plt.close(fig)


def fig_kappa():
    V = pd.read_csv(HERE / "resultados_r7" / "estadisticos_por_video_r7.csv.gz"); V = V[V.condicion == "mask"]
    fig, ax = plt.subplots(figsize=(3.4, 3.3)); ks = [0.6, 0.75, 0.9, 1.0, 1.1, 1.33, 1.67]
    for m, (col, mk, lab) in STY7.items():
        rates = []
        for s, d in V.groupby("semilla"):
            q = A.thr(d.loc[d.set.eq("wild_cal"), m].values, 0.05); wt = d[d.set.eq("wild_test")]
            rates.append([(wt.loc[np.isclose(wt.kappa, k), m] > q).mean() for k in ks])
        r = np.array(rates); ax.plot(range(len(ks)), r.mean(0), "-", marker=mk, color=col, ms=4, lw=1.4 if "ours" in lab else 1, label=lab)
    ax.set_xticks(range(len(ks))); ax.set_xticklabels([str(k) for k in ks]); ax.set_xlabel("κ, relative gravity of one object (1 = valid)")
    ax.set_ylabel("Flag rate"); ax.set_title("Unconstrained scenes, exact masks, in-regime threshold", fontsize=7.5)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2); fig.tight_layout(); fig.savefig(FIG / "fig3_kappa.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    print(fig_perspective()); fig_transfer7(); fig_noise(); fig_kappa(); print("ok")
