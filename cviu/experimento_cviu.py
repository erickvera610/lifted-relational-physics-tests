#!/usr/bin/env python3
"""Experimento ampliado para el envío a CVIU.

Renderiza los mismos cinco conjuntos de la ronda 5 (ctrl_cal, ctrl_test, wild_cal, wild_test, camo) con una
semilla nueva y guarda, para cada video, las medidas de la silueta de cada bola bajo cuatro condiciones de
observación:
  mask : máscaras exactas del renderizador (como en las rondas 3 a 5)
  seg  : segmentación por color desde el RGB limpio
  deg  : RGB degradado (desenfoque gaussiano sigma=1 px, ruido gaussiano sigma=3/255, JPEG calidad 50) y segmentación
  low  : RGB reducido a 160x120 y JPEG calidad 60, segmentación, medidas llevadas a la escala original
Uso:  python experimento_cviu.py --semilla 5026 --escala 1.0 --out datos_5026.npz
"""
import argparse, sys, time, pathlib
import numpy as np, pandas as pd, cv2
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import experimento_fisica_relacional as E

T = E.T
CONDS = ["mask", "seg", "deg", "low"]
HUE = {1: lambda h: (h <= 8) | (h >= 172), 2: lambda h: (h >= 98) & (h <= 115)}


def moments_from_mask(m):
    M = cv2.moments(m.astype(np.uint8), binaryImage=True)
    if M["m00"] < 1:
        return None
    return (M["m10"]/M["m00"], M["m01"]/M["m00"], M["m00"], M["mu20"]/M["m00"], M["mu02"]/M["m00"], M["mu11"]/M["m00"])


def segment(rgb, prev):
    """Devuelve las medidas de las dos bolas en un cuadro RGB. prev: centroides del cuadro anterior o None."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV); h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    out = []
    for k in (1, 2):
        m = (HUE[k](h) & (s >= 70) & (v >= 30)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
        if n <= 1:
            return None
        cand = range(1, n)
        if prev is None:
            j = max(cand, key=lambda c: st[c, cv2.CC_STAT_AREA])
        else:
            j = min(cand, key=lambda c: np.hypot(*(cen[c] - prev[k-1])) - 0.05*st[c, cv2.CC_STAT_AREA])
        comp = (lab == j).astype(np.uint8)
        # rellenar huecos (brillo especular sin saturación)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        fill = np.zeros_like(comp); cv2.drawContours(fill, cnts, -1, 1, thickness=-1)
        mm = moments_from_mask(fill)
        if mm is None:
            return None
        out.append(mm)
    return np.array(out)


def degrade(rgb, rng):
    x = cv2.GaussianBlur(rgb, (0, 0), 1.0).astype(np.float32) + rng.normal(0, 3, rgb.shape).astype(np.float32)
    x = np.clip(x, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(x, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 50])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def lowres(rgb):
    x = cv2.resize(rgb, (E.W // 2, E.H // 2), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(x, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 60])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def track(frames, scale=1.0):
    res = np.zeros((T, 2, 6)); prev = None
    for t in range(T):
        m = segment(frames[t], prev)
        if m is None:
            return None
        res[t] = m; prev = m[:, :2]
    res[..., 0:2] = (res[..., 0:2] + 0.5) * scale - 0.5 if scale != 1 else res[..., 0:2]
    res[..., 2] *= scale**2; res[..., 3:6] *= scale**2
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--semilla", type=int, required=True); ap.add_argument("--escala", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(); n = lambda k: max(10, int(round(k*a.escala)))
    K = E.KAPPAS
    sets = [("ctrl_cal", "ctrl", [None]*n(800)),
            ("ctrl_test", "ctrl", [None]*n(300) + [k for k in K for _ in range(n(50))]),
            ("wild_cal", "wild", [None]*n(800)),
            ("wild_test", "wild", [None]*n(300) + [k for k in K for _ in range(n(50))]),
            ("camo", "camo", [k for k in (0.6, 0.75, 1.33, 1.67) for _ in range(n(50))])]
    render = E.build_renderer(); rows = []; MEAS = {c: [] for c in CONDS}; PC = []; t0 = time.time()
    for si, (name, regime, klist) in enumerate(sets):
        rng = np.random.default_rng(a.semilla + si); rdeg = np.random.default_rng(a.semilla + 100 + si)
        for kap in klist:
            p, centers, Pc, xx, yy, meta = E.sample_scene2(rng, regime, kap)
            rgb, ids = render(p, centers)
            mm = E.measure(ids)
            obs = {"mask": mm,
                   "seg": track(rgb),
                   "deg": track(np.stack([degrade(f, rdeg) for f in rgb])),
                   "low": track(np.stack([lowres(f) for f in rgb]), scale=2.0)}
            fails = {}
            for c in CONDS:
                if obs[c] is None:
                    fails[c] = True; obs[c] = np.full((T, 2, 6), np.nan)
                else:
                    fails[c] = False
                MEAS[c].append(obs[c])
            rows.append(dict(set=name, regime=regime, **meta, **{f"fail_{c}": fails[c] for c in CONDS}))
            PC.append(Pc)
        print(f"[{a.semilla}] {name}: {len(klist)} videos ({time.time()-t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    np.savez_compressed(a.out, meta=df.to_json(), PC=np.array(PC), **{c: np.array(MEAS[c]) for c in CONDS})
    print(f"[{a.semilla}] listo en {time.time()-t0:.0f} s; fallos de segmentación:",
          {c: int(df[f'fail_{c}'].sum()) for c in CONDS}, flush=True)


if __name__ == "__main__":
    main()
