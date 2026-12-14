"""Método v2 (fijado antes de la ronda 7).

Cambios respecto de v1, motivados por el diagnóstico exploratorio en la réplica de desarrollo 5026:
  1. Profundidad relativa por área con corrección fuera de eje: Z = 1 / (sqrt(A/pi) * sqrt(cos phi)), donde
     cos phi = 1/sqrt(1 + r^2/f^2), r es la distancia del centroide al centro de la imagen y f = ancho de la imagen (supuesto).
  2. Curvatura de profundidad compartida: bajo H0 los dos objetos tienen la misma aceleración 3D y por tanto la misma Z''.
     Z_i(t) = c_i0 + c_i1 t + c t^2, ajustado por mínimos cuadrados conjuntamente.
  3. Estadístico lateral (x, y) con error estándar coherente: los residuos se calculan sobre la trayectoria elevada con
     la misma profundidad ajustada que se usa para estimar la aceleración.
"""
import numpy as np

W, H = 320, 240


def mats(T):
    k = np.arange(T, dtype=float); A = np.vstack([np.ones(T), k, k**2]).T; P = np.linalg.pinv(A)
    return 2 * P[2], A @ P


def depth_area_offaxis(M):
    x, y = M[..., 0], M[..., 1]; r = np.sqrt(M[..., 2] / np.pi)
    cosphi = 1 / np.sqrt(1 + ((x - W/2)**2 + (y - H/2)**2) / float(W)**2)
    return 1 / (r * np.sqrt(cosphi))


def shared_curvature_fit(Z):
    V, T, _ = Z.shape; t = np.arange(T, dtype=float)
    X = np.zeros((2*T, 5)); X[:T, 0] = 1; X[:T, 1] = t; X[T:, 2] = 1; X[T:, 3] = t; X[:, 4] = np.r_[t**2, t**2]
    Hm = X @ np.linalg.pinv(X); y = np.concatenate([Z[:, :, 0], Z[:, :, 1]], 1); f = y @ Hm.T
    return np.stack([f[:, :T], f[:, T:]], -1)


def q_lateral(x, y, Zs):
    T = x.shape[1]; WACC, HAT = mats(T)
    L = np.stack([Zs*(x - W/2)/W, Zs*(y - H/2)/W], -1)
    a = np.einsum("t,vtbd->vbd", WACC, L); e = L - np.einsum("st,vtbd->vsbd", HAT, L)
    v = (e**2).sum(1) / (T - 3) * np.linalg.norm(WACC)**2
    return np.sqrt((((a[:, 0] - a[:, 1])**2) / (v[:, 0] + v[:, 1] + 1e-30)).sum(-1))


def statistic_v2(M):
    Z = depth_area_offaxis(M)
    return q_lateral(M[..., 0], M[..., 1], shared_curvature_fit(Z))


def noise_gt_free(Z):
    """Ruido por cuadro de log Z sin conocer la verdad: RMS del residuo de log Z respecto de su ajuste cuadrático,
    corregido por grados de libertad. Devuelve el valor combinado de todos los objetos."""
    T = Z.shape[1]; _, HAT = mats(T); lz = np.log(Z); r = lz - np.einsum("st,vtb->vsb", HAT, lz)
    return float(np.sqrt((r**2).sum() / (r.shape[0] * r.shape[2] * (T - 3))))


def noise_truth(Z, Ztrue):
    d = np.log(Z) - np.log(Ztrue); d = d - d.mean(1, keepdims=True)
    return float(np.sqrt((d**2).mean()))
