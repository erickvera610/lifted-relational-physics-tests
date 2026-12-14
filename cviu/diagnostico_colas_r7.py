#!/usr/bin/env python3
"""Exploratorio (ronda 7): colas del error de profundidad del instrumento v2 (Sección 6.3 del artículo).

Uso: python diagnostico_colas_r7.py datos_8026.npz datos_9026.npz datos_10026.npz

Para cada condición de observación calcula el error de log Z del instrumento v2 respecto de la profundidad verdadera,
sin la media de cada objeto, e imprime su desviación absoluta mediana normalizada (x 1,4826, comparable a una
desviación estándar), su curtosis en exceso y su RMS, por réplica y en promedio.
"""
import pathlib, sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import metodo_v2 as V

CONDS = ["mask", "seg", "deg", "low"]


def main(paths):
    rows = []
    for p in paths:
        z = np.load(p)
        for c in CONDS:
            M = z[c]; k = ~np.isnan(M).any((1, 2, 3)); Zt = z["PC"][k][..., 2]
            d = np.log(V.depth_area_offaxis(M[k])) - np.log(Zt)
            d = (d - d.mean(1, keepdims=True)).ravel()
            rows.append(dict(datos=pathlib.Path(p).name, condicion=c,
                             mad_normalizada=1.4826 * np.median(np.abs(d - np.median(d))),
                             curtosis_exceso=((d - d.mean())**4).mean() / d.var()**2 - 3,
                             rms=np.sqrt((d**2).mean())))
    R = pd.DataFrame(rows)
    print(R.round(5).to_string(index=False))
    print("\nmedia de las réplicas:")
    print(R.groupby("condicion")[["mad_normalizada", "curtosis_exceso", "rms"]].mean().loc[CONDS].round(4).to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
