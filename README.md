# Lifted, studentized relational physics tests for generated video: code, preregistrations and results

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25174865.svg)](https://doi.org/10.5281/zenodo.25174865)

Code, preregistrations and results for the article "Image-plane relational physics tests confound perspective with physics: a lifted, studentized test with conformal calibration, validated in simulation" by Erik Jose Vera Mercado and Johann Vera, submitted to *Computer Vision and Image Understanding*. The article text is not part of this repository.

The per-video measurements (`cviu/datos_<seed>.npz`, six files, about 91 MB) are not in this repository. They are in the companion dataset on Zenodo, https://doi.org/10.5281/zenodo.25174731, which also holds a copy of everything here.

## Contents

- `experimento_fisica_relacional.py`: ray tracer (C, compiled at run time) and the round 5 experiment (3,000 videos).
- `rondas_3_a_5/`: preregistrations of rounds 3 to 5, predictions, summary tables, per-video results of round 5, and an independent reproduction of round 5 (`resumen_reproduccion.csv`).
- `cviu/experimento_cviu.py`: rounds 6 and 7. Renders five sets per replicate and measures both silhouettes under four observation conditions (exact masks; RGB segmentation; blur + noise + JPEG 50; half resolution + JPEG 60).
- `cviu/metodo_v2.py`: the final test (v2).
- `cviu/analisis_cviu.py`, `cviu/analisis_r7.py`: confirmatory analyses of rounds 6 and 7.
- `cviu/diagnostico_deg.py`, `cviu/diagnostico2.py`, `cviu/diagnostico3.py`: exploratory diagnosis on the development replicate (seed 5026) that led to v2.
- `cviu/diagnostico_colas_r7.py`: heavy-tail diagnostic of the depth error in round 7 (Section 6.3 of the article): `python diagnostico_colas_r7.py datos_8026.npz datos_9026.npz datos_10026.npz`.
- `cviu/figuras_cviu.py`: figures of the article.
- `cviu/resultados/`, `cviu/resultados_r7/`: metrics per replicate, ablations, sensitivity, instrument noise and per-video statistics.
- `cviu/revision/`: preregistrations of rounds 6 and 7 and the SHA-256 fingerprints of code and preregistrations recorded before data generation. Check them with `sha256sum -c` from `cviu/`.

## A note on the preregistrations of rounds 6 and 7

The titles of `cviu/revision/preregistro_ronda6.md` and `cviu/revision/preregistro_ronda7.md` refer to rounds 1 and 2 "del editor de CVIU". These were internal review rounds carried out before the article was submitted; they are not reports from the journal. The files are kept unchanged so that their SHA-256 fingerprints still verify.

## Reproduce

Requires gcc, Python 3 with numpy, scipy, pandas, opencv-python and matplotlib. Tested with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5, OpenCV 5.1.0, Matplotlib 3.11.2 and GCC 13.3.0 on a 4-core Intel Xeon CPU (no GPU).

```
python experimento_fisica_relacional.py --escala 1.0          # round 5, about 10 min
cd cviu
python experimento_cviu.py --semilla 8026 --out datos_8026.npz # one replicate, about 17 min
python analisis_cviu.py datos_5026.npz datos_6026.npz datos_7026.npz
python analisis_r7.py datos_8026.npz datos_9026.npz datos_10026.npz
python figuras_cviu.py
```

To rerun the analyses without regenerating the data, download the six `.npz` files from the Zenodo dataset into `cviu/`. Use `--escala 0.05` for a quick test. Comments and column names are in Spanish.

## License

Code and data: Creative Commons Attribution 4.0 International (CC BY 4.0).

## How to cite

Please cite the version archived on Zenodo:

> Vera Mercado, E. J., & Vera, J. (2026). *Lifted, studentized relational physics tests for generated video: code, preregistrations and results* (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25174865

```bibtex
@software{vera_mercado_2026_25174865,
  author    = {Vera Mercado, Erik Jose and Vera, Johann},
  title     = {{Lifted, studentized relational physics tests for generated video: code, preregistrations and results}},
  year      = {2026},
  publisher = {Zenodo},
  version   = {1.0.0},
  doi       = {10.5281/zenodo.25174865},
  url       = {https://doi.org/10.5281/zenodo.25174865}
}
```

The DOI [10.5281/zenodo.25174864](https://doi.org/10.5281/zenodo.25174864) refers to all versions and always resolves to the latest one. The per-video measurements are cited through the dataset DOI, https://doi.org/10.5281/zenodo.25174731. `CITATION.cff` holds the same information for the "Cite this repository" button of GitHub.
