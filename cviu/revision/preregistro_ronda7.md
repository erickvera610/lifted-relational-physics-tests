# Preregistro · Ronda 7 (respuesta a la ronda 2 del editor de CVIU)

Fecha: 14 de diciembre de 2026. Escrito antes de generar los datos.

**Datos.** Tres réplicas nuevas con semillas base 8026, 9026 y 10026. Mismo script de generación (`experimento_cviu.py`, sin cambios), mismos conjuntos y las mismas cuatro condiciones de observación. Total: 9.000 videos. Las réplicas 5026, 6026 y 7026 no se usan para confirmar nada en esta ronda. La 5026 sirvió para desarrollar v2.

**Métodos.** v1 (propuesta original, sin cambios) y v2 (`metodo_v2.py`, fijado antes de generar los datos): profundidad por área con corrección fuera de eje, curvatura de profundidad compartida y estadístico lateral con error estándar coherente. Calibración conforme con α = 0,05 en ctrl_cal. Si la segmentación falla, el video se excluye como en la ronda 6.

**Ruido del instrumento.**
- σ̂, sin verdad: raíz media cuadrática del residuo de log Ẑ frente a su ajuste cuadrático, con corrección por grados de libertad.
- σ, con verdad: desviación de log Ẑ − log Z sin la media de cada objeto.
- Instrumento equivalente: Z_verdadera · exp(σ̂ · N(0, 1)) independiente por cuadro, con los centroides medidos de esa misma condición, aplicando el estadístico v2.

**Predicciones** (medias de las tres réplicas salvo que se diga otra cosa):
- P25. v2 tiene falsas alarmas transferidas ≤ 0,10 en las cuatro condiciones y ≤ 0,12 en cada réplica.
- P26. v2 tiene más AUROC libre que v1 en las cuatro condiciones.
- P27. Con `mask` y `seg`, v2 tiene AUROC libre ≥ 0,95 y detección en camuflaje ≥ 0,95.
- P28. Con `deg`, v2 tiene AUROC libre ≥ 0,73.
- P29. En cada condición, σ̂ queda dentro de ±25 % de σ.
- P30. En cada condición, la AUROC libre de v2 con el instrumento equivalente queda a ±0,06 de la AUROC real de v2. Si se cumple, el ruido por cuadro del instrumento explica la pérdida de potencia.
- P31. La corrección de primer orden tiene falsas alarmas transferidas > 0,15 en las cuatro condiciones.
- P32. Las pruebas en píxeles (Principia y ajuste cuadrático) tienen falsas alarmas transferidas > 0,30 en las cuatro condiciones y en cada réplica.

**Análisis exploratorio:** curva de AUROC de v2 frente a σ, con el instrumento equivalente en σ ∈ {0; 0,01; 0,02; 0,03; 0,05; 0,08; 0,12}, que se usa para la regla práctica.
