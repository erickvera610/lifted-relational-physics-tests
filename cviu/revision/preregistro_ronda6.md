# Preregistro · Ronda 6 (respuesta a la ronda 1 del editor de CVIU)

Fecha: 14 de diciembre de 2026. Escrito antes de generar los datos.

**Datos.** Tres réplicas nuevas e independientes con semillas base 5026, 6026 y 7026. Mismos conjuntos y tamaños que la ronda 5 (800 de calibración por régimen; 300 válidos y 300 con violación por régimen de prueba; 200 de camuflaje). Total: 9.000 videos.

**Condiciones de observación** (script `experimento_cviu.py`, fijado antes de generar los datos):
- `mask`: máscaras exactas.
- `seg`: segmentación por tono y saturación desde el RGB limpio.
- `deg`: RGB con desenfoque gaussiano (σ = 1 px), ruido (σ = 3/255) y JPEG de calidad 50.
- `low`: RGB reducido a 160×120 con JPEG de calidad 60.

Si la segmentación falla en algún cuadro, el video se excluye de esa condición para todos los métodos, y se reporta la tasa de fallos.

**Método** (sin cambios desde la ronda 5): prueba 3D studentizada, profundidad relativa = 1/semieje menor, suavizado cuadrático, umbral conforme con α = 0,05 calibrado en ctrl_cal.

**Predicciones** (se evalúan en cada réplica y con la media de las réplicas):
- P18. Con `mask`, la propuesta tiene falsas alarmas transferidas ≤ 0,10 en las tres réplicas.
- P19. Con `seg` y `deg`, la propuesta tiene falsas alarmas transferidas ≤ 0,10 (media de réplicas) y AUROC libre ≥ 0,90.
- P20. Con `low`, la propuesta conserva una AUROC libre mayor que la de la prueba de Principia en las tres réplicas. No se fija límite para las falsas alarmas: es la condición de estrés.
- P21. En todas las condiciones y réplicas, las pruebas en píxeles (Principia y ajuste cuadrático) tienen falsas alarmas transferidas > 0,30 y detección en camuflaje ≤ 0,15.
- P22. Ablaciones con `mask`: quitar la studentización sube las falsas alarmas transferidas por encima de 0,10. Quitar la elevación (prueba studentizada en píxeles) las deja por encima de 0,30.
- P23. Con `mask`, las falsas alarmas de la propuesta en el régimen controlado (calibrado en ctrl_cal y evaluado en los válidos de ctrl_test), promediadas en las tres réplicas, quedan en [0,02; 0,08].
- P24. Sensibilidad con `mask`: para α en {0,01; 0,05; 0,10}, las falsas alarmas transferidas de la propuesta quedan por debajo de 2α + 0,03.

**Análisis exploratorio** (no confirmatorio): suavizado sí o no; número de cuadros (16 frente a 8, tomando uno de cada dos); tamaño de calibración (100, 200, 400 y 800).
