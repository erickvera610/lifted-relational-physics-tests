# Preregistro, ronda 5 (final). Escrito antes de generar los datos de esta ronda

Fecha: 13 de diciembre de 2026. Datos nuevos con semilla base 4026. Calibración más grande: 800 válidos por régimen.

## Resultado de la ronda 4 (confirmatoria) que motiva esta ronda
- Falló la versión 3D sin studentizar con eje menor: FPR de transferencia 0.250 (P8), AUROC wild 0.787 (P9), camuflaje 0.0 a 0.4 (P10).
  Causa: el eje menor quita el sesgo fuera de eje pero es más ruidoso, y la curvatura ruidosa de la profundidad domina la diferencia.
- Se cumplió P12: la versión studentizada (prueba de Wald) tuvo FPR de transferencia 0.090; además, sin estar preregistrado,
  AUROC wild 0.973 y detección 1.0 en camuflaje.
- Réplica de P11: píxeles con FPR de transferencia 0.933 a 0.953.

## Método primario de esta ronda (fijo, sin cambios)
Q = raíz de la suma por coordenada de (a1 - a2)^2 / (EE1^2 + EE2^2), con a de la trayectoria elevada con profundidad 1/b
(semieje menor) suavizada como cuadrática en el tiempo, y EE estimado por video con los residuos de la elevación cuadro a cuadro.

## Predicciones
P13. FPR de transferencia (umbral de ctrl_cal, alfa = 0.05, en válidos wild) de 0.10 o menos.
P14. AUROC en el dominio wild de 0.95 o más y no menor que el de P-corr.
P15. Detección de 0.8 o más en camuflaje para los cuatro kappa, con el umbral de wild_cal.
P16. En el dominio controlado, AUROC de 0.95 o más.
P17. Réplica: las pruebas en píxeles tienen FPR de transferencia mayor que 0.30.
