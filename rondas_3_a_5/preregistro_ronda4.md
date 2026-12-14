# Preregistro, ronda 4 (escrito tras el diagnóstico y antes de generar los datos confirmatorios)

Fecha: 13 de diciembre de 2026. Datos nuevos con semilla base 3026 (los de la ronda 3 usaron 2026); mismos conjuntos y tamaños.

## Qué falló y por qué (diagnóstico exploratorio, datos de la ronda 3)
- P3 falló: la prueba elevada con tamaño aparente por área tuvo FPR de transferencia 0.24 (límite preregistrado: 0.10).
- Causa: el radio equivalente por área de una esfera fuera de eje vale fR/(Z*sqrt(cos phi)); el sesgo sqrt(cos phi) cambia a lo
  largo de la trayectoria y crea aceleraciones espurias. Correlación del error medido con sqrt(cos phi): 0.861.
  Sin ruido, ese sesgo solo ya da FPR 0.173; con profundidad exacta da 0.000.
- Corrección teórica: el semieje menor b de la silueta vale fR/Z a primer orden, sin depender de phi. Instrumento nuevo: Z = 1/b.

## Predicciones confirmatorias
P8. La prueba elevada KRL con eje menor tiene FPR de transferencia (ctrl a wild) de 0.10 o menos.
P9. Su AUROC en el dominio wild es 0.95 o más, y no menor que el de la corrección de primer orden (P-corr).
P10. En camuflaje detecta 0.8 o más en los cuatro kappa (0.6, 0.75, 1.33, 1.67).
P11. Réplica: las pruebas en píxeles siguen con FPR de transferencia mayor que 0.30, y la versión por área sigue por encima de 0.10.
P12 (secundaria). La versión studentizada (diferencia dividida por su error estándar estimado por video) tiene FPR de transferencia de 0.10 o menos.
