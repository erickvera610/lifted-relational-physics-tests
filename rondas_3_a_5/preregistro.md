# Preregistro del experimento (escrito antes de ver cualquier resultado)

Fecha: 13 de diciembre de 2026. Código y semillas fijos (base 2026).

## Pregunta
¿Las pruebas relacionales de física medidas en píxeles (estilo Principia) confunden la perspectiva con violaciones físicas,
y una prueba elevada a 3D, invariante a escala, base de tiempo, focal y orientación de cámara, lo corrige?

## Conjuntos (videos renderizados, 16 cuadros, 320x240, dos bolas idénticas)
- ctrl_cal: 300 válidos, régimen controlado (misma profundidad ±2 %, cámara nivelada, caída desde reposo).
- ctrl_test: 300 válidos + 300 con violación (kappa en 0.6, 0.75, 0.9, 1.1, 1.33, 1.67; 50 cada uno).
- wild_cal: 300 válidos, régimen libre (profundidades 1.8 a 5 m independientes, cámara inclinada ±20°, mitad lanzadas).
- wild_test: 300 válidos + 300 con violación (mismos kappa).
- camo: 200 con violación camuflada por perspectiva (el objeto con gravedad kappa*g está a kappa veces la profundidad).

## Predicciones
P1. En válidos 'wild', log(razón de aceleraciones en píxeles) sigue log(Z2/Z1) con pendiente cercana a 1.
P2. Umbral alfa = 0.05 calibrado en ctrl_cal: la tasa de falsas alarmas de la prueba en píxeles en válidos 'wild' supera 0.30.
P3. En la misma transferencia, la prueba elevada con el instrumento de tamaño aparente se mantiene en 0.10 o menos.
P4. Con calibración en el mismo dominio ('wild'), el AUROC de la prueba elevada supera al de la prueba en píxeles.
P5. En 'camo', la detección en píxeles queda cerca de alfa y la elevada llega a 0.8 o más con kappa = 1.67.
P6. En escenas controladas, la prueba en píxeles tiene una potencia igual o mayor que la elevada.
P7. Con un instrumento simulado Z^gamma, el sesgo residual de la prueba elevada escala como (1 - gamma) * |log(Z1/Z2)| / 2.

## Métricas
Tasa de falsas alarmas (FPR) y de detección (TPR) por kappa con IC de Wilson al 95 %; AUROC con IC bootstrap al 95 % (2.000 remuestreos).
