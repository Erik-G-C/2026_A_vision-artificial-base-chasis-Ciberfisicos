# 04. Resultados RNC y generalización

## Evaluación interna

| Partición | Imágenes | Correctas | Accuracy | Log loss |
|---|---:|---:|---:|---:|
| Validation | 893 | 893 | 1.0000 | 0.0003 |
| Test | 960 | 959 | 0.9990 | 0.0011 |

En Test la exactitud balanceada fue 0.9974, MCC 0.9983 y Cohen's Kappa 0.9983; ROC-AUC macro fue 1.0000. Por clase:

| Clase (Test) | Precision | Recall | F1 | Specificity | Support |
|---|---:|---:|---:|---:|---:|
| Base | .9974 | 1.0000 | .9987 | .9983 | 379 |
| Chasis | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 452 |
| Sin_pieza | 1.0000 | .9922 | .9961 | 1.0000 | 129 |
| Macro avg | .9991 | .9974 | .9983 | .9994 | 960 |

Único error: una imagen real `Sin_pieza` se clasificó como `Base`. No hubo confusión Base/Chasis. El falso positivo de pieza en estación vacía es especialmente relevante para una rutina de manipulación.

## Prueba fuera de dominio

20 fotos nuevas de celular: 10 Base y 10 Chasis. No se usaron para entrenar, seleccionar checkpoint ni para Test. Resultados: 16/20 = 80 %. 6/10 Base correctas (4 como Sin_pieza); 10/10 Chasis correctas. No se tomó una clase externa Sin_pieza, así que no se puede cuantificar recall externo de la ausencia.

Confianza máxima en errores Base→Sin_pieza: 0.9916, 0.9113, 0.8239 y 0.5185; tres errores ≥0.82. El modelo podía estar sobreconfiado ante fondo/cámara/iluminación fuera del dominio.

## Barrido de umbral

| θ | Cobertura externa | Accuracy de aceptadas | Rechazadas |
|---:|---:|---:|---:|
| 0.00 | 100 % | 80.00 % | 0 |
| 0.50 | 100 % | 80.00 % | 0 |
| 0.60 | 95 % | 84.21 % | 1 |
| 0.70 | 90 % | 83.33 % | 2 |
| 0.80 | 90 % | 83.33 % | 2 |
| 0.90 | 70 % | 85.71 % | 6 |
| 0.95 | 60 % | 91.67 % | 8 |
| 0.99 | 55 % | 90.91 % | 9 |

La política de rechazo puede aumentar la exactitud entre aceptadas a costa de cobertura, pero no evita necesariamente errores de alta confianza. Se debe tratar como una política operacional de aceptación/reintento, no como corrección del modelo.

## Interpretación

La exactitud interna de 99.90 % aplica a la distribución específica de Test, en la misma estación/cámara y contexto de captura. La prueba externa demuestra que no debe extrapolarse a cualquier cámara, fondo o condición de luz. Se necesita un conjunto externo más amplio que incluya también `Sin_pieza`.
