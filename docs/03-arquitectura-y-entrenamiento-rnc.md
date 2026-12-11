# 03. Arquitectura y entrenamiento de la RNC

## Objetivo

Clasificar la imagen completa en una única clase: `Base`, `Chasis` o `Sin_pieza`. La salida no contiene posición ni dimensiones de la pieza.

## Arquitectura multiclase reportada

| Etapa | Operación |
|---|---|
| Entrada | Imagen RGB 180×320 |
| Normalización | `Rescaling(1/255)` dentro de la red |
| Bloque 1 | Conv2D 32 filtros 3×3, ReLU; MaxPooling |
| Bloque 2 | Conv2D 64 filtros 3×3, ReLU; MaxPooling |
| Bloque 3 | Conv2D 128 filtros 3×3, ReLU; MaxPooling |
| Agregación | GlobalAveragePooling2D |
| Densa | Dense 128 |
| Regularización | Dropout 0.4 |
| Salida | Dense 3 con Softmax |

Orden de clases registrado en el reporte: Base=0, Chasis=1, Sin_pieza=2 (orden alfabético). La inspección del modelo en HP confirmó entrada `(None,180,320,3)` y salida `(None,3)`; también confirmó la capa de escalado 1/255.

## Configuración registrada

| Parámetro | Valor |
|---|---|
| Python | 3.12.3 |
| Framework | TensorFlow 2.21.0 / Keras 3.15.1 |
| GPU de entrenamiento | NVIDIA GeForce RTX 3060 |
| Tamaño de imagen | 180×320×3 |
| Batch | 32 |
| Épocas máximas | 25 |
| Optimizador | Adam |
| Learning rate | 0.001 |
| Pérdida | Categorical cross-entropy con etiquetas enteras |
| Métrica | Accuracy |
| Semilla | 42 |
| Early stopping | `val_loss`, patience=5, restaurar mejores pesos |
| Checkpoint | Guardar mejor `val_loss` |
| Aumento en fit | Ninguno; las variantes ya están almacenadas en Train |
| Pesos de clase | Base .8034; Chasis .7503; Sin_pieza 2.3672 |

## Curso del entrenamiento

Primero se hizo una corrida corta de dos épocas para probar la cadena de datos y entrenamiento. Después se ejecutó la corrida completa (máximo 25 épocas). La parada temprana ocurrió en la época 15; se recuperaron los pesos de la época 10, con `val_loss=0.0003` y `val_accuracy=1.0000`. En esa selección, `train_accuracy=0.9978` y `train_loss=0.0077`. El coste aproximado fue 33 s por época en RTX 3060.

Validation loss tuvo oscilaciones marcadas (se documenta un valor elevado en época 2); con solo tres vídeos de validación, diferencias pequeñas deben interpretarse con cautela. Además, la pérdida Train incorpora class weights y dropout, por lo que no se compara de forma directa con la de Validation.

## Notebook de entrenamiento incluido

El notebook ejecutado `notebooks/rnc/entrenamiento_RNC_V8_tres_clases.ipynb` contiene la configuración, entrenamiento, evaluación interna y prueba externa de la CNN multiclase descrita aquí. Registra 55 celdas con salidas de ejecución; la mejor época fue la 10 y la parada temprana ocurrió en la época 15. Las métricas registradas en ese notebook coinciden con las que se documentan en `docs/04-resultados-rnc-y-generalizacion.md`.

Las versiones experimentales binarias Base/Chasis (salida sigmoid y binary cross-entropy) corresponden a una tarea distinta y no deben confundirse con el checkpoint multiclase de tres clases.

## Artefacto de inferencia

El checkpoint `models/rnc/modelo_mejor.keras` (~1.3 MB) está incluido en el repositorio. No se volvió a entrenar en la HP; se utilizó para inferencia CPU. Su tamaño y hash aparecen en `provenance/package_manifest.json`.
