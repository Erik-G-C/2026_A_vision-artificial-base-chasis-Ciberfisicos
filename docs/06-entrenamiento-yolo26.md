# 06. Entrenamiento y evaluación YOLO26 Nano

## Inicialización

Modelo base `yolo26n.pt` preentrenado; cabeza adaptada a dos clases (Base=0, Chasis=1). El log de Ultralytics registró transferencia de 606/708 elementos. Se solicitó `optimizer=auto`; por eso Ultralytics ignoró los valores manuales `lr0=0.01` y `momentum=0.937` de la configuración inicial y resolvió `MuSGD(lr=0.01, momentum=0.9)`.

## Parámetros

| Parámetro | Valor |
|---|---|
| Ultralytics | 8.4.18 |
| Python | 3.12.3 |
| PyTorch | 2.10.0+cu128 |
| GPU | NVIDIA GeForce RTX 3060, 11.62 GiB visibles en log |
| epochs / patience | 100 / 20 |
| imgsz / batch / workers | 640 / 16 / 4 |
| optimizer | auto → MuSGD (resuelto) |
| lr0 / lrf / momentum | .01 / .01 / .9 (según tabla final) |
| weight_decay | .0005 |
| warmup_epochs | 3 |
| box / cls / dfl | 7.5 / .5 / 1.5 |
| seed / deterministic | 42 / True |
| amp / cache | True / False |
| mosaic | 1.0; se cierra últimas 10 épocas |
| fliplr / scale / translate | .5 / .5 / .1 |
| hsv_h / hsv_s / hsv_v | .015 / .7 / .4 |
| erasing | .4 |

## Ejecución y selección del checkpoint

Máximo 100 épocas. La corrida terminó en la época 28 cuando no había mejora durante 20 épocas posteriores a la mejor. Mejor época: **8**. Duración ~1.958 horas. El checkpoint guardado es `best.pt`, no `last.pt` por el solo hecho de ser el último.

Modelo fusionado: 122 capas, 2,375,226 parámetros, 5.2 GFLOPs. En entrenamiento se reportaron 260 capas, 2,504,580 parámetros, 5.8 GFLOPs.

## Resultados

| Partición / clase | Images | Instances | P | R | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|---:|
| Validation / all | 893 | 928 | .987 | .825 | .902 | .887 |
| Validation / Base | 378 | 444 | .994 | .849 | .919 | .900 |
| Validation / Chasis | 393 | 484 | .980 | .801 | .886 | .873 |
| Test / all | 960 | 1,037 | .990 | .798 | .885 | .877 |
| Test / Base | 383 | 465 | 1.000 | .806 | .896 | .883 |
| Test / Chasis | 452 | 572 | .980 | .790 | .874 | .871 |

En Test, 129 imágenes `Sin_pieza` no generaron ninguna caja con conf ≥.25 (0/129). En Validation, la matriz mostró 162 instancias sin detección (67 Base y 95 Chasis) de 928 y 16 detecciones sin objeto asociado (3 Base/13 Chasis). No hubo confusión cruzada Base↔Chasis en esa matriz.

## Interpretación crítica

Precision elevada significa que las cajas propuestas normalmente corresponden a objetos de referencia. Recall .798 significa que todavía se omite una porción relevante. La precisión geométrica de una caja detectada y la cobertura de todos los objetos son aspectos separados. La sospecha de anotaciones duplicadas (alrededor de 1.2 cajas por imagen ocupada frente al supuesto de una pieza) añade incertidumbre y refuerza la necesidad de curar las etiquetas.

## Velocidad

Durante evaluación GPU: ~0.3 ms preprocess, ~1.5–1.6 ms inference y ~0.1 ms postprocess por imagen. Benchmark sintético: 640×640, 10 calentamientos, 100 predicciones sincronizadas con CUDA, promedio 4.39 ms (227.99 FPS) en RTX3060. Es un benchmark de tensor sintético, no throughput cámara a robot.
