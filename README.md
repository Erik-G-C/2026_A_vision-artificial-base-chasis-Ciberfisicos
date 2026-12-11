# Visión artificial para identificación de Base y Chasis

<p align="center">
  <img src="assets/piezas_base_chasis.jpg" alt="Piezas Base y Chasis utilizadas en la celda" width="620">
</p>

<p align="center">
  <strong>Clasificación con RNC · Detección de objetos con YOLO26 Nano · Pruebas de inferencia en Ubuntu</strong>
</p>

Este repositorio reúne la documentación técnica y experimental del desarrollo de dos modelos de aprendizaje profundo destinados a la percepción visual de componentes en una Celda de Manufactura Inteligente: **Base** y **Chasis**, además del estado **Sin_pieza** (estación vacía). Incluye la preparación de datos, entrenamiento, evaluación, incidencias encontradas, decisiones metodológicas y pruebas posteriores de inferencia en una laptop HP con Ubuntu.

> **Alcance:** las redes RNC y YOLO26 Nano son dos aplicaciones separadas. La RNC clasifica la imagen completa en tres estados; YOLO26 Nano detecta y localiza Base y Chasis mediante *bounding boxes*. No se combinan en un solo programa y no se afirma que funcionen simultáneamente.

## Índice de este README

| Sección | Subsecciones |
|---|---|
| [Resultados principales](#resultados-principales) · [Resumen visual](#resumen-visual-del-proceso) | Tabla de métricas y flujo general del proyecto |
| [1. Problema y clases](#1-problema-y-clases) | Piezas, condiciones de captura e iluminación |
| [2. RNC: clasificación](#2-rnc-clasificación-de-imagen-completa) | [2.1 Dataset](#21-construcción-del-dataset) · [2.2 Aumento](#22-aumento-de-datos) · [2.3 Arquitectura](#23-arquitectura-y-entrenamiento) · [2.4 Evaluación interna](#24-evaluación-interna) · [2.5 Prueba externa](#25-prueba-externa-y-generalización) |
| [3. YOLO26 Nano: detección](#3-yolo26-nano-detección-y-localización) | [3.1 Clases](#31-definición-de-clases-y-fondo-negativo) · [3.2 Piloto V2](#32-detector-piloto-v2-y-autoetiquetado) · [3.3 Preetiquetado](#33-preetiquetado-masivo-y-corrección) · [3.4 Auditoría](#34-auditoría-estructural-vs-revisión-semántica) · [3.5 Dataset de entrenamiento](#35-dataset-que-realmente-leyó-el-entrenamiento-de-referencia) · [3.6 Configuración](#36-configuración-de-entrenamiento-yolo26-nano) · [3.7 Evaluación](#37-evaluación-de-yolo) · [3.8 Velocidad GPU](#38-velocidad-en-gpu) |
| [4. Inferencia en laptop HP](#4-pruebas-de-inferencia-en-laptop-hp-cpu) | [4.1 YOLO](#41-yolo26-nano-en-cpu) · [4.2 RNC Keras](#42-rnc-keras-en-cpu) · [4.3 Comparación](#43-comparación-de-ejecución-en-la-hp) · [4.4 Videos](#44-videos-de-demostración) |
| [5. Incidencias](#5-incidencias-y-soluciones-documentadas) | Problemas encontrados y acciones tomadas |
| [6. Reproducibilidad](#6-reproducibilidad-y-estructura) | Estructura, recursos incluidos y omitidos, requisitos |
| [7. Limitaciones](#7-limitaciones-y-trabajo-futuro) · [8. Fuentes](#8-fuentes-y-criterio-de-trazabilidad) | Pendientes, procedencia y trazabilidad |

## Navegación del repositorio

| Sección | Contenido |
|---|---|
| [Metodología](docs/01-alcance-y-metodologia.md) | Alcance, supuestos y fases |
| [Dataset RNC](docs/02-dataset-rnc.md) | Particiones, aumento y balance |
| [Arquitectura RNC](docs/03-arquitectura-y-entrenamiento-rnc.md) | CNN multiclase y entrenamiento |
| [Resultados RNC](docs/04-resultados-rnc-y-generalizacion.md) | Test interno y prueba externa |
| [Etiquetado YOLO](docs/05-dataset-y-etiquetado-yolo.md) | Preetiquetado, corrección y auditoría |
| [Entrenamiento YOLO26](docs/06-entrenamiento-yolo26.md) | Configuración y evaluación |
| [Inferencia HP](docs/07-inferencia-hp.md) | Hardware, cámara y latencia |
| [Incidencias](docs/08-incidencias-y-soluciones.md) | Problemas y respuestas documentadas |
| [Trabajo futuro](docs/09-limitaciones-y-trabajo-futuro.md) | Pendientes y recomendaciones |
| [Notebooks](notebooks/README.md) · [Scripts](scripts/README.md) · [Modelos](models/README.md) | Recursos fuente incluidos |
| [Reporte](reports/README.md) · [Procedencia](provenance/README.md) | Fuentes y trazabilidad |

## Resultados principales

| Línea | Resultado documentado | Qué significa |
|---|---:|---|
| RNC, Test interno | **959/960 (99.90 %)** | Una imagen `Sin_pieza` se clasificó como `Base`. |
| RNC, prueba externa | **16/20 (80.00 %)** | Cuatro Base se clasificaron como `Sin_pieza` al cambiar cámara, fondo e iluminación. |
| YOLO26 Nano, Test | **P = 0.990 · R = 0.798** | Alta precisión de las cajas emitidas, con omisiones de objetos reales. |
| YOLO26 Nano, Test | **mAP50 = 0.885 · mAP50-95 = 0.877** | Desempeño de detección con IoU. |
| YOLO26 Nano, negativos Test | **0/129 falsos positivos** | Ninguna imagen vacía produjo una caja con confianza ≥ 0.25 en esa prueba. |
| RNC Keras en HP CPU | **10.30–10.85 FPS** | Prueba de inferencia continua en webcam USB. |
| YOLO26 Nano en HP CPU | **~2.50 FPS** | Prueba de detección continua en la misma familia de equipo/cámara. |

Los resultados de clasificación y detección **no son métricas intercambiables**. Tampoco los FPS en HP son comparables de forma directa con el *benchmark* sintético CUDA del entrenamiento: las tareas, resoluciones y etapas medidas son diferentes.

## Resumen visual del proceso

![Flujo general de clasificación y detección](assets/flujo_proyecto.png)

El entrenamiento se realizó en una estación con GPU NVIDIA GeForce RTX 3060 de 12 GB. Las pruebas posteriores de inferencia en la laptop HP se hicieron exclusivamente en CPU, porque ese equipo tiene una GPU AMD integrada y no dispone de CUDA.

## 1. Problema y clases

La estación debe reconocer si contiene una **Base**, un **Chasis** o si está vacía (**Sin_pieza**). Las capturas del entorno presentan variabilidad por iluminación artificial y luz solar directa, sombras largas, reflejos y cambios de contraste. En el conjunto de referencia se asumió una sola pieza por imagen: Base o Chasis, nunca ambas simultáneamente.

<p align="center">
  <img src="assets/dataset_distribucion_iluminacion.jpg" alt="Distribución del conjunto original y proporción de capturas solares" width="760">
</p>

La condición solar fue capturada aproximadamente a las 17:15 h. En Train se documentaron 430 imágenes solares de 1,328 originales (32.38 %). No se dispone de una medición de iluminancia en lux.

## 2. RNC: clasificación de imagen completa

### 2.1 Construcción del dataset

El conjunto original `Dataset_Car_V3` reunió **3,181 imágenes** extraídas de vídeos a aproximadamente 3 cuadros por segundo. Las particiones se formaron con vídeos distintos: seis vídeos para Train, tres para Validation y tres para Test. Los conteos por clase fueron:

| Clase | Train original | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Base | 551 | 376 | 379 | 1,306 |
| Chasis | 590 | 393 | 452 | 1,435 |
| Sin_pieza | 187 | 124 | 129 | 440 |
| **Total** | **1,328** | **893** | **960** | **3,181** |

Train incluía iluminación normal y solar; Validation y Test permanecieron con imágenes originales, sin aumento. La verificación por SHA-256 indicó que no había imágenes originales idénticas entre particiones. Aun así, los fotogramas consecutivos pueden ser visualmente parecidos; la separación por vídeo reduce la fuga entre capturas, pero no convierte las muestras en estadísticamente independientes.

### 2.2 Aumento de datos

Se expandió Train por un factor **20×**: cada una de las 1,328 imágenes originales se conservó y se generaron 19 variantes. Se obtuvieron 26,560 imágenes Train. Validation (893) y Test (960) no se aumentaron. El conjunto resultante `Dataset_Classification_V4` tuvo **28,413 imágenes**.

El script versionado [`scripts/augment_dataset_v4.py`](scripts/augment_dataset_v4.py) conserva la receta de aumento: 19 variantes adicionales por imagen original de Train, semilla 42, sin flips, con transformaciones geométricas, fotométricas, ruido, sombras/reflejos y compresión JPEG. Los intervalos y probabilidades se describen en [docs/02-dataset-rnc.md](docs/02-dataset-rnc.md).

### 2.3 Arquitectura y entrenamiento

El clasificador multiclase final reportado utiliza una RNC secuencial con entrada de 180 × 320 píxeles RGB:

1. Reescalado de intensidades mediante `Rescaling(1/255)`.
2. Bloque Conv2D de 32 filtros 3×3 con ReLU y MaxPooling.
3. Bloque Conv2D de 64 filtros 3×3 con ReLU y MaxPooling.
4. Bloque Conv2D de 128 filtros 3×3 con ReLU y MaxPooling.
5. `GlobalAveragePooling2D`.
6. `Dense(128)` y `Dropout(0.4)`.
7. Salida `Dense(3)` con Softmax para `Base`, `Chasis` y `Sin_pieza`.

Parámetros registrados: Python 3.12.3, TensorFlow 2.21.0, Keras 3.15.1, GPU NVIDIA RTX 3060, entrada `(180, 320, 3)`, batch 32, máximo 25 épocas, Adam con learning rate 0.001, entropía cruzada categórica para etiquetas enteras, semilla 42, parada temprana `patience=5` y restauración de los mejores pesos según `val_loss`. Se calcularon pesos de clase únicamente con Train original: Base 0.8034, Chasis 0.7503 y Sin_pieza 2.3672.

El entrenamiento terminó anticipadamente en la época 15 de 25 y restauró la época 10: `val_loss=0.0003`, `val_accuracy=1.0000`, `train_accuracy=0.9978`. Cada época tardó cerca de 33 s en la RTX 3060. Las curvas y el punto seleccionado se muestran aquí:

<p align="center"><img src="assets/rnc_curvas_entrenamiento.jpg" alt="Curvas de exactitud y pérdida del clasificador RNC" width="780"></p>

**Cuidado con versiones:** el notebook V7 corresponde a una experimentación binaria Base/Chasis, con salida sigmoid y pérdida binaria; no debe confundirse con la RNC final multiclase de tres salidas. El entrenamiento ejecutado de tres clases está documentado en [`notebooks/rnc/entrenamiento_RNC_V8_tres_clases.ipynb`](notebooks/rnc/entrenamiento_RNC_V8_tres_clases.ipynb) y el checkpoint correspondiente se distribuye como [`models/rnc/modelo_mejor.keras`](models/rnc/modelo_mejor.keras).

### 2.4 Evaluación interna

Validation: **893/893 correctas** (accuracy 1.0000). Test: **959/960 correctas** (accuracy 0.9990), MCC 0.9983, Kappa 0.9983 y exactitud balanceada 0.9974. El único error fue una imagen `Sin_pieza` clasificada como `Base`, que constituye un falso positivo operativo importante porque podría indicar una pieza donde no existe.

<p align="center"><img src="assets/rnc_matriz_confusion_test.jpg" alt="Matriz de confusión RNC en Test" width="760"></p>

### 2.5 Prueba externa y generalización

Se probaron 20 fotografías independientes tomadas con celular (10 Base y 10 Chasis), con cámara/fondo/iluminación diferentes. Se corrigió orientación y se redimensionó a 320 × 180. El resultado fue **16/20 (80.00 %)**: las 10 fotografías Chasis se clasificaron correctamente; 6 de 10 Base fueron correctas y 4 se clasificaron como `Sin_pieza`. No se incluyeron fotografías externas de estación vacía.

<p align="center"><img src="assets/rnc_prueba_externa.jpg" alt="Tabla de la prueba externa del clasificador" width="760"></p>

Tres de los cuatro errores tuvieron confianza igual o superior a 0.82 (máximo 0.9916). Por tanto, un umbral de confianza no resuelve por sí solo el cambio de dominio. El barrido de umbral mostró que elevar θ a 0.95 mejoró la exactitud de predicciones aceptadas a 91.67 %, pero redujo la cobertura al 60 % (rechazó 8 de 20 imágenes). La anterior versión del modelo había obtenido 18/20 (90 %); la prueba final reportada fue 16/20.

## 3. YOLO26 Nano: detección y localización

### 3.1 Definición de clases y fondo negativo

El detector emplea solo dos clases anotadas:

| ID | Clase |
|---:|---|
| 0 | Base |
| 1 | Chasis |

`Sin_pieza` no es una tercera clase de detección: son imágenes negativas con archivos de etiquetas vacíos. Así se enseña al detector que en una estación vacía no debe generar cajas.

### 3.2 Detector piloto V2 y autoetiquetado

La colección de clasificación no contenía coordenadas de objetos. Para evitar dibujar manualmente todas las cajas desde cero se entrenó un detector piloto V2 con un conjunto pequeño: 139 imágenes Train (119 con piezas y 20 fondos) y 35 Validation (30 con piezas y 5 fondos). Su mejor época fue la 73; en Validation reportó P=0.996, R=0.986, mAP50=0.995 y mAP50-95=0.987. Por el tamaño pequeño y similitud de frames, esas métricas solo sirvieron como indicio local y no como evidencia de generalización.

Se realizó un piloto sobre 120 imágenes seleccionadas con semilla 42: 40 Base, 40 Chasis y 40 `Sin_pieza`, equilibrando capturas normales/solares. Produjo 93 cajas para Base/Chasis y cero predicciones en las 40 imágenes vacías. Se revisaron seis mosaicos (clase × condición de iluminación) y se consideró razonable continuar al etiquetado masivo.

### 3.3 Preetiquetado masivo y corrección

El piloto V2 procesó las 28,413 imágenes en unos 2.6 minutos (185.4 imágenes/s), con PyTorch 2.10.0, RTX 3060 de 12 GB, `imgsz=640` y confianza mínima 0.10. Generó inicialmente 28,990 cajas.

La revisión de las carpetas `Sin_pieza` encontró 17 imágenes con una predicción Base: 16 eran falsos positivos reales causados por sombras/bordes del entorno y sus archivos `.txt` se vaciaron; una contenía realmente una Base, por lo que se movió de `Validation/Sin_pieza` a `Validation/Base` junto con su caja. La auditoría de esa versión quedó en 28,974 cajas.

**Scripts relacionados:** [`seleccionar_muestra_yolo.py`](scripts/seleccionar_muestra_yolo.py) (muestreo para revisión y etiquetado), [`preetiquetar_dataset_v4.py`](scripts/preetiquetar_dataset_v4.py) (cajas iniciales con el detector piloto) y [`corregir_etiquetas_auditoria_v1.py`](scripts/corregir_etiquetas_auditoria_v1.py) (aplica las 17 correcciones registradas; funciona en simulación salvo que se use `--apply`).

### 3.4 Auditoría estructural vs. revisión semántica

La auditoría comprobó que existían los pares imagen/etiqueta, que el formato YOLO era válido, que las coordenadas estaban en rango y que las etiquetas de `Sin_pieza` permanecían vacías. Sin embargo, los mosaicos visuales revelaron un problema que los chequeos de formato no podían detectar: al menos 20 imágenes Base con pieza visible y etiqueta vacía (falsos negativos), además de propuestas duplicadas y confusión del piloto al reducir la confianza a 0.001. En una escena con una sola Base aparecieron múltiples cajas Base y algunas cajas Chasis.

**Lección:** un dataset puede estar estructuralmente correcto y aun así estar mal anotado. El control automático se complementó con inspección visual y se identificó la necesidad de curación semántica y geométrica. La documentación de los reportes menciona CVAT como herramienta/protocolo de curación, pero no afirma que todo el conjunto haya quedado completamente curado en CVAT antes de la corrida de referencia descrita a continuación.

**Herramientas de apoyo a la auditoría** en [`scripts/`](scripts/README.md): [`generar_mosaicos_inspeccion.py`](scripts/generar_mosaicos_inspeccion.py), [`inspeccionar_aumentaciones_sin_cajas.py`](scripts/inspeccionar_aumentaciones_sin_cajas.py) y la familia SIFT (`procesar_`, `revisar_` e `integrar_etiquetas_sift.py`) para proponer y revisar etiquetas faltantes. Las propuestas SIFT deben inspeccionarse antes de integrarse; su README detalla las precauciones, incluido el borrado de la carpeta de salida.

### 3.5 Dataset que realmente leyó el entrenamiento de referencia

El notebook de ejecución de `Dataset_Detection_V1` reporta el siguiente conteo antes del entrenamiento. El notebook ejecutado con sus salidas se incluye en `notebooks/` (rutas locales personales saneadas); los conteos también están en `experiments/yolo26_dataset_scan.csv`:

| Partición | Base: imágenes / cajas | Chasis: imágenes / cajas | Sin_pieza: imágenes negativas | Total imágenes | Cajas |
|---|---:|---:|---:|---:|---:|
| Train | 11,020 / 13,273 | 11,800 / 14,158 | 3,740 | 26,560 | 27,431 |
| Validation | 377 / 443 | 393 / 485 | 123 | 893 | 928 |
| Test | 379 / 461 | 452 / 576 | 129 | 960 | 1,037 |
| **Total** | **11,776 / —** | **12,645 / —** | **3,992** | **28,413** | **29,396** |

**Discrepancia de trazabilidad:** la auditoría previa tras las primeras correcciones registraba 28,974 cajas; el escaneo ejecutado por el notebook justo antes de entrenar encontró 29,396 (422 más). Los materiales no permiten atribuir con certeza el origen de esa diferencia. Se conserva en la documentación como cambio entre estados/versiones del dataset y pendiente de trazabilidad; el conteo válido para describir la corrida entrenada es 29,396.

### 3.6 Configuración de entrenamiento YOLO26 Nano

La corrida de referencia parte de `yolo26n.pt` preentrenado y adapta la cabeza a dos clases; Ultralytics reportó transferencia de 606/708 elementos. Parámetros principales:

| Parámetro | Valor ejecutado/documentado |
|---|---|
| Ultralytics / PyTorch | 8.4.18 / 2.10.0+cu128 |
| GPU | NVIDIA GeForce RTX 3060, 11.62 GiB reportados por PyTorch |
| Máximo épocas | 100 |
| `imgsz` / batch / workers | 640 / 16 / 4 |
| `patience` / seed | 20 / 42 |
| `device` / AMP / deterministic | 0 / True / True |
| `cache` / pretrained | False / True |
| Optimizador | `auto`, resuelto como MuSGD en el entrenamiento registrado |
| LR / momentum resueltos | 0.01 / 0.9 |
| `weight_decay` | 0.0005 |
| Pérdidas (box / cls / DFL) | 7.5 / 0.5 / 1.5 |
| Aumentación en línea | mosaic 1.0 (desactivado últimas 10 épocas), fliplr 0.5, HSV 0.015/0.7/0.4, scale 0.5, translate 0.1, erasing 0.4 |

<p align="center"><img src="assets/yolo_configuracion_entrenamiento.jpg" alt="Tabla 6.2 del reporte: configuración registrada del entrenamiento YOLO26 Nano" width="640"></p>

<p align="center"><sub>Recorte de la Tabla 6.2 del reporte final. Muestra <code>momentum 0.937</code> como valor inicial; con <code>optimizer=auto</code> Ultralytics lo resolvió a 0.9 (ver tabla anterior y <a href="docs/06-entrenamiento-yolo26.md">docs/06</a>). Notebook de la corrida: <a href="notebooks/yolo26/Entrenamiento_YOLO26N_Base_Chasis_visualizacion.ipynb">notebooks/yolo26</a>; checkpoint: <a href="models/yolo26/best.pt"><code>best.pt</code></a>.</sub></p>

El entrenamiento terminó en la época 28; el mejor checkpoint fue la época 8 y la parada ocurrió tras 20 épocas sin mejora. Tiempo total aproximado: **1.958 h**. El modelo fusionado registró 122 capas, 2,375,226 parámetros y 5.2 GFLOPs (el modelo durante entrenamiento tenía 260 capas, 2,504,580 parámetros y 5.8 GFLOPs). `best.pt` quedó con tamaño aproximado de 5.4 MB según el reporte.

<p align="center"><img src="assets/yolo_curvas_resultados.jpg" alt="Curvas del entrenamiento de YOLO26 Nano" width="820"></p>

### 3.7 Evaluación de YOLO

**Validation:** P=0.987, R=0.825, mAP50=0.902, mAP50-95=0.887. **Test:** P=0.990, R=0.798, mAP50=0.885, mAP50-95=0.877.

| Test | Imágenes | Instancias | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| Todas | 960 | 1,037 | 0.990 | 0.798 | 0.885 | 0.877 |
| Base | 383 | 465 | 1.000 | 0.806 | 0.896 | 0.883 |
| Chasis | 452 | 572 | 0.980 | 0.790 | 0.874 | 0.871 |

La matriz de Validation indica 67 cajas Base y 95 Chasis que no fueron detectadas (162/928 = 17.5 % de omisiones) y 3+13 detecciones sin objeto de referencia. No hubo confusión directa Base↔Chasis en esa matriz. El promedio de 1.2 cajas por imagen positiva, aunque la captura normalmente contiene una sola pieza, sugiere anotaciones duplicadas/adicionales y limita la interpretación del Recall.

<p align="center"><img src="assets/yolo_matriz_confusion_validation.jpg" alt="Matriz de confusión YOLO en Validation" width="560"></p>

En las 129 imágenes Test `Sin_pieza` no hubo falsos positivos con confianza ≥0.25 (0/129). Este resultado se limita a ese conjunto, umbral y condiciones de captura.

### 3.8 Velocidad en GPU

El notebook midió 0.3 ms de preprocesamiento, 1.5 ms de inferencia y 0.1 ms de postprocesamiento por imagen durante evaluación CUDA. El benchmark independiente usó tensores sintéticos 640×640, 10 calentamientos y 100 mediciones sincronizadas: **4.39 ms/imagen (227.99 FPS)** en RTX 3060. No representa un flujo de vídeo completo ni velocidad real de cámara.

## 4. Pruebas de inferencia en laptop HP (CPU)

Los pesos entrenados se copiaron a una HP Laptop 15-bw0xx con Ubuntu 24.04.5 LTS. Este equipo tiene AMD A9-9420 (2 núcleos/2 hilos), 8 GB DDR4 y gráficos Radeon R5 integrados; no dispone de GPU NVIDIA/CUDA. Por ello, las pruebas se hicieron en CPU y no reentrenaron ninguno de los dos modelos.

**Webcam:** cámara USB Jieli Technology, USB ID `4c4a:4a55`, nodo `/dev/video2`, captura solicitada 640×480. Se eligió expresamente la USB en lugar de la cámara integrada HP. La tasa ~22 FPS observada en una prueba independiente era la frecuencia de captura/cámara, no FPS de inferencia.

Para resolver la ausencia de ventanas OpenCV en el escritorio Wayland, se ejecutaron los scripts con `QT_QPA_PLATFORM=xcb`. Los avisos de TensorFlow relacionados con no encontrar drivers CUDA son esperables en este equipo. El aviso NNPACK “Unsupported hardware” de PyTorch tampoco impidió la inferencia.

### 4.1 YOLO26 Nano en CPU

Programa empleado en la prueba de inferencia HP: `detectar_camara_V2.py` (el archivo fuente de inferencia no está incluido en este repositorio). Carga `models/yolo26/best.pt`, abre `/dev/video2`, ejecuta predicción sobre el flujo continuo, dibuja las cajas con clase y confianza, muestra FPS/latencia y permite salir con `Q` o `ESC`. Configuración de inferencia: `conf=0.25`, `imgsz=640`, tamaño de captura 640×480, `device='cpu'`.

**Resultado observado en pruebas posteriores:** alrededor de **2.50 FPS** y **381.2 ms** de inferencia. En la captura incluida en el reporte final se observa una corrida anterior de 1.54 FPS / 610.4 ms; la cifra de 2.50 FPS corresponde a un registro complementario de pruebas en HP.

<p align="center"><img src="assets/yolo_inferencia_hp.jpg" alt="YOLO26 Nano ejecutándose en la HP con bounding box" width="680"></p>

### 4.2 RNC Keras en CPU

Programa empleado: `clasificar_camara_Keras.py` (el archivo fuente de inferencia no está incluido en este repositorio). Carga `models/rnc/modelo_mejor.keras`, abre `/dev/video2`, transforma BGR→RGB, redimensiona a 320×180 y realiza inferencia TensorFlow en `/CPU:0`. La capa `Rescaling(1/255)` ya forma parte del modelo, así que el script entrega píxeles 0–255 sin dividirlos manualmente por 255. La clase de mayor probabilidad se acepta si alcanza `CONFIANZA=0.80`; de lo contrario muestra `SIN DETECCION`. Muestra probabilidades por clase, FPS y latencia.

Resultado observado: **10.30–10.85 FPS** y **80–100 ms** de inferencia. El reporte incluye una captura a 9.72 FPS y 96.6 ms, coherente con el rango de ejecución. El programa es un clasificador de imagen completa: no dibuja bounding boxes.

<p align="center"><img src="assets/keras_inferencia_hp.jpg" alt="RNC Keras clasificando Base en la webcam USB" width="680"></p>

### 4.3 Comparación de ejecución en la HP

![FPS medidos en HP CPU](assets/comparativa_fps_hp.png)

La mayor tasa de cuadros de Keras **no demuestra mayor precisión ni superioridad general**: Keras clasifica la imagen reducida 320×180 y YOLO localiza objetos a `imgsz=640`. Las funciones son distintas.

### 4.4 Videos de demostración

Las demostraciones incluidas en el reporte final se pueden consultar aquí:

- Clasificador RNC/Keras: [video 1](https://youtu.be/BvrMbVWphCs) y [video 2](https://youtu.be/xivxIqNLqF0).
- Detector YOLO26 Nano: [video 1](https://youtu.be/LQSX_WIVL2Q) y [video 2](https://youtu.be/SXnyVEQyc-Q).

## 5. Incidencias y soluciones documentadas

| Fase | Incidencia | Acción/resultado |
|---|---|---|
| Captura | Cambios fuertes de iluminación, sombras/reflejos | Se incorporó condición solar a Train (32.38 % del Train original). |
| Dataset RNC | Desbalance de clases, especialmente `Sin_pieza` | Pesos de clase calculados sobre las imágenes originales de Train. |
| Dataset RNC | Riesgo de fuga por variantes de una misma captura | Particionar por vídeos y aumentar solamente Train; verificación SHA-256 de originales. |
| RNC | Rendimiento externo cayó frente a Test | Se hizo prueba de 20 imágenes de celular; se identificó cambio de dominio y errores Base→Sin_pieza con alta confianza. |
| Umbral RNC | Elevar confianza descarta imágenes correctas y no elimina todos los errores | Se evaluó cobertura vs exactitud; θ=0.95 dio 91.67 % en aceptadas pero solo 60 % de cobertura. |
| Etiquetado YOLO | No había coordenadas en el dataset de clasificación | Entrenamiento piloto V2 y autoetiquetado masivo. |
| Autoetiquetado | 17 predicciones en folders vacíos | 16 falsos positivos eliminados; una imagen real Base fue reclasificada. |
| Auditoría YOLO | El formato estaba correcto, pero había cajas vacías/omitidas y duplicadas | Inspección visual de mosaicos reveló al menos 20 falsos negativos y errores del piloto. |
| Dataset YOLO | 28,974 cajas en auditoría previa vs 29,396 leídas por entrenamiento | Se registra diferencia +422 sin atribuir causa no demostrada. |
| Entrenamiento YOLO | Validación se estancó temprano | Mejor checkpoint época 8; parada anticipada época 28; se conserva el mejor, no el último. |
| Inferencia HP | OpenCV no mostraba ventana con Wayland | Ejecutar con `QT_QPA_PLATFORM=xcb`. |
| Inferencia HP | No hay CUDA en HP AMD | Ambos modelos se ejecutaron en CPU; warnings de CUDA/NNPACK no bloquearon la prueba. |

## 6. Reproducibilidad y estructura

```text
2026_A_vision-artificial-base-chasis-Ciberfisicos/
├── README.md
├── LICENSE-STATUS.md
├── .gitignore
├── assets/                  # 12 figuras y capturas
├── configs/                 # YAML y parámetros de referencia
├── docs/                    # Documentación técnica 01–09
├── examples/                # Referencias de ejecución en HP
├── experiments/             # CSV y JSON de evaluación
├── models/
│   ├── rnc/modelo_mejor.keras
│   └── yolo26/{best.pt,last.pt}
├── notebooks/
│   ├── rnc/                  # Notebook RNC V8 de tres clases
│   └── yolo26/               # Variantes del notebook YOLO26
├── provenance/              # Procedencia y manifiestos
├── reports/                 # Reporte técnico fuente
└── scripts/                 # Aumento y utilidades de dataset/etiquetas
```

| Recurso | ¿Incluido? | Ubicación / observación |
|---|:---:|---|
| Checkpoints YOLO26 Nano (`best.pt`, `last.pt`) | Sí | [`models/yolo26/`](models/README.md); `best.pt` es el de la época 8 |
| Checkpoint RNC multiclase | Sí | [`models/rnc/modelo_mejor.keras`](models/rnc/modelo_mejor.keras); mejor época 10 |
| Notebook RNC V8 (tres clases) | Sí | [`notebooks/rnc/`](notebooks/README.md), con salidas ejecutadas |
| Notebooks YOLO26 (variantes) | Sí | [`notebooks/yolo26/`](notebooks/README.md) |
| Scripts de aumento, muestreo, preetiquetado y auditoría | Sí | [`scripts/`](scripts/README.md) |
| Reporte técnico fuente (PDF) | Sí | [`reports/`](reports/README.md); revisar permisos y datos personales |
| Datasets de imágenes y vídeos originales | No | Necesarios localmente para reproducir el flujo completo |
| `yolo26n.pt` inicial y checkpoint piloto de preetiquetado | No | Necesarios para repetir el entrenamiento y el preetiquetado |
| Programas de cámara HP (`detectar_camara_V2.py`, `clasificar_camara_Keras.py`) | No | Solo se documentan sus parámetros y resultados (sección 4) |

La plantilla [`configs/data_detection.yaml`](configs/data_detection.yaml) debe adaptarse a la ubicación local de `Dataset_Detection_V1`.

### Requisitos de inferencia en HP (referencia registrada)

- Python 3.12.3
- PyTorch 2.10.0+cpu
- Ultralytics 8.4.18
- OpenCV 5.1.0
- TensorFlow 2.21.0
- NumPy

Referencia del entorno histórico de ejecución:

```bash
cd ~/Workspaces/YOLO26_Nano_Detection_ws
source .venv/bin/activate
export QT_QPA_PLATFORM=xcb
```

Los programas de cámara empleados fueron `detectar_camara_V2.py` y `clasificar_camara_Keras.py`, pero **sus archivos fuente originales no están incluidos en este repositorio**. Por tanto, estos pasos describen el entorno de la prueba, no una ejecución reproducible desde este repositorio. Los checkpoints sí están incluidos en `models/`.

## 7. Limitaciones y trabajo futuro

1. Conservar el hash SHA-256, metadatos y versión exacta de `models/rnc/modelo_mejor.keras` asociados a la evaluación multiclase; existe una rama de notebook experimental binaria V7 que no se debe confundir con el modelo de tres clases.
2. Mantener versionadas las futuras modificaciones del aumento de datos y registrar cualquier cambio de rangos respecto a `scripts/augment_dataset_v4.py`.
3. Expandir la prueba externa con capturas de cámara industrial/webcam y condiciones diversas, incluyendo imágenes `Sin_pieza` externas.
4. Investigar los falsos positivos/falsos negativos de clasificación con especial cuidado a falsos estados de presencia en estación vacía.
5. Completar curación semántica/geometría del dataset YOLO, revisar cada anotación duplicada y cada objeto omitido, y congelar un manifiesto de dataset con hashes.
6. Resolver la diferencia de 422 cajas entre la auditoría intermedia y el dataset leído por el entrenamiento.
7. Reentrenar YOLO solo con dataset curado y versionado; comprobar Recall por clase/iluminación antes de ajustar hiperparámetros.
8. Medir inferencia extremo a extremo en la estación objetivo, incluyendo captura, preprocesamiento, inferencia, visualización y comunicación. No tomar 227.99 FPS sintéticos GPU como throughput industrial.
9. Definir una política de rechazo/segunda captura y criterios seguros antes de usar la predicción para disparar rutinas del robot.

## 8. Fuentes y criterio de trazabilidad

La documentación técnica se consolidó a partir de:

- `reports/Computo_Cognitivo_Reporte.pdf` (reporte técnico final del proyecto; el original tiene 28 páginas y la copia publicada omite la portada (27 páginas); fechado 24 de noviembre de 2026).
- `notebooks/yolo26/Entrenamiento_YOLO26N_Base_Chasis_visualizacion.ipynb` (corrida y evaluación ejecutada de YOLO26 Nano, con salidas conservadas y rutas locales saneadas).
- `notebooks/rnc/entrenamiento_RNC_V8_tres_clases.ipynb` (entrenamiento y evaluación ejecutados de la CNN de tres clases).
- Scripts versionados en `scripts/` (aumento, muestreo, preetiquetado y herramientas de auditoría/curación de etiquetas).
- Registros de pruebas de inferencia en HP, contrastados con las capturas y métricas documentadas.

Los valores observados, los parámetros configurados y las tareas pendientes se distinguen expresamente. Cuando las fuentes no permiten reconstruir un dato con certeza, se declara como pendiente o discrepancia en lugar de completarlo con supuestos.

---

**Estado del paquete:** documentación técnica, notebooks ejecutados, scripts auxiliares y checkpoints de referencia incluidos. Los datasets y vídeos originales no se distribuyen. El acceso al reporte PDF, los pesos y las fotografías depende de los permisos de uso y redistribución; consulta `LICENSE-STATUS.md`.
