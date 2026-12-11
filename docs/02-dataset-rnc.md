# 02. Dataset de clasificación RNC

## Dataset original

`Dataset_Car_V3` contiene 3,181 imágenes. Los vídeos se muestrearon aproximadamente a 3 FPS, y las imágenes de origen descritas en el reporte se procesaron desde capturas de 640×360; el documento menciona también fotografías/fotogramas de alta resolución en el conjunto original. El tensor de entrada final del modelo es 180×320×3.

| Clase | Train normal | Train solar (~17:15 h) | Train total | Validation | Test | Total |
|---|---:|---:|---:|---:|---:|---:|
| Base | 368 | 183 | 551 | 376 | 379 | 1,306 |
| Chasis | 405 | 185 | 590 | 393 | 452 | 1,435 |
| Sin_pieza | 125 | 62 | 187 | 124 | 129 | 440 |
| **Total** | **898** | **430** | **1,328** | **893** | **960** | **3,181** |

La condición solar representa 430/1,328 = 32.38 % del Train original. Se reportan saturaciones localizadas sobre superficies lisas y sombras largas alrededor de las piezas. No se midió iluminancia en lux.

## Particiones y prevención de leakage

Train, Validation y Test proceden de vídeos distintos (6, 3 y 3 vídeos, respectivamente). El aumento se aplicó únicamente después de separar las particiones. Una comparación de contenido SHA-256 no halló originales idénticos entre particiones. Esta práctica evita distribuir variantes del mismo frame entre Train y Test; los frames próximos del mismo vídeo pueden seguir correlacionados.

## Aumento 20×

A cada uno de los 1,328 frames de Train se le conservaron la versión original y 19 variantes; resultado: 26,560 imágenes Train. Validation (893) y Test (960) quedaron sin augmentation. Total `Dataset_Classification_V4`: 28,413.

El script incluido en `scripts/augment_dataset_v4.py` permite verificar los rangos y probabilidades. Conserva el original, genera 19 variantes por imagen Train, usa semilla 42 y no aplica flips. No aumenta Validation ni Test y conserva la resolución original.

| Transformación | Rango / parámetros | Probabilidad por variante |
|---|---|---:|
| Geometría | Rotación ±3°, escala 0.97–1.04, traslación ±1.8 % por eje | 0.75 |
| Iluminación | Exposición ±0.22 EV; contraste 0.78–1.25; brillo ±12; gamma 0.78–1.28; balance de blancos B/R 0.94–1.06 y G 0.97–1.03 | 0.90 |
| Color | Saturación 0.85–1.15; valor 0.92–1.08 | 0.45 |
| Sombra suave | Oscurecimiento 0.12–0.32 | 0.25 |
| Reflejo suave | Intensidad 0.10–0.28 | 0.18 |
| Ruido gaussiano | Sigma 2–9 | 0.30 |
| Ruido Poisson | Escala 35–90 | 0.12 |
| Desenfoque gaussiano | Kernel 3 o 5; sigma 0.3–1.2 | 0.18 |
| Desenfoque de movimiento | Kernel 3, 5 o 7 | 0.10 |
| Compresión JPEG | Calidad 65–95 | 0.25 |

Las transformaciones se aplican de forma aleatoria y combinada; no todas aparecen en cada variante. La ejecución por defecto toma `Dataset_Car_V3/frames` como entrada y crea `Dataset_Classification_V4`, sin sobrescribir una salida ya existente.

## Distribución del dataset expandido

| Partición | Base | Chasis | Sin_pieza | Total | Tratamiento |
|---|---:|---:|---:|---:|---|
| Train | 11,020 | 11,800 | 3,740 | 26,560 | 1 original + 19 variantes |
| Validation | 376 | 393 | 124 | 893 | Original, sin augmentation |
| Test | 379 | 452 | 129 | 960 | Original, reservado |
| **Total** | **11,775** | **12,645** | **3,993** | **28,413** | |

## Desbalance

Los pesos de clase se calcularon a partir de los conteos originales de Train con:

\[
w_c = \frac{N}{K\,n_c}
\]

Con N=1,328 y K=3:

- Base: 0.8034
- Chasis: 0.7503
- Sin_pieza: 2.3672

Solo afectan el cálculo de la pérdida de entrenamiento; Validation y Test no se ponderaron.
