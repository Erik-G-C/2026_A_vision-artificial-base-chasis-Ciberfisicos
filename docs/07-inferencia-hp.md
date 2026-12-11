# 07. Implementación de inferencia en HP con Ubuntu

## Hardware/software

- HP Laptop 15-bw0xx (identificación previa 3PY83LA#ABM).
- Ubuntu 24.04.5 LTS, kernel 7.0.0-43-generic.
- AMD A9-9420, 2 cores / 2 threads, 8 GB DDR4.
- AMD Radeon R5 integrada; sin GPU NVIDIA/CUDA.
- Python 3.12.3.
- Entorno `.venv`.

Librerías registradas: PyTorch 2.10.0+cpu, Ultralytics 8.4.18, OpenCV 5.1.0, TensorFlow 2.21.0 y NumPy.

## Cámara

Webcam USB Jieli Technology USB Composite Device (`4c4a:4a55`), utilizada por `/dev/video2`; resolución capturada 640×480. `/dev/video0` y `/dev/video1` pertenecían a la cámara integrada HP; la USB tenía otra interfaz `/dev/video3`. Se decidió usar exclusivamente la USB. La frecuencia de la cámara en prueba simple fue ~22 FPS, que no equivale a inferencia.

## Interfaz OpenCV y avisos

El escritorio Ubuntu usaba GNOME/Wayland. Se corrigió el problema de que no apareciera ventana OpenCV al ejecutar con `QT_QPA_PLATFORM=xcb`. Avisos TensorFlow por ausencia de drivers CUDA son normales sin NVIDIA. El mensaje NNPACK “Unsupported hardware” apareció en PyTorch y no impidió la detección.

## Script detector YOLO

El programa utilizado se identificó como `detectar_camara_V2.py`. Configuración: cámara 2, confianza .25, imgsz 640, captura 640×480, device CPU. Carga el checkpoint `models/yolo26/best.pt`, detecta continuamente, dibuja cajas y confianza, muestra FPS/latencia y permite salir con Q/Esc. **El archivo fuente de este programa de cámara no está incluido**; el repositorio sí contiene los scripts auxiliares de preparación y auditoría de datos.

Resultado de una prueba posterior: ~2.50 FPS, inferencia ~381.2 ms. En una captura anterior del reporte se ven 1.54 FPS y 610.4 ms; ambas son observaciones de ejecuciones distintas, no un resultado que deba fusionarse en una única cifra.

## Script clasificador Keras

El programa utilizado se identificó como `clasificar_camara_Keras.py`. Carga `models/rnc/modelo_mejor.keras`, usa la misma webcam USB, convierte BGR→RGB, redimensiona a 320×180, ejecuta TensorFlow `/CPU:0`, selecciona la clase de mayor probabilidad y aplica umbral .80. `Rescaling(1/255)` existe dentro del modelo; la inferencia da píxeles 0–255 sin una segunda normalización. Si no alcanza el umbral, se muestra `SIN DETECCION`. Las salidas son probabilidades y clase global, no bounding boxes. **El archivo fuente de este programa de cámara no está incluido.**

Resultados registrados: 10.30–10.85 FPS y 80–100 ms por inferencia. Captura del reporte: 9.72 FPS / 96.6 ms en una ejecución.

## Ejecución

```bash
# Referencia histórica de los programas de cámara usados en HP.
# No son ejecutables desde este repositorio porque sus fuentes .py no están incluidas.
cd ~/Workspaces/YOLO26_Nano_Detection_ws
source .venv/bin/activate
QT_QPA_PLATFORM=xcb python detectar_camara_V2.py
# Ejecución separada:
QT_QPA_PLATFORM=xcb python clasificar_camara_Keras.py
```

Los checkpoints están incluidos en `models/`; no fueron reentrenados en la laptop. Los programas de cámara fueron independientes, pero sus archivos fuente no forman parte de esta publicación.

## Cómo interpretar los FPS

La inferencia de Keras fue más fluida sobre ese equipo; esto no permite concluir que sea más preciso o que reemplace al detector. Keras procesa 320×180 y asigna una sola clase a la escena. YOLO procesa con `imgsz=640` y entrega cajas. Tampoco hay que confundir FPS de cámara (~22 en prueba de adquisición) con FPS de red (~2.5 o ~10.3–10.85 en programas ejecutándose).
