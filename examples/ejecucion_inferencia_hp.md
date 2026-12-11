# Referencia de inferencia en la HP

Las pruebas se realizaron en una HP Laptop 15-bw0xx con Ubuntu 24.04.5, AMD A9-9420 y 8 GB RAM, usando CPU.

## Checkpoints versionados

- YOLO26 Nano: `models/yolo26/best.pt`.
- RNC multiclase: `models/rnc/modelo_mejor.keras`.

## Programas de cámara

Los programas usados durante las pruebas se identificaron como `detectar_camara_V2.py` y `clasificar_camara_Keras.py`. **Sus archivos fuente originales no están incluidos** en este repositorio; por tanto, los comandos que siguen son una referencia de cómo se ejecutaban en el workspace de la HP, no un procedimiento reproducible desde este repositorio por sí solo.

```bash
cd ~/Workspaces/YOLO26_Nano_Detection_ws
source .venv/bin/activate
QT_QPA_PLATFORM=xcb python detectar_camara_V2.py
```

Para el clasificador (en una ejecución separada):

```bash
QT_QPA_PLATFORM=xcb python clasificar_camara_Keras.py
```

El repositorio contiene scripts para preparar y auditar los datos, no los scripts finales de inferencia en cámara. Los datasets originales tampoco están incluidos.