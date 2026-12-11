# 05. Dataset y proceso de etiquetado YOLO26 Nano

## Diferencia de los datos de clasificación y detección

El conjunto RNC solo contenía etiqueta global. Para entrenar detección se necesitaban coordenadas de las piezas. Por eso se construyó una colección de anotaciones YOLO con dos clases y cajas normalizadas (`class x_center y_center width height`).

## Clases

- 0: Base
- 1: Chasis
- `Sin_pieza`: muestra negativa, archivo de etiqueta vacío (cero líneas). No se creó una caja para el fondo.

## Piloto V2

V2 se entrenó para autoetiquetado con 139 Train (119 ocupadas/20 vacías) y 35 Validation (30 ocupadas/5 vacías). La mejor época fue 73 de máximo 100. Métricas en pequeña Validation: P .996, R .986, mAP50 .995, mAP50-95 .987. Se consideró únicamente piloto exploratorio, no validación generalizable.

## Piloto de 120 frames

Muestra seleccionada con seed 42: 20 normales y 20 solares por clase; 40 por cada clase Base, Chasis y Sin_pieza. Se generaron 93 cajas: 21 Base normal, 24 Base solar, 25 Chasis normal, 23 Chasis solar; cero cajas en 40 negativos. Se revisaron mosaicos de seis combinaciones clase/condición y se consideró adecuado escalar el preetiquetado.

## Preetiquetado masivo

- 28,413 imágenes procesadas.
- ~2.6 minutos, 185.4 imágenes/s.
- GPU RTX 3060 12 GB, PyTorch 2.10.0, imgsz640, confianza mínima .10.
- 28,990 cajas iniciales.

En 17 imágenes de la clase vacía apareció una detección Base. Revisión individual: 16 eran falsos positivos causados por sombras/bordes y se vaciaron; una era Base verdadera mal etiquetada como vacía, y se movió de Validation/Sin_pieza a Validation/Base conservando su caja. La auditoría posterior quedó en 28,974 cajas.

## Por qué la auditoría estructural no bastó

La auditoría automatizada corroboró el recuento de archivos, ausencia de etiquetas perdidas, formato YOLO y coordenadas en [0,1]. Aun así, los mosaicos mostraron al menos 20 Base visibles con etiquetas vacías. Pruebas V2 con conf=.001 dejaron ver cajas con confianza muy baja, múltiples cajas superpuestas e incluso propuestas de otra clase sobre una escena con una sola Base.

Esto exige distinguir:

1. **Auditoría de formato:** verifica estructura y consistencia sintáctica.
2. **Revisión de asociación imagen-etiqueta:** verifica que cada imagen tiene su archivo correspondiente.
3. **Revisión semántica:** confirma que la clase describe la pieza real.
4. **Revisión geométrica:** comprueba que la caja encierra el objeto y no lo omite/duplica.

Una verificación positiva en los primeros niveles no garantiza los siguientes.

## Conteos en dataset de la corrida de referencia

El notebook que entrenó YOLO leyó 29,396 cajas en Dataset_Detection_V1:

- Train: 27,431
- Validation: 928
- Test: 1,037

Es 422 más que la auditoría previa (28,974). La causa exacta no está documentada. Los resultados de entrenamiento se reportan con el dataset tal como fue leído en la corrida; no se oculta la discrepancia histórica.
