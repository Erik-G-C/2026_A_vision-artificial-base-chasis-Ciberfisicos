# 09. Limitaciones y trabajo futuro

## Clasificación RNC

- Verificar SHA-256 del `modelo_mejor.keras`, script de entrenamiento y orden de clases originales.
- Recuperar el script definitivo de aumento para documentar rangos exactos por transformación.
- Capturar un conjunto externo más amplio con misma cámara industrial, distintas cámaras y condiciones controladas; incluir estación vacía.
- Examinar falsos positivos en `Sin_pieza`, en particular presencia falsa de Base.
- Definir umbral de aceptación/rechazo según costo de errores y cobertura operacional.

## Detección YOLO26 Nano

- Reconstruir historial de anotaciones desde la primera auditoría a la versión usada en training.
- Comparar y explicar las 422 cajas adicionales respecto a 28,974.
- Completar curación semántica/geométrica de falsos negativos, cajas duplicadas y límites imprecisos.
- Congelar un manifest/versionado del dataset y hashes de imágenes/etiquetas.
- Reentrenar después de la curación y comparar con baseline usando exactamente el mismo Test.
- Priorizar Recall y análisis por clase/iluminación, sin perder el comportamiento de negativos.
- Medir latency end-to-end en la estación final y no solo inferencia del modelo.

## Integración de celda

- Añadir manejo de rechazo ante predicción ambigua o falta de detección.
- Validar seguridad antes de utilizar una predicción como disparador de movimientos del robot.
- Registrar condiciones de cámara, distancia, exposición, iluminación y pose.
- Supervisar la tasa de falsos positivos de ausencia/presencia con pruebas prolongadas.

## Recomendaciones de trazabilidad

Cada experimento futuro debe registrar:

1. Hash y versión de dataset, incluyendo número de imágenes, cajas y negativos por split.
2. Hash del checkpoint y modelo inicial.
3. Versiones exactas de Python, PyTorch/TensorFlow y Ultralytics/Keras.
4. Configuración real resuelta (no solo valores `auto` solicitados).
5. Salida de entrenamiento completa, `results.csv`, curvas y métricas por clase.
6. Umbrales y protocolo de evaluación, separados de entrenamiento.
7. Hardware, latencia de inferencia, latencia extremo a extremo y fuente de imágenes.
