# Scripts auxiliares de preparación y auditoría

Los scripts se ejecutan desde la raíz del proyecto y requieren los datasets locales. Los datos de entrada no están incluidos en este repositorio.

| Archivo | Función |
|---|---|
| `augment_dataset_v4.py` | Genera `Dataset_Classification_V4` desde `Dataset_Car_V3/frames`: conserva originales y crea 19 variantes Train-only. |
| `seleccionar_muestra_yolo.py` | Selecciona muestras de `Dataset_Car_V3/frames_full`, con diversidad visual y salidas para revisión/etiquetado. |
| `preetiquetar_dataset_v4.py` | Usa un checkpoint piloto YOLO para convertir `Dataset_Classification_V4` en `Dataset_Detection_V1` con cajas iniciales. |
| `corregir_etiquetas_auditoria_v1.py` | Aplica las 17 correcciones registradas de la auditoría (16 falsos positivos y una Base real mal clasificada como vacía). |
| `generar_mosaicos_inspeccion.py` | Genera mosaicos para inspección visual de etiquetas y negativos. |
| `inspeccionar_aumentaciones_sin_cajas.py` | Revisa imágenes aumentadas cuyas etiquetas están vacías y muestra cajas cuando existen. |
| `procesar_etiquetas_sift.py` | Intenta proyectar anotaciones a imágenes aumentadas mediante correspondencias SIFT; clasifica propuestas como OK o REVISAR. |
| `revisar_etiquetas_sift.py` | Genera muestras/hojas de revisión de las propuestas SIFT. |
| `integrar_etiquetas_sift.py` | Integra propuestas SIFT validadas a etiquetas vacías tras comprobar cantidad, formato y crear respaldo. |

## Dependencias observadas

- Aumento y visión: Python 3, OpenCV y NumPy.
- Selección/mosaicos: Pillow, OpenCV y NumPy (según script).
- Preetiquetado: Ultralytics y PyTorch con CUDA para la GPU usada en la corrida.
- Los scripts restantes utilizan módulos estándar y/o OpenCV/NumPy.

No se proporciona un `requirements.txt` consolidado porque las versiones de todos los scripts no están congeladas en un único entorno.

## Orden y precauciones

1. Ejecutar `augment_dataset_v4.py` desde la raíz, con `Dataset_Car_V3/frames` disponible. La salida `Dataset_Classification_V4` no debe existir previamente.
2. Preparar la muestra/etiquetado y el checkpoint piloto requerido por `preetiquetar_dataset_v4.py`. La ruta `MODEL_PATH` del script apunta a una estructura local `CVAT_Piloto_01/...`; ajústala a la ubicación real del checkpoint piloto.
3. Ejecutar el preetiquetado sobre una copia respaldada del dataset.
4. `corregir_etiquetas_auditoria_v1.py` funciona en simulación por defecto; solo modifica archivos al pasar `--apply`.
5. Los scripts SIFT son herramientas auxiliares de recuperación/revisión de etiquetas, no una garantía de corrección automática. Inspecciona las propuestas antes de integrarlas.

**Precaución destructiva:** `procesar_etiquetas_sift.py` elimina la carpeta de salida `recuperacion_etiquetas_sift` si ya existe antes de reconstruirla. No guardes allí trabajo manual que quieras conservar. `integrar_etiquetas_sift.py` modifica las etiquetas del dataset; ejecutarlo únicamente sobre una copia y revisar el respaldo generado.
