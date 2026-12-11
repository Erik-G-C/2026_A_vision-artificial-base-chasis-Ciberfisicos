# Procedencia, fuentes y trazabilidad

## Fuentes técnicas

1. `reports/Computo_Cognitivo_Reporte.pdf`: reporte final de referencia del proyecto (28 páginas en el original; la copia publicada omite la portada, 27 páginas; fechado 24 de noviembre de 2026).
2. `notebooks/yolo26/Entrenamiento_YOLO26N_Base_Chasis_visualizacion.ipynb`: corrida de entrenamiento y evaluación YOLO26 Nano, con salidas.
3. `notebooks/rnc/entrenamiento_RNC_V8_tres_clases.ipynb`: corrida ejecutada de la CNN multiclase, con evaluación interna y externa.
4. `scripts/`: utilidades de aumento, selección de muestras, preetiquetado y auditoría/curación de etiquetas.
5. `docs/` y `experiments/`: síntesis de metodología, métricas, incidencias y límites de reproducibilidad.
6. Registros y capturas de pruebas de inferencia en la laptop HP, contrastados con los valores anotados en el reporte.

## Sanitización y portabilidad

Las rutas absolutas del equipo que aparecían en salidas de notebooks y archivos de evaluación se reemplazaron por referencias neutras o rutas relativas. Los notebooks siguen requiriendo los datasets locales, y deben abrirse con el directorio de trabajo en la raíz del proyecto o adaptar sus rutas.

El archivo `experiments/resumen_evaluacion.json` conserva métricas y usa rutas relativas para checkpoints y dataset. No incluye directorios personales ni nombres de usuario.

## Recursos disponibles y omitidos

Se incluyen el reporte técnico fuente, notebooks, scripts auxiliares y tres checkpoints de referencia. No se incluyen datasets completos, vídeos de captura ni el modelo inicial YOLO preentrenado/piloto. Los programas originales de inferencia de cámara en la HP tampoco están incluidos.

## Diferencias que deben mantenerse visibles

- RNC multiclase: la corrida V8 de 3 clases registra Validation 893/893, Test 959/960 y prueba externa 16/20 (80 %). Versiones preliminares no deben mezclarse con este resultado.
- YOLO: la auditoría previa registró 28,974 cajas; el escaneo del notebook justo antes del entrenamiento leyó 29,396 (+422). La causa no está confirmada.
- La captura de YOLO en HP registra 1.54 FPS/610.4 ms, mientras que otra prueba de inferencia registró ~2.50 FPS/381.2 ms; son ejecuciones diferentes.
- La captura de Keras en el reporte registra 9.72 FPS/96.6 ms; el registro complementario de prueba HP registra ~10.30–10.85 FPS y 80–100 ms.

## Licencias y publicación

El repositorio está configurado como público. Los archivos del reporte, las imágenes, notebooks y pesos incluidos son descargables públicamente. No se concede una licencia de reutilización ni redistribución; consulta `LICENSE-STATUS.md` y verifica los derechos sobre capturas, fotografías, documentos y materiales del curso antes de reutilizarlos.