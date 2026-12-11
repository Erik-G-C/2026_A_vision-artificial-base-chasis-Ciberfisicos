# Notebooks

Los notebooks están organizados por línea de modelo. Para ejecutarlos se requiere que el directorio de trabajo de Jupyter sea la raíz del proyecto (o ajustar las rutas), ya que las celdas configuran rutas relativas con `Path.cwd()` y esperan los datasets fuera de este repositorio.

## RNC

- `rnc/entrenamiento_RNC_V8_tres_clases.ipynb`: notebook ejecutado de la CNN multiclase Base/Chasis/Sin_pieza. Contiene entrenamiento, evaluación Validation/Test y prueba externa, con salidas guardadas. La corrida registra mejor época 10 y parada en época 15.

## YOLO26 Nano

- `yolo26/Entrenamiento_YOLO26N_Base_Chasis.ipynb`: versión ejecutada de entrenamiento y evaluación, con salidas.
- `yolo26/Entrenamiento_YOLO26N_Base_Chasis_visualizacion.ipynb`: versión ejecutada que añade curvas y visualizaciones de métricas; sus rutas absolutas de salida se sustituyeron por `RUTA_LOCAL_PROYECTO`.
- `yolo26/Entrenamiento_YOLO26N_Base_Chasis_visualizacion_carga_opcional.ipynb`: variante preparada para cargar un checkpoint existente o entrenar uno nuevo; no contiene salidas de ejecución.
- `yolo26/Entrenamiento_YOLO26N_Base_Chasis_visualizacion_sanitizado_previo.ipynb`: copia sanitizada previa, conservada para trazabilidad de versiones.

## Requisitos y datos

Los notebooks requieren conjuntos locales como `Dataset_Classification_V4`, `Prueba_Externa_V1` y/o `Dataset_Detection_V1`, así como el modelo inicial YOLO `yolo26n.pt` y, para el flujo de preetiquetado, el checkpoint piloto. Estos recursos no se distribuyen aquí.

Los notebooks conservan código y outputs; no se garantiza ejecución directa en otro equipo sin instalar las versiones de librerías y ajustar las rutas locales.