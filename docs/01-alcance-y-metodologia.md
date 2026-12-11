# 01. Alcance y metodología

## 1. Propósito

Reconocer el estado visual de una estación de manufactura que contiene una pieza Base, una pieza Chasis o se encuentra vacía. Se desarrollaron dos modelos de aprendizaje profundo independientes:

- **RNC/CNN:** clasificación de imagen completa con tres salidas.
- **YOLO26 Nano:** detección/localización de las piezas Base y Chasis mediante cajas delimitadoras. La ausencia se representa mediante imágenes negativas sin cajas.

No se integra Cognex dentro de estas dos redes: la cámara Cognex In-Sight 2800 fue una línea de trabajo paralela de caracterización física. Tampoco se integra aquí el PLC, robot, MQTT o supervisión. La documentación se restringe al flujo de visión artificial y a sus pruebas de inferencia.

## 2. Supuestos de captura

- En el conjunto de referencia, cada imagen de estación ocupada contiene una sola pieza.
- No se considera que Base y Chasis aparezcan juntos en un mismo frame.
- La estación puede estar vacía.
- La luz natural, sombras, reflejos y variaciones de contraste son factores de riesgo.

## 3. Diferencia de tareas

| Aspecto | RNC | YOLO26 Nano |
|---|---|---|
| Unidad de predicción | Imagen completa | Instancia/objeto |
| Salida | Base / Chasis / Sin_pieza | Clase + caja para Base/Chasis |
| Localización | No | Sí |
| Ausencia | Clase explícita `Sin_pieza` | Imagen negativa sin anotaciones |
| Métrica primaria | Accuracy y métricas por clase | Precision, Recall, mAP |

Accuracy y mAP responden preguntas distintas y no deben compararse como si fueran la misma magnitud.

## 4. Método documental

Se dio prioridad al reporte técnico final de 28 páginas, a los outputs de los notebooks de entrenamiento YOLO y RNC y a los registros de pruebas de inferencia en HP. Se contrastaron versiones y notebooks experimentales para detectar resultados divergentes. Los parámetros no confirmados se marcan como pendientes; la diferencia de conteo de cajas se conserva como discrepancia sin atribuir una causa no demostrada.

## 5. Fases

1. Captura y etiquetado por clase.
2. Separación de train/validation/test por vídeos.
3. Preparación del dataset RNC y aumento Train-only.
4. Entrenamiento/evaluación RNC.
5. Construcción del dataset de detección: pilotaje, autoetiquetado y auditoría.
6. Revisión visual de las etiquetas YOLO.
7. Entrenamiento/evaluación de YOLO26 Nano.
8. Portabilidad de los pesos y prueba de inferencia CPU en HP.
