# 08. Incidencias y soluciones

| # | Incidencia | Cómo se identificó | Resolución/resultado |
|---:|---|---|---|
| 1 | Variación lumínica intensa | Capturas a luz normal y sol directo cerca de 17:15 | Se incluyeron 430 capturas solares en Train (32.38 % de Train original). |
| 2 | Desbalance `Sin_pieza` | Solo 187 de 1,328 Train originales | Pesos de clase calculados con conteos originales. |
| 3 | Riesgo de fuga por aumento | 20 imágenes por origen tras expansión | Partición por vídeo antes del aumento; Validation/Test sin variantes; SHA-256 de originales. |
| 4 | Test interno alto no transfería | 20 fotos de celular: 16/20 | Se identificó domain shift; 4 Base fueron a Sin_pieza con confianza elevada. |
| 5 | Umbral no elimina todos los errores | Tres errores externos con confianza ≥.82 | Se midió coverage/accuracy de rechazo; no se trató el umbral como corrección universal. |
| 6 | Dataset de detección sin cajas | Los frames de RNC solo tenían etiquetas globales | Se entrenó un piloto V2 y se autoetiquetó el conjunto. |
| 7 | V2 etiquetó negativos con falsas cajas | 17 casos en Sin_pieza | 16 cajas se eliminaron; una imagen se reclasificó como Base. |
| 8 | Errores semánticos y geométricos no visibles con auditoría de formato | Revisión de mosaicos | Al menos 20 falsos negativos, cajas múltiples y baja confianza; se identificó curación manual como necesaria. |
| 9 | Diferencia de recuento de cajas | 28,974 auditoría; 29,396 notebook de entrenamiento | Se documenta la diferencia de 422 y queda pendiente el historial exacto de cambios. |
| 10 | Métricas de YOLO se estancaron pronto | mAP50 entre .88-.90 desde primeras épocas | Early stopping; se conservó época 8 (no la última). La hipótesis principal apuntó a calidad de anotaciones, sin presentarla como causa probada única. |
| 11 | OpenCV sin ventana en Wayland | Script corría pero ventana no se mostraba | Se lanzó con `QT_QPA_PLATFORM=xcb`. |
| 12 | HP no tenía CUDA | CPU AMD / GPU integrada AMD | Se instalaron builds CPU y se midió rendimiento real en CPU. |
| 13 | Warning NNPACK/CUDA | Mensajes al iniciar framework | Se identificaron como warnings de plataforma, no como fallo de cámara o red; los programas funcionaron. |

## Fallos que no deben darse por resueltos

- La prueba externa de RNC aún tiene cuatro errores, tres de alta confianza.
- La calidad semántica del dataset YOLO requiere curación adicional.
- La discrepancia de 422 cajas sigue sin explicación verificable.
- YOLO en CPU HP (~2.5 FPS) no se ha demostrado suficiente para una aplicación de robot con requisitos de tiempo real estrictos; no se ha medido el ciclo de control extremo a extremo ni demostrado suficiencia para requisitos estrictos de tiempo real.
