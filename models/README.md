# Checkpoints de referencia

| Archivo | Línea | Tamaño | Descripción | SHA-256 |
|---|---|---:|---|---|
| `yolo26/best.pt` | YOLO26 Nano | 5,362,501 bytes | Checkpoint seleccionado como mejor época (época 8 en el registro de entrenamiento). | `f009cb8107b053794f2869f9b9ef8d97774acc7ad0a7c3751a8fd2e969e33c9d` |
| `yolo26/last.pt` | YOLO26 Nano | 5,362,501 bytes | Checkpoint de la última época ejecutada; no sustituye al mejor checkpoint para evaluación. | `ed4bd694d8381b974f435346ce5d207f61bcb608f987202c1f5fdc02a01f94bb` |
| `rnc/modelo_mejor.keras` | RNC/CNN | 1,371,933 bytes | Checkpoint multiclase Base/Chasis/Sin_pieza; mejor época 10. | `616db2879596f6783efe628c3b416cf68fa31381fe8015df01a416d7b68157b7` |

Los pesos son binarios y se incluyen como artefactos de inferencia. Los datasets y vídeos que se usaron para entrenarlos no están incluidos. El modelo YOLO inicial `yolo26n.pt` y el checkpoint piloto usados en preetiquetado tampoco están incluidos.

Los archivos no se han vuelto a entrenar durante esta reorganización. La integridad de los archivos se registra mediante SHA-256 en `provenance/package_manifest.json`.
