from pathlib import Path
from ultralytics import YOLO
import shutil
import csv
import os
import time

ROOT = Path.cwd()
SOURCE = ROOT / "Dataset_Classification_V4"
OUTPUT = ROOT / "Dataset_Detection_V1"
MODEL_PATH = ROOT / "CVAT_Piloto_01/Seleccion_Manual_V1/YOLO26_Modelo_01/runs/yolo26n_base_chasis_v2/weights/best.pt"

CONF = 0.10
IMGSZ = 640
DEVICE = 0

PARTITIONS = ("Train", "Validation", "Test")
CLASSES = ("Base", "Chasis", "Sin_pieza")

IMAGES_OUT = OUTPUT / "images"
LABELS_OUT = OUTPUT / "labels"
LOGS = OUTPUT / "logs"
CSV_PATH = OUTPUT / "preetiquetado.csv"
LOGS.mkdir(parents=True, exist_ok=True)

# Verificaciones iniciales
if not SOURCE.is_dir():
    raise FileNotFoundError(SOURCE)

if not MODEL_PATH.is_file():
    raise FileNotFoundError(MODEL_PATH)

for partition in PARTITIONS:
    for cls in CLASSES:
        folder = SOURCE / partition / cls
        if not folder.is_dir():
            raise FileNotFoundError(folder)

# Crear estructura de salida
for partition in PARTITIONS:
    for cls in CLASSES:
        (IMAGES_OUT / partition / cls).mkdir(parents=True, exist_ok=True)
        (LABELS_OUT / partition / cls).mkdir(parents=True, exist_ok=True)

# YAML del detector
yaml_path = OUTPUT / "data.yaml"
yaml_path.write_text(
    f"path: {OUTPUT.resolve()}\n"
    "train: images/Train\n"
    "val: images/Validation\n"
    "test: images/Test\n"
    "names:\n"
    "  0: Base\n"
    "  1: Chasis\n",
    encoding="utf-8"
)

# Recuperar progreso anterior para poder reanudar
completadas = set()
if CSV_PATH.exists():
    with CSV_PATH.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("estado") == "OK":
                completadas.add(row["ruta_relativa"])

campos = [
    "ruta_relativa", "particion", "clase_origen",
    "detecciones", "base", "chasis",
    "confianza_max", "estado", "error"
]

nuevo_csv = not CSV_PATH.exists()
archivo_csv = CSV_PATH.open("a", newline="", encoding="utf-8")
writer = csv.DictWriter(archivo_csv, fieldnames=campos)

if nuevo_csv:
    writer.writeheader()
    archivo_csv.flush()

print("===== PREETIQUETADO DATASET V4 =====", flush=True)
print(f"Origen: {SOURCE}", flush=True)
print(f"Destino: {OUTPUT}", flush=True)
print(f"Modelo: {MODEL_PATH}", flush=True)
print(f"Confianza: {CONF}", flush=True)
print(f"Imágenes ya completadas: {len(completadas)}", flush=True)

model = YOLO(str(MODEL_PATH))

names = model.names
if names.get(0) != "Base" or names.get(1) != "Chasis":
    raise RuntimeError(f"Mapa de clases inesperado: {names}")

total = sum(
    len(list((SOURCE / p / c).glob("*.jpg")))
    for p in PARTITIONS for c in CLASSES
)

procesadas = 0
errores = 0
cajas_total = 0
inicio = time.time()

try:
    for partition in PARTITIONS:
        for cls in CLASSES:
            source_folder = SOURCE / partition / cls
            files = sorted(source_folder.glob("*.jpg"))

            print(
                f"\n--- {partition}/{cls}: {len(files)} imágenes ---",
                flush=True
            )

            for source_image in files:
                relative = source_image.relative_to(SOURCE).as_posix()

                if relative in completadas:
                    continue

                image_out = IMAGES_OUT / partition / cls / source_image.name
                label_out = LABELS_OUT / partition / cls / (
                    source_image.stem + ".txt"
                )

                try:
                    # Copia independiente de la imagen original
                    if not image_out.exists():
                        shutil.copy2(source_image, image_out)

                    result = model.predict(
                        source=str(source_image),
                        conf=CONF,
                        imgsz=IMGSZ,
                        device=DEVICE,
                        verbose=False
                    )[0]

                    lines = []
                    base_count = 0
                    chasis_count = 0
                    confidences = []

                    if result.boxes is not None:
                        for box in result.boxes:
                            class_id = int(box.cls.item())
                            confidence = float(box.conf.item())
                            x, y, w, h = box.xywhn[0].tolist()

                            if class_id not in (0, 1):
                                continue

                            lines.append(
                                f"{class_id} {x:.6f} {y:.6f} "
                                f"{w:.6f} {h:.6f}"
                            )
                            confidences.append(confidence)

                            if class_id == 0:
                                base_count += 1
                            else:
                                chasis_count += 1

                    # Escritura atómica: evita dejar etiquetas parciales
                    temp_label = label_out.with_suffix(".txt.tmp")
                    temp_label.write_text(
                        "\n".join(lines) + ("\n" if lines else ""),
                        encoding="utf-8"
                    )
                    os.replace(temp_label, label_out)

                    detections = len(lines)
                    cajas_total += detections

                    writer.writerow({
                        "ruta_relativa": relative,
                        "particion": partition,
                        "clase_origen": cls,
                        "detecciones": detections,
                        "base": base_count,
                        "chasis": chasis_count,
                        "confianza_max": (
                            f"{max(confidences):.6f}" if confidences else ""
                        ),
                        "estado": "OK",
                        "error": ""
                    })
                    archivo_csv.flush()

                    completadas.add(relative)
                    procesadas += 1

                except Exception as exc:
                    errores += 1
                    writer.writerow({
                        "ruta_relativa": relative,
                        "particion": partition,
                        "clase_origen": cls,
                        "detecciones": "",
                        "base": "",
                        "chasis": "",
                        "confianza_max": "",
                        "estado": "ERROR",
                        "error": repr(exc)
                    })
                    archivo_csv.flush()
                    print(f"ERROR en {relative}: {exc}", flush=True)

                if procesadas % 100 == 0:
                    transcurrido = time.time() - inicio
                    velocidad = procesadas / max(transcurrido, 0.01)
                    print(
                        f"Progreso: {len(completadas)}/{total} | "
                        f"cajas: {cajas_total} | errores: {errores} | "
                        f"{velocidad:.1f} imágenes/s",
                        flush=True
                    )

finally:
    archivo_csv.close()

duracion = time.time() - inicio

print("\n===== PROCESO FINALIZADO =====", flush=True)
print(f"Imágenes completadas en esta ejecución: {procesadas}", flush=True)
print(f"Total acumulado correcto: {len(completadas)}", flush=True)
print(f"Errores: {errores}", flush=True)
print(f"Cajas generadas en esta ejecución: {cajas_total}", flush=True)
print(f"Duración: {duracion/60:.1f} minutos", flush=True)
print(f"CSV: {CSV_PATH}", flush=True)
print(f"YAML: {yaml_path}", flush=True)
