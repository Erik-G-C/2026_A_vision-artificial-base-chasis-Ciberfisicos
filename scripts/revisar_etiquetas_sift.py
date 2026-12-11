import cv2
import csv
import random
import numpy as np
from pathlib import Path

ROOT = Path("Dataset_Detection_V1")
OUT = Path("recuperacion_etiquetas_sift")
SAMPLE_DIR = OUT / "revision_visual"
SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

random.seed(42)

with open(OUT / "metricas_361_casos.csv", newline="") as f:
    rows = list(csv.DictReader(f))

ok = [r for r in rows if r["estado"] == "OK"]
selected = []

for cls in ["Base", "Chasis"]:
    candidates = [r for r in ok if r["clase"] == cls]
    selected.extend(random.sample(candidates, min(20, len(candidates))))

panels = []

for r in selected:
    cls = r["clase"]
    name = r["imagen"]
    image_path = ROOT / "images" / "Train" / cls / name
    label_path = OUT / "labels" / "OK" / "Train" / cls / (Path(name).stem + ".txt")

    image = cv2.imread(str(image_path))
    if image is None or not label_path.exists():
        print("No se pudo abrir:", name)
        continue

    h, w = image.shape[:2]

    with open(label_path) as f:
        for line in f:
            values = line.split()
            if len(values) != 5:
                continue

            class_id = int(values[0])
            cx, cy, bw, bh = map(float, values[1:])

            x1 = int((cx - bw / 2) * w)
            y1 = int((cy - bh / 2) * h)
            x2 = int((cx + bw / 2) * w)
            y2 = int((cy + bh / 2) * h)

            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                image, f"Clase {class_id}",
                (x1, max(18, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2
            )

    image = cv2.resize(image, (320, 180))
    title = f"{cls} | ratio {r['ratio_inliers']} | {name}"
    panel = np.zeros((210, 320, 3), dtype=np.uint8)
    panel[:180] = image
    cv2.putText(
        panel, title[:48], (5, 198),
        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1
    )
    panels.append(panel)

for i in range(0, len(panels), 10):
    group = panels[i:i+10]
    sheet = np.vstack(group)
    path = SAMPLE_DIR / f"mosaico_{i//10+1}.jpg"
    cv2.imwrite(str(path), sheet)
    print("Guardado:", path)

print(f"\nEjemplos preparados: {len(panels)}")
