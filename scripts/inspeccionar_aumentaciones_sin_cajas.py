from pathlib import Path
import random
import re
import cv2
import numpy as np

BASE = Path("Dataset_Detection_V1")
OUTPUT = Path("inspeccion_aumentaciones_sin_cajas_40")
OUTPUT.mkdir(exist_ok=True)

random.seed(42)

SAMPLES_PER_CLASS = 20
PANEL_W = 640
PANEL_H = 360
HEADER_H = 55

def draw_yolo_boxes(image, label_path):
    image = image.copy()

    if not label_path.exists():
        return image

    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue

        cls, xc, yc, bw, bh = map(float, parts)

        h, w = image.shape[:2]
        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)

        color = (0, 255, 0) if int(cls) == 0 else (255, 100, 0)

        cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
        cv2.putText(
            image,
            "Base" if int(cls) == 0 else "Chasis",
            (x1, max(25, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    return image

def is_empty_label(path):
    return not path.exists() or not path.read_text().strip()

samples = {}

for category in ("Base", "Chasis"):
    image_dir = BASE / "images" / "Train" / category
    label_dir = BASE / "labels" / "Train" / category

    candidates = []

    for aug_image in sorted(image_dir.glob("*_aug_*.jpg")):
        match = re.match(r"^(.*)_aug_\d+$", aug_image.stem)
        if not match:
            continue

        original_stem = match.group(1)

        original_image = image_dir / f"{original_stem}.jpg"
        original_label = label_dir / f"{original_stem}.txt"
        aug_label = label_dir / f"{aug_image.stem}.txt"

        if not original_image.exists():
            continue

        if not is_empty_label(aug_label):
            continue

        if is_empty_label(original_label):
            continue

        candidates.append(
            (original_image, original_label, aug_image, aug_label)
        )

    print(f"{category}: {len(candidates)} casos disponibles")

    if len(candidates) < SAMPLES_PER_CLASS:
        raise RuntimeError(
            f"No hay suficientes casos de {category}."
        )

    samples[category] = random.sample(
        candidates,
        SAMPLES_PER_CLASS
    )

all_samples = [
    (category, item)
    for category in ("Base", "Chasis")
    for item in samples[category]
]

for sheet_index in range(4):
    batch = all_samples[sheet_index * 10:(sheet_index + 1) * 10]

    sheet = np.full(
        (10 * (PANEL_H + HEADER_H), PANEL_W * 2, 3),
        35,
        dtype=np.uint8
    )

    for i, (category, item) in enumerate(batch):
        original_path, original_label, aug_path, _ = item

        original = cv2.imread(str(original_path))
        augmented = cv2.imread(str(aug_path))

        if original is None or augmented is None:
            print("Error leyendo:", aug_path)
            continue

        original = draw_yolo_boxes(original, original_label)

        original = cv2.resize(original, (PANEL_W, PANEL_H))
        augmented = cv2.resize(augmented, (PANEL_W, PANEL_H))

        row = i
        y = row * (PANEL_H + HEADER_H)

        cv2.putText(
            sheet,
            f"{category} | ORIGINAL CON ETIQUETAS",
            (10, y + 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            sheet,
            f"AUMENTADA SIN ETIQUETAS | {aug_path.stem}",
            (PANEL_W + 10, y + 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 200, 255),
            2
        )

        y_img = y + HEADER_H

        sheet[y_img:y_img + PANEL_H, 0:PANEL_W] = original
        sheet[
            y_img:y_img + PANEL_H,
            PANEL_W:PANEL_W * 2
        ] = augmented

    output_path = OUTPUT / f"mosaico_{sheet_index + 1}.jpg"
    cv2.imwrite(str(output_path), sheet)

    print("Guardado:", output_path)

print("\nInspección terminada.")
print("No se modificó el dataset.")
