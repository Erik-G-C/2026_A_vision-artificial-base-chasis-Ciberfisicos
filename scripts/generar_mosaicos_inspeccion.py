from pathlib import Path
from collections import defaultdict
import csv
import cv2
import math
import numpy as np

ROOT = Path("Dataset_Detection_V1")
OUT = ROOT / "inspeccion_visual_v1"
CSV_PATH = ROOT / "preetiquetado.csv"

TILE_W, TILE_H = 320, 260
COLS, ROWS = 4, 5
PAGE_SIZE = COLS * ROWS

OUT.mkdir(parents=True, exist_ok=True)

with CSV_PATH.open(newline="", encoding="utf-8") as f:
    data = list(csv.DictReader(f))

groups = defaultdict(list)

for row in data:
    parts = Path(row["ruta_relativa"]).parts
    partition, cls = parts[0], parts[1]

    if cls not in ("Base", "Chasis"):
        continue

    detections = int(row["detecciones"])
    kind = "con_cajas" if detections > 0 else "sin_cajas"

    # Separar iluminación normal y solar en Train.
    lighting = "solar" if "Train_sol" in row["ruta_relativa"] else "normal"
    groups[(partition, cls, kind, lighting)].append(row)


def make_tile(row):
    rel = Path(row["ruta_relativa"])
    image_path = ROOT / "images" / rel
    label_path = ROOT / "labels" / rel.with_suffix(".txt")

    img = cv2.imread(str(image_path))
    if img is None:
        return None

    h, w = img.shape[:2]
    scale = min((TILE_W - 12) / w, (TILE_H - 38) / h)
    nw, nh = int(w * scale), int(h * scale)

    resized = cv2.resize(img, (nw, nh))
    tile = np.full((TILE_H, TILE_W, 3), 255, dtype=np.uint8)

    xoff = (TILE_W - nw) // 2
    tile[5:5+nh, xoff:xoff+nw] = resized

    if label_path.is_file():
        lines = label_path.read_text().strip().splitlines()
        for line in lines:
            p = line.split()
            if len(p) != 5:
                continue
            _, xc, yc, bw, bh = map(float, p)
            x1 = int(xoff + (xc - bw/2) * nw)
            y1 = int(5 + (yc - bh/2) * nh)
            x2 = int(xoff + (xc + bw/2) * nw)
            y2 = int(5 + (yc + bh/2) * nh)
            cv2.rectangle(tile, (x1,y1), (x2,y2), (0,220,0), 2)

    name = rel.name
    if len(name) > 43:
        name = name[:40] + "..."
    cv2.putText(tile, name, (5, TILE_H-19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (20,20,20), 1)
    cv2.putText(tile, f"Cajas: {row['detecciones']}",
                (5, TILE_H-5), cv2.FONT_HERSHEY_SIMPLEX,
                0.38, (20,20,20), 1)
    return tile


def save_pages(rows, stem):
    pages = math.ceil(len(rows) / PAGE_SIZE)
    for page in range(pages):
        subset = rows[page*PAGE_SIZE:(page+1)*PAGE_SIZE]
        canvas = np.full((ROWS*TILE_H, COLS*TILE_W, 3), 255, dtype=np.uint8)

        for i, row in enumerate(subset):
            tile = make_tile(row)
            if tile is None:
                continue
            y = (i // COLS) * TILE_H
            x = (i % COLS) * TILE_W
            canvas[y:y+TILE_H, x:x+TILE_W] = tile

        path = OUT / f"{stem}_p{page+1:02d}.jpg"
        cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])

    return pages


print("===== GENERANDO MOSAICOS =====")
for (partition, cls, kind, lighting), rows in sorted(groups.items()):
    # Todas las imágenes sin cajas; muestra de hasta 24 con cajas.
    if kind == "con_cajas":
        rows = sorted(rows, key=lambda r: r["ruta_relativa"])[:24]
    else:
        rows = sorted(rows, key=lambda r: r["ruta_relativa"])

    stem = f"{partition}_{cls}_{kind}_{lighting}"
    pages = save_pages(rows, stem)
    print(f"{stem}: {len(rows)} imágenes, {pages} mosaico(s)")

print("\nMosaicos guardados en:", OUT.resolve())
