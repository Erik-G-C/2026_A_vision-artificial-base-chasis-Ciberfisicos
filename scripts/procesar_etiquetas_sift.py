import cv2
import csv
import re
import math
import shutil
import numpy as np
from pathlib import Path
from collections import Counter

# ============================================================
# CONFIGURACIÓN
# ============================================================

ROOT = Path("Dataset_Detection_V1")
OUTPUT = Path("recuperacion_etiquetas_sift")

SPLITS = ["Train"]
CLASSES = ["Base", "Chasis"]

# Criterios mínimos de correspondencias
MIN_MATCHES = 6
MIN_INLIERS = 6
MIN_INLIER_RATIO = 0.30

# Límites geométricos para aceptar automáticamente
MIN_SCALE = 0.94
MAX_SCALE = 1.06
MAX_ANGLE = 4.0
MAX_CENTER_SHIFT = 20.0  # píxeles desde el centro de la imagen

# Control de cajas
MIN_BOX_SIZE = 2.0
MIN_VISIBLE_FRACTION = 0.80

SIFT_FEATURES = 5000
RATIO_TEST = 0.72

# ============================================================
# PREPARACIÓN
# ============================================================

if not ROOT.exists():
    raise FileNotFoundError(f"No se encontró el dataset: {ROOT}")

if OUTPUT.exists():
    shutil.rmtree(OUTPUT)

for status in ["OK", "REVISAR"]:
    (OUTPUT / "labels" / status).mkdir(parents=True, exist_ok=True)

sift = cv2.SIFT_create(nfeatures=SIFT_FEATURES)
index_params = dict(algorithm=1, trees=5)
search_params = dict(checks=100)
flann = cv2.FlannBasedMatcher(index_params, search_params)

def read_yolo_label(path):
    boxes = []
    with open(path, "r") as f:
        for line_num, line in enumerate(f, 1):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) != 5:
                raise ValueError(f"Línea {line_num}: se esperaban 5 valores")
            cls = int(float(parts[0]))
            cx, cy, w, h = map(float, parts[1:])
            if not all(math.isfinite(v) for v in [cx, cy, w, h]):
                raise ValueError(f"Línea {line_num}: valor no finito")
            if w <= 0 or h <= 0:
                raise ValueError(f"Línea {line_num}: caja no válida")
            boxes.append((cls, cx, cy, w, h))
    return boxes

def estimate_transform(original, augmented):
    gray1 = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(augmented, cv2.COLOR_BGR2GRAY)

    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    if des1 is None or des2 is None:
        return None, 0, 0, 0.0

    pairs = flann.knnMatch(des1, des2, k=2)
    good = [m for m, n in pairs if m.distance < RATIO_TEST * n.distance]

    if len(good) < MIN_MATCHES:
        return None, len(good), 0, 0.0

    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    M, inlier_mask = cv2.estimateAffinePartial2D(
        src, dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=5000,
        confidence=0.99,
        refineIters=20
    )

    if M is None or inlier_mask is None:
        return None, len(good), 0, 0.0

    inliers = int(inlier_mask.sum())
    ratio = inliers / len(good) if good else 0.0

    return M, len(good), inliers, ratio

def transform_boxes(boxes, M, width, height):
    proposed = []
    problems = []

    for box_index, (cls, cx, cy, bw, bh) in enumerate(boxes):
        x1 = (cx - bw / 2) * width
        y1 = (cy - bh / 2) * height
        x2 = (cx + bw / 2) * width
        y2 = (cy + bh / 2) * height

        corners = np.float32([
            [x1, y1], [x2, y1], [x2, y2], [x1, y2]
        ]).reshape(-1, 1, 2)

        projected = cv2.transform(corners, M).reshape(-1, 2)

        px1, py1 = projected.min(axis=0)
        px2, py2 = projected.max(axis=0)

        raw_area = max(0, px2 - px1) * max(0, py2 - py1)

        clipped_x1 = np.clip(px1, 0, width)
        clipped_y1 = np.clip(py1, 0, height)
        clipped_x2 = np.clip(px2, 0, width)
        clipped_y2 = np.clip(py2, 0, height)

        clipped_area = max(0, clipped_x2 - clipped_x1) * max(
            0, clipped_y2 - clipped_y1
        )

        visible = clipped_area / raw_area if raw_area > 0 else 0.0

        if raw_area <= 0 or visible < MIN_VISIBLE_FRACTION:
            problems.append(f"caja_{box_index+1}_recortada")
            continue

        new_w = clipped_x2 - clipped_x1
        new_h = clipped_y2 - clipped_y1

        if new_w < MIN_BOX_SIZE or new_h < MIN_BOX_SIZE:
            problems.append(f"caja_{box_index+1}_muy_pequena")
            continue

        new_cx = (clipped_x1 + clipped_x2) / 2 / width
        new_cy = (clipped_y1 + clipped_y2) / 2 / height
        new_bw = new_w / width
        new_bh = new_h / height

        proposed.append((cls, new_cx, new_cy, new_bw, new_bh))

    return proposed, problems

# ============================================================
# BÚSQUEDA DE LOS CASOS PENDIENTES
# ============================================================

records = []
counts = Counter()

for split in SPLITS:
    for class_name in CLASSES:
        image_dir = ROOT / "images" / split / class_name
        label_dir = ROOT / "labels" / split / class_name

        for aug_image_path in sorted(image_dir.glob("*.jpg")):
            if not re.search(r"_aug_\d+$", aug_image_path.stem):
                continue

            aug_label_path = label_dir / (aug_image_path.stem + ".txt")
            if not aug_label_path.exists():
                continue

            # Solo procesar etiquetas vacías
            if aug_label_path.stat().st_size != 0:
                continue

            original_stem = re.sub(r"_aug_\d+$", "", aug_image_path.stem)
            original_image_path = image_dir / (original_stem + aug_image_path.suffix)
            original_label_path = label_dir / (original_stem + ".txt")

            if not original_image_path.exists() or not original_label_path.exists():
                records.append({
                    "clase": class_name,
                    "imagen": aug_image_path.name,
                    "estado": "FALLO",
                    "motivo": "no_se_encontro_original_o_etiqueta"
                })
                counts["FALLO"] += 1
                continue

            try:
                original_boxes = read_yolo_label(original_label_path)
                if not original_boxes:
                    raise ValueError("la_etiqueta_original_esta_vacia")

                original = cv2.imread(str(original_image_path))
                augmented = cv2.imread(str(aug_image_path))

                if original is None or augmented is None:
                    raise ValueError("no_se_pudo_leer_imagen")

                h, w = augmented.shape[:2]
                if original.shape[:2] != augmented.shape[:2]:
                    raise ValueError("dimensiones_original_y_aumentada_distintas")

                M, matches, inliers, ratio = estimate_transform(
                    original, augmented
                )

                if M is None:
                    raise ValueError("no_se_pudo_estimar_transformacion")

                scale = math.sqrt(M[0, 0]**2 + M[1, 0]**2)
                angle = math.degrees(math.atan2(M[1, 0], M[0, 0]))

                center = np.array([[[w / 2, h / 2]]], dtype=np.float32)
                moved_center = cv2.transform(center, M)[0, 0]
                center_shift = float(np.linalg.norm(
                    moved_center - np.array([w / 2, h / 2])
                ))

                reasons = []

                if matches < MIN_MATCHES:
                    reasons.append("pocos_matches")
                if inliers < MIN_INLIERS:
                    reasons.append("pocos_inliers")
                if ratio < MIN_INLIER_RATIO:
                    reasons.append("ratio_inliers_bajo")
                if not MIN_SCALE <= scale <= MAX_SCALE:
                    reasons.append("escala_fuera_de_rango")
                if abs(angle) > MAX_ANGLE:
                    reasons.append("rotacion_fuera_de_rango")
                if center_shift > MAX_CENTER_SHIFT:
                    reasons.append("desplazamiento_fuera_de_rango")

                proposed, box_problems = transform_boxes(
                    original_boxes, M, w, h
                )
                reasons.extend(box_problems)

                if len(proposed) != len(original_boxes):
                    reasons.append("numero_de_cajas_incompleto")

                status = "OK" if not reasons else "REVISAR"

                # Guardar propuesta solo si se pudo estimar y proyectar
                # todas las cajas. Nunca se sobrescribe el dataset original.
                if len(proposed) == len(original_boxes):
                    out_dir = OUTPUT / "labels" / status / split / class_name
                    out_dir.mkdir(parents=True, exist_ok=True)
                    out_path = out_dir / (aug_image_path.stem + ".txt")

                    with open(out_path, "w") as f:
                        for cls, cx, cy, bw, bh in proposed:
                            f.write(
                                f"{cls} {cx:.6f} {cy:.6f} "
                                f"{bw:.6f} {bh:.6f}\n"
                            )

                records.append({
                    "clase": class_name,
                    "imagen": aug_image_path.name,
                    "matches": matches,
                    "inliers": inliers,
                    "ratio_inliers": round(ratio, 4),
                    "escala": round(scale, 5),
                    "angulo_grados": round(angle, 4),
                    "desplazamiento_centro_px": round(center_shift, 3),
                    "cajas_originales": len(original_boxes),
                    "cajas_propuestas": len(proposed),
                    "estado": status,
                    "motivo": ";".join(reasons) if reasons else "criterios_cumplidos"
                })
                counts[status] += 1

            except Exception as e:
                records.append({
                    "clase": class_name,
                    "imagen": aug_image_path.name,
                    "estado": "FALLO",
                    "motivo": str(e)
                })
                counts["FALLO"] += 1

# ============================================================
# RESULTADOS
# ============================================================

csv_path = OUTPUT / "metricas_361_casos.csv"

fieldnames = [
    "clase", "imagen", "matches", "inliers", "ratio_inliers",
    "escala", "angulo_grados", "desplazamiento_centro_px",
    "cajas_originales", "cajas_propuestas", "estado", "motivo"
]

with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(records)

print("\n========== RESULTADO DE RECUPERACIÓN SIFT ==========")
print(f"Casos procesados: {len(records)}")
print(f"OK:       {counts['OK']}")
print(f"REVISAR:  {counts['REVISAR']}")
print(f"FALLO:    {counts['FALLO']}")
print(f"\nCSV: {csv_path}")
print(f"Etiquetas propuestas: {OUTPUT / 'labels'}")
print("\nNo se modificó ninguna etiqueta del dataset original.")
