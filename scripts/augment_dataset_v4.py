
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AUMENTACIÓN DE DATASET V4
=========================

Proyecto: Clasificación de piezas Base / Chasis / Sin_pieza.

Entrada:
    Dataset_Car_V3/frames/

Salida:
    Dataset_Classification_V4/

Características:
- Conserva todas las imágenes originales.
- Genera 19 variantes por imagen del conjunto Train.
- No aumenta Validation ni Test.
- No utiliza volteos horizontales ni verticales.
- Aplica transformaciones aleatorias y combinadas.
- Conserva la resolución original de cada imagen.
- Evita sobrescribir un dataset de salida existente.
- Muestra el progreso durante el procesamiento.

Dependencias:
    pip install opencv-python numpy

Ejecución:
    python3 -u augment_dataset_v4.py

Opcional:
    python3 -u augment_dataset_v4.py --augmentations 19
"""

import argparse
import cv2
import numpy as np
import random
import shutil
import sys
import time

from pathlib import Path
from collections import defaultdict


# ============================================================
# CONFIGURACIÓN
# ============================================================

SOURCE_DIR = Path("Dataset_Car_V3/frames")
OUTPUT_DIR = Path("Dataset_Classification_V4")

AUGMENTATIONS_PER_IMAGE = 19

CLASSES = ["Base", "Chasis", "Sin_pieza"]

SPLITS = {
    "train": "Train",
    "validation": "Validation",
    "test": "Test",
}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}

SEED = 42

# Mostrar progreso cada cierto número de originales.
PROGRESS_EVERY = 25


# ============================================================
# UTILIDADES
# ============================================================

def log(message):
    """Imprime mensajes inmediatamente."""
    print(message, flush=True)


def normalize_name(name):
    return (
        name.lower()
        .replace("á", "a")
        .replace("é", "e")
        .replace("í", "i")
        .replace("ó", "o")
        .replace("ú", "u")
        .replace(" ", "_")
        .replace("-", "_")
    )


def identify_split_and_class(path, source_root):
    """
    Identifica el conjunto y la clase mediante los nombres
    de las carpetas de la ruta.

    Admite estructuras como:

        frames/Train/Base/imagen.jpg
        frames/Base/Train/imagen.jpg

    También admite nombres como Train_base o Test_chasis.
    """

    parts = [normalize_name(p) for p in path.relative_to(source_root).parts]

    split_aliases = {
        "train": "Train",
        "training": "Train",
        "entrenamiento": "Train",

        "validation": "Validation",
        "valid": "Validation",
        "val": "Validation",
        "validacion": "Validation",

        "test": "Test",
        "testing": "Test",
        "prueba": "Test",
    }

    class_aliases = {
        "base": "Base",
        "chasis": "Chasis",
        "sin_pieza": "Sin_pieza",
        "sinpieza": "Sin_pieza",
        "banda": "Sin_pieza",
    }

    found_split = None
    found_class = None

    for part in parts:
        if part in split_aliases:
            found_split = split_aliases[part]

        if part in class_aliases:
            found_class = class_aliases[part]

        # Admite carpetas combinadas: Train_base, Test_chasis, etc.
        for alias, split_name in split_aliases.items():
            if part.startswith(alias + "_"):
                found_split = split_name
                remainder = part[len(alias) + 1:]

                if remainder in class_aliases:
                    found_class = class_aliases[remainder]

        for alias, class_name in class_aliases.items():
            if part.endswith("_" + alias):
                found_class = class_name

    if found_split is None or found_class is None:
        return None, None

    return found_split, found_class


def discover_images(source_root):
    """Encuentra y clasifica las imágenes de entrada."""

    dataset = defaultdict(list)
    ignored = []

    for path in source_root.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        split, class_name = identify_split_and_class(path, source_root)

        if split is None or class_name is None:
            ignored.append(path)
            continue

        dataset[(split, class_name)].append(path)

    for key in dataset:
        dataset[key].sort()

    return dataset, ignored


# ============================================================
# TRANSFORMACIONES DE IMAGEN
# ============================================================

def adjust_lighting(image):
    """Exposición, contraste, gamma y balance de blancos."""

    img = image.astype(np.float32)

    # Exposición.
    exposure = random.uniform(-0.22, 0.22)
    img *= 2 ** exposure

    # Contraste.
    contrast = random.uniform(0.78, 1.25)
    brightness = random.uniform(-12, 12)

    img = (img - 127.5) * contrast + 127.5 + brightness

    # Gamma.
    gamma = random.uniform(0.78, 1.28)

    img = np.clip(img, 0, 255).astype(np.uint8)

    lut = np.array([
        ((i / 255.0) ** gamma) * 255
        for i in range(256)
    ]).astype(np.uint8)

    img = cv2.LUT(img, lut)

    # Balance de blancos moderado.
    blue_gain = random.uniform(0.94, 1.06)
    green_gain = random.uniform(0.97, 1.03)
    red_gain = random.uniform(0.94, 1.06)

    img = img.astype(np.float32)

    img[:, :, 0] *= blue_gain
    img[:, :, 1] *= green_gain
    img[:, :, 2] *= red_gain

    return np.clip(img, 0, 255).astype(np.uint8)


def adjust_color(image):
    """Variaciones pequeñas de saturación y tono."""

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)

    saturation = random.uniform(0.85, 1.15)
    value = random.uniform(0.92, 1.08)

    hsv[:, :, 1] *= saturation
    hsv[:, :, 2] *= value

    hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2], 0, 255)

    return cv2.cvtColor(
        hsv.astype(np.uint8),
        cv2.COLOR_HSV2BGR
    )


def add_soft_shadow(image):
    """Simula una sombra suave sobre una región de la imagen."""

    h, w = image.shape[:2]

    mask = np.zeros((h, w), dtype=np.float32)

    x1 = random.randint(-w // 2, w // 2)
    y1 = random.randint(-h // 2, h // 2)

    x2 = random.randint(w // 2, w + w // 2)
    y2 = random.randint(h // 2, h + h // 2)

    polygon = np.array([
        [x1, y1],
        [x2, y1 + random.randint(-h // 3, h // 3)],
        [x2, y2],
        [x1, y2 + random.randint(-h // 4, h // 4)],
    ], dtype=np.int32)

    cv2.fillPoly(mask, [polygon], 1)

    blur_size = max(3, int(min(h, w) * 0.12))
    if blur_size % 2 == 0:
        blur_size += 1

    mask = cv2.GaussianBlur(
        mask,
        (blur_size, blur_size),
        0
    )

    darkness = random.uniform(0.12, 0.32)

    result = image.astype(np.float32)
    result *= (1 - darkness * mask[:, :, None])

    return np.clip(result, 0, 255).astype(np.uint8)


def add_soft_glare(image):
    """
    Simula un reflejo difuso.

    Es una aproximación sintética; se mantiene moderada para
    evitar ocultar completamente detalles de las piezas.
    """

    h, w = image.shape[:2]

    overlay = np.zeros((h, w), dtype=np.float32)

    center_x = random.randint(0, w - 1)
    center_y = random.randint(0, h - 1)

    radius_x = random.randint(
        max(5, w // 12),
        max(6, w // 4)
    )

    radius_y = random.randint(
        max(5, h // 12),
        max(6, h // 3)
    )

    cv2.ellipse(
        overlay,
        (center_x, center_y),
        (radius_x, radius_y),
        random.uniform(0, 180),
        0,
        360,
        1.0,
        -1
    )

    blur_size = max(3, int(min(h, w) * 0.10))
    if blur_size % 2 == 0:
        blur_size += 1

    overlay = cv2.GaussianBlur(
        overlay,
        (blur_size, blur_size),
        0
    )

    intensity = random.uniform(0.10, 0.28)

    result = image.astype(np.float32)

    result += (
        overlay[:, :, None]
        * intensity
        * 255
    )

    return np.clip(result, 0, 255).astype(np.uint8)


def add_gaussian_noise(image):
    """Añade ruido gaussiano moderado."""

    sigma = random.uniform(2.0, 9.0)

    noise = np.random.normal(
        0,
        sigma,
        image.shape
    )

    result = image.astype(np.float32) + noise

    return np.clip(result, 0, 255).astype(np.uint8)


def add_poisson_noise(image):
    """Añade una aproximación de ruido dependiente de intensidad."""

    img = image.astype(np.float32) / 255.0

    scale = random.uniform(35, 90)

    noisy = np.random.poisson(
        np.clip(img * scale, 0, None)
    ) / scale

    return np.clip(noisy * 255, 0, 255).astype(np.uint8)


def add_gaussian_blur(image):
    """Desenfoque óptico ligero."""

    kernel = random.choice([3, 5])

    return cv2.GaussianBlur(
        image,
        (kernel, kernel),
        random.uniform(0.3, 1.2)
    )


def add_motion_blur(image):
    """Simula un movimiento ligero durante la captura."""

    kernel_size = random.choice([3, 5, 7])

    kernel = np.zeros(
        (kernel_size, kernel_size),
        dtype=np.float32
    )

    kernel[kernel_size // 2, :] = 1.0
    kernel /= kernel_size

    return cv2.filter2D(image, -1, kernel)


def geometric_transform(image):
    """
    Rotación, escala y desplazamiento pequeños.

    No utiliza volteos para conservar la orientación real
    de la cámara y de las piezas.
    """

    h, w = image.shape[:2]

    angle = random.uniform(-3.0, 3.0)
    scale = random.uniform(0.97, 1.04)

    shift_x = random.uniform(-0.018, 0.018) * w
    shift_y = random.uniform(-0.018, 0.018) * h

    center = (w / 2, h / 2)

    matrix = cv2.getRotationMatrix2D(
        center,
        angle,
        scale
    )

    matrix[0, 2] += shift_x
    matrix[1, 2] += shift_y

    return cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101
    )


def jpeg_compression(image):
    """Simula diferentes calidades de compresión JPEG."""

    quality = random.randint(65, 95)

    success, encoded = cv2.imencode(
        ".jpg",
        image,
        [cv2.IMWRITE_JPEG_QUALITY, quality]
    )

    if not success:
        return image

    decoded = cv2.imdecode(
        encoded,
        cv2.IMREAD_COLOR
    )

    return decoded if decoded is not None else image


# ============================================================
# AUMENTACIÓN COMBINADA
# ============================================================

def augment_image(original):
    """
    Genera una variante aleatoria.

    Cada variante puede combinar varias transformaciones.
    No todas las transformaciones se aplican en cada imagen.
    """

    image = original.copy()

    # Geometría: se aplica con alta probabilidad.
    if random.random() < 0.75:
        image = geometric_transform(image)

    # Iluminación.
    if random.random() < 0.90:
        image = adjust_lighting(image)

    # Color.
    if random.random() < 0.45:
        image = adjust_color(image)

    # Sombras.
    if random.random() < 0.25:
        image = add_soft_shadow(image)

    # Reflejos.
    if random.random() < 0.18:
        image = add_soft_glare(image)

    # Ruido gaussiano.
    if random.random() < 0.30:
        image = add_gaussian_noise(image)

    # Ruido tipo Poisson.
    if random.random() < 0.12:
        image = add_poisson_noise(image)

    # Desenfoque gaussiano.
    if random.random() < 0.18:
        image = add_gaussian_blur(image)

    # Desenfoque por movimiento.
    if random.random() < 0.10:
        image = add_motion_blur(image)

    # Compresión.
    if random.random() < 0.25:
        image = jpeg_compression(image)

    return image


# ============================================================
# PROCESAMIENTO DEL DATASET
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Aumentación de imágenes V4."
    )

    parser.add_argument(
        "--augmentations",
        type=int,
        default=AUGMENTATIONS_PER_IMAGE,
        help="Número de variantes por imagen original."
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Semilla aleatoria."
    )

    args = parser.parse_args()

    if args.augmentations < 1:
        log("ERROR: El número de aumentaciones debe ser mayor que cero.")
        sys.exit(1)

    random.seed(args.seed)
    np.random.seed(args.seed)

    log("=" * 65)
    log("AUMENTACIÓN DE DATASET V4")
    log("=" * 65)

    log(f"Origen: {SOURCE_DIR}")
    log(f"Destino: {OUTPUT_DIR}")
    log(f"Variantes por imagen: {args.augmentations}")
    log("")

    # --------------------------------------------------------
    # Comprobar origen
    # --------------------------------------------------------

    if not SOURCE_DIR.exists():
        log(f"ERROR: No existe el directorio de origen: {SOURCE_DIR}")
        sys.exit(1)

    # --------------------------------------------------------
    # Evitar sobrescribir resultados anteriores
    # --------------------------------------------------------

    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        log("")
        log("ERROR: El directorio de salida ya existe y no está vacío.")
        log(f"Directorio: {OUTPUT_DIR}")
        log("No se modificó ningún archivo.")
        log("")
        log("Si deseas comenzar de nuevo, cambia el nombre de salida")
        log("o elimina manualmente el directorio anterior.")
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Encontrar imágenes
    # --------------------------------------------------------

    log("Buscando imágenes...")

    dataset, ignored = discover_images(SOURCE_DIR)

    if not dataset:
        log("ERROR: No se encontraron imágenes con estructura reconocible.")
        sys.exit(1)

    log("")
    log("Distribución encontrada:")

    for split in SPLITS.values():
        for class_name in CLASSES:
            count = len(dataset.get((split, class_name), []))
            log(f"  {split:12s} | {class_name:12s} | {count:5d}")

    if ignored:
        log("")
        log(f"AVISO: Se ignoraron {len(ignored)} imágenes sin clase/conjunto reconocible.")
        for path in ignored[:5]:
            log(f"  - {path}")

    # Verificar que existan las tres clases y los tres conjuntos.
    missing = []

    for split in SPLITS.values():
        for class_name in CLASSES:
            if len(dataset.get((split, class_name), [])) == 0:
                missing.append(f"{split}/{class_name}")

    if missing:
        log("")
        log("ERROR: Faltan carpetas o imágenes:")
        for item in missing:
            log(f"  - {item}")
        log("")
        log("Revisa la estructura de Dataset_Car_V3/frames.")
        sys.exit(1)

    # --------------------------------------------------------
    # Calcular cantidades
    # --------------------------------------------------------

    train_originals = sum(
        len(dataset[("Train", class_name)])
        for class_name in CLASSES
    )

    validation_count = sum(
        len(dataset[("Validation", class_name)])
        for class_name in CLASSES
    )

    test_count = sum(
        len(dataset[("Test", class_name)])
        for class_name in CLASSES
    )

    total_originals = train_originals + validation_count + test_count

    expected_augmented = train_originals * args.augmentations

    expected_total = total_originals + expected_augmented

    log("")
    log("-" * 65)
    log("RESUMEN PREVIO")
    log("-" * 65)

    log(f"Imágenes originales Train:       {train_originals}")
    log(f"Variantes por imagen:            {args.augmentations}")
    log(f"Imágenes aumentadas esperadas:   {expected_augmented}")
    log(f"Validation sin modificar:       {validation_count}")
    log(f"Test sin modificar:             {test_count}")
    log(f"Total esperado:                  {expected_total}")

    log("")
    log("Iniciando procesamiento...")
    log("")

    start_time = time.time()

    processed_originals = 0
    copied_originals = 0
    generated_images = 0
    errors = 0

    # --------------------------------------------------------
    # Procesar cada conjunto y clase
    # --------------------------------------------------------

    for split in SPLITS.values():

        for class_name in CLASSES:

            images = dataset[(split, class_name)]

            output_folder = OUTPUT_DIR / split / class_name
            output_folder.mkdir(parents=True, exist_ok=True)

            log("")
            log(f"Procesando {split} / {class_name}")
            log(f"Imágenes originales: {len(images)}")

            for image_path in images:

                try:

                    image = cv2.imread(
                        str(image_path),
                        cv2.IMREAD_COLOR
                    )

                    if image is None:
                        raise ValueError("No se pudo leer la imagen.")

                    relative_name = image_path.stem

                    # ------------------------------------------------
                    # Copiar original
                    # ------------------------------------------------

                    original_output = (
                        output_folder /
                        f"{relative_name}{image_path.suffix.lower()}"
                    )

                    shutil.copy2(
                        image_path,
                        original_output
                    )

                    copied_originals += 1

                    # ------------------------------------------------
                    # Aumentar únicamente Train
                    # ------------------------------------------------

                    if split == "Train":

                        for index in range(1, args.augmentations + 1):

                            augmented = augment_image(image)

                            output_name = (
                                f"{relative_name}_aug_{index:02d}.jpg"
                            )

                            output_path = output_folder / output_name

                            success = cv2.imwrite(
                                str(output_path),
                                augmented,
                                [
                                    cv2.IMWRITE_JPEG_QUALITY,
                                    95
                                ]
                            )

                            if success:
                                generated_images += 1
                            else:
                                errors += 1
                                log(f"ERROR al guardar: {output_path}")

                    processed_originals += 1

                    # ------------------------------------------------
                    # Progreso
                    # ------------------------------------------------

                    if processed_originals % PROGRESS_EVERY == 0:

                        elapsed = time.time() - start_time

                        progress = (
                            processed_originals / total_originals
                        ) * 100

                        log(
                            f"[PROGRESO] "
                            f"{processed_originals}/{total_originals} "
                            f"({progress:.1f}%) | "
                            f"Copiadas: {copied_originals} | "
                            f"Aumentadas: {generated_images} | "
                            f"Errores: {errors} | "
                            f"Tiempo: {elapsed / 60:.1f} min"
                        )

                except Exception as error:

                    errors += 1

                    log(
                        f"ERROR procesando {image_path.name}: {error}"
                    )

    # --------------------------------------------------------
    # Resumen final
    # --------------------------------------------------------

    elapsed = time.time() - start_time

    actual_total = copied_originals + generated_images

    log("")
    log("=" * 65)
    log("PROCESAMIENTO FINALIZADO")
    log("=" * 65)

    log(f"Originales procesadas:       {processed_originals}")
    log(f"Originales copiadas:         {copied_originals}")
    log(f"Variantes generadas:         {generated_images}")
    log(f"Errores:                     {errors}")
    log(f"Total de imágenes:           {actual_total}")
    log(f"Tiempo total:                {elapsed / 60:.2f} minutos")

    log("")
    log("Distribución final:")

    for split in SPLITS.values():

        for class_name in CLASSES:

            folder = OUTPUT_DIR / split / class_name

            if folder.exists():

                count = sum(
                    1 for path in folder.iterdir()
                    if path.is_file()
                    and path.suffix.lower() in IMAGE_EXTENSIONS
                )

                log(
                    f"  {split:12s} | "
                    f"{class_name:12s} | "
                    f"{count:6d}"
                )

    log("")
    log(f"Dataset guardado en: {OUTPUT_DIR.resolve()}")

    if generated_images == expected_augmented and errors == 0:
        log("")
        log("RESULTADO: Se generaron todas las imágenes esperadas.")
    else:
        log("")
        log("AVISO: El resultado difiere de la cantidad esperada.")
        log(f"Esperadas: {expected_augmented} aumentadas.")
        log(f"Generadas: {generated_images} aumentadas.")

    log("=" * 65)


if __name__ == "__main__":
    main()
