import csv
import json
import argparse
from pathlib import Path
from datetime import datetime
import shutil

ROOT = Path("Dataset_Detection_V1")
CSV_PATH = ROOT / "preetiquetado.csv"
LOG_DIR = ROOT / "logs"

# Los 16 falsos positivos confirmados visualmente
FALSE_POSITIVES = [
    "Train/Sin_pieza/Train_banda_Train_banda_frame_000050_aug_07.jpg",
    "Train/Sin_pieza/Train_banda_Train_banda_frame_000067_aug_15.jpg",
    "Train/Sin_pieza/Train_banda_Train_banda_frame_000071_aug_11.jpg",
    "Train/Sin_pieza/Train_banda_Train_banda_frame_000081_aug_08.jpg",
    "Train/Sin_pieza/Train_banda_Train_banda_frame_000084_aug_06.jpg",
    "Train/Sin_pieza/Train_banda_Train_banda_frame_000087_aug_08.jpg",
    "Train/Sin_pieza/Train_banda_Train_banda_frame_000108_aug_06.jpg",
    "Train/Sin_pieza/Train_banda_Train_sol_banda_frame_000014_aug_08.jpg",
    "Train/Sin_pieza/Train_banda_Train_sol_banda_frame_000015_aug_04.jpg",
    "Train/Sin_pieza/Train_banda_Train_sol_banda_frame_000018_aug_10.jpg",
    "Train/Sin_pieza/Train_banda_Train_sol_banda_frame_000021_aug_01.jpg",
    "Train/Sin_pieza/Train_banda_Train_sol_banda_frame_000021_aug_03.jpg",
    "Train/Sin_pieza/Train_banda_Train_sol_banda_frame_000021_aug_09.jpg",
    "Train/Sin_pieza/Train_banda_Train_sol_banda_frame_000028_aug_15.jpg",
    "Validation/Sin_pieza/Validation_banda_Validation_banda_frame_000018.jpg",
    "Test/Sin_pieza/Test_banda_Test_bandas_frame_000028.jpg",
]

# Esta imagen contiene una Base real y completa.
REAL_BASE = (
    "Validation/Sin_pieza/"
    "Validation_banda_Validation_banda_frame_000097.jpg"
)

def read_csv():
    with CSV_PATH.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = reader.fieldnames
    return rows, fields

def write_csv(rows, fields):
    temp = CSV_PATH.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(CSV_PATH)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--apply", action="store_true",
        help="Aplicar las correcciones. Sin este argumento solo simula."
    )
    args = parser.parse_args()

    if not CSV_PATH.is_file():
        raise SystemExit(f"No se encontró {CSV_PATH}")

    rows, fields = read_csv()
    by_path = {r["ruta_relativa"]: r for r in rows}

    # Validación previa: los 17 registros deben existir y tener 1 detección.
    all_paths = FALSE_POSITIVES + [REAL_BASE]

    for rel in all_paths:
        if rel not in by_path:
            raise SystemExit(f"ERROR: ruta no encontrada en CSV: {rel}")
        if int(by_path[rel]["detecciones"]) != 1:
            raise SystemExit(f"ERROR: detecciones inesperadas en {rel}")

        image = ROOT / "images" / rel
        label = ROOT / "labels" / Path(rel).with_suffix(".txt")

        if not image.is_file() or not label.is_file():
            raise SystemExit(f"ERROR: falta imagen o etiqueta: {rel}")

    new_base_rel = REAL_BASE.replace(
        "Validation/Sin_pieza/",
        "Validation/Base/",
        1
    )
    old_image = ROOT / "images" / REAL_BASE
    old_label = ROOT / "labels" / Path(REAL_BASE).with_suffix(".txt")
    new_image = ROOT / "images" / new_base_rel
    new_label = ROOT / "labels" / Path(new_base_rel).with_suffix(".txt")

    if new_image.exists() or new_label.exists():
        raise SystemExit(
            "ERROR: ya existe el destino de la Base en Validation/Base."
        )

    print("\n===== PLAN DE CORRECCIÓN =====")
    print("Falsos positivos que quedarán como negativos:", len(FALSE_POSITIVES))
    print("Base real que cambiará de clase: 1")
    print("Total de registros que se modificarán: 17")
    print("\nLa imagen real pasará a:")
    print(new_base_rel)

    if not args.apply:
        print("\nMODO SIMULACIÓN: no se modificó ningún archivo.")
        print("Si el plan es correcto, ejecuta después con --apply.")
        return

    # Registro compacto de reversión. No contiene copias de imágenes.
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"correccion_auditoria_{timestamp}.json"

    changes = []

    for rel in FALSE_POSITIVES:
        row = by_path[rel]
        label = ROOT / "labels" / Path(rel).with_suffix(".txt")

        changes.append({
            "action": "empty_label",
            "path": rel,
            "original_label": label.read_text(encoding="utf-8"),
            "original_csv_row": dict(row),
        })

    base_row = by_path[REAL_BASE]
    changes.append({
        "action": "move_and_reclassify",
        "old_path": REAL_BASE,
        "new_path": new_base_rel,
        "original_label": old_label.read_text(encoding="utf-8"),
        "original_csv_row": dict(base_row),
    })

    log = {
        "timestamp": timestamp,
        "description": "Corrección manual de auditoría de 17 imágenes",
        "false_positives": len(FALSE_POSITIVES),
        "real_base": REAL_BASE,
        "new_base_path": new_base_rel,
        "changes": changes,
    }

    # Se guarda el registro ANTES de tocar los archivos.
    log_path.write_text(
        json.dumps(log, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    try:
        # 16 falsos positivos: se conservan imágenes y se vacían etiquetas.
        for rel in FALSE_POSITIVES:
            row = by_path[rel]
            label = ROOT / "labels" / Path(rel).with_suffix(".txt")
            label.write_text("", encoding="utf-8")

            row["detecciones"] = "0"
            row["base"] = "0"
            row["chasis"] = "0"
            row["confianza_max"] = ""

        # Base real: mover imagen y etiqueta a la carpeta de su clase real.
        new_image.parent.mkdir(parents=True, exist_ok=True)
        new_label.parent.mkdir(parents=True, exist_ok=True)

        shutil.move(str(old_image), str(new_image))
        shutil.move(str(old_label), str(new_label))

        base_row["ruta_relativa"] = new_base_rel
        base_row["clase_origen"] = "Base"

        write_csv(rows, fields)

    except Exception as exc:
        print("\nERROR durante la aplicación:", exc)
        print("Registro de recuperación disponible en:", log_path)
        raise

    print("\n===== CORRECCIÓN APLICADA =====")
    print("16 falsos positivos: etiquetas vaciadas.")
    print("1 Base real: reclasificada y reubicada.")
    print("CSV actualizado:", CSV_PATH)
    print("Registro de cambios:", log_path)
    print("No se generaron respaldos de imágenes.")

if __name__ == "__main__":
    main()
