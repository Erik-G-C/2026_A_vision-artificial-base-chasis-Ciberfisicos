from pathlib import Path
from datetime import datetime
import shutil
import math

ROOT = Path("Dataset_Detection_V1")
PROPOSED = Path("recuperacion_etiquetas_sift/labels/OK/Train")

EXPECTED = 361

if not ROOT.exists() or not PROPOSED.exists():
    raise SystemExit("ERROR: No se encontró el dataset o la carpeta de propuestas.")

proposals = sorted(PROPOSED.glob("*/*.txt"))

if len(proposals) != EXPECTED:
    raise SystemExit(f"ERROR: Se esperaban {EXPECTED} propuestas; hay {len(proposals)}.")

operations = []

for src in proposals:
    class_name = src.parent.name
    if class_name not in ("Base", "Chasis"):
        raise SystemExit(f"Clase inesperada: {class_name}")

    dst = ROOT / "labels" / "Train" / class_name / src.name

    if not dst.exists():
        raise SystemExit(f"ERROR: No existe la etiqueta original: {dst}")

    if dst.stat().st_size != 0:
        raise SystemExit(f"ERROR: La etiqueta original no está vacía: {dst}")

    lines = src.read_text().splitlines()
    if not lines:
        raise SystemExit(f"ERROR: Propuesta vacía: {src}")

    for line in lines:
        v = line.split()
        if len(v) != 5:
            raise SystemExit(f"Formato inválido: {src}")

        cls = int(v[0])
        x, y, w, h = map(float, v[1:])

        if cls not in (0, 1):
            raise SystemExit(f"Clase inválida: {src}")
        if not all(map(math.isfinite, [x, y, w, h])):
            raise SystemExit(f"Valor no finito: {src}")
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise SystemExit(f"Coordenadas inválidas: {src}")

    operations.append((src, dst))

if len(operations) != EXPECTED:
    raise SystemExit("ERROR: La cantidad de operaciones no coincide.")

# Crear respaldo fuera del dataset
backup = Path(
    "respaldo_etiquetas_antes_sift_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

if backup.exists():
    raise SystemExit(f"ERROR: Ya existe el respaldo: {backup}")

# Respaldar los TXT vacíos originales
for src, dst in operations:
    relative = dst.relative_to(ROOT)
    backup_path = backup / relative
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dst, backup_path)

# Integrar propuestas
try:
    for src, dst in operations:
        shutil.copy2(src, dst)
except Exception:
    print("ERROR durante la integración. Restaurando respaldo...")
    for src, dst in operations:
        relative = dst.relative_to(ROOT)
        backup_path = backup / relative
        if backup_path.exists():
            shutil.copy2(backup_path, dst)
    raise

print("\n========== INTEGRACIÓN COMPLETADA ==========")
print(f"Etiquetas integradas: {len(operations)}")
print(f"Respaldo original: {backup}")
print("Las imágenes no fueron modificadas.")
