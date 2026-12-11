from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np
import csv
import re
import shutil
import zipfile
import math

# ============================================================
# CONFIGURACIÓN
# ============================================================

DATASET = Path("Dataset_Car_V3/frames_full")
SALIDA = Path("CVAT_Piloto_01/Seleccion_Manual_V1")

CANTIDADES = {
    "Base": 75,
    "Chasis": 75,
    "Sin_pieza": 25
}

# Máximo de candidatos por secuencia antes de buscar diversidad
MAX_CANDIDATOS_SECUENCIA = 300

EXTENSIONES = {".jpg", ".jpeg", ".png"}

# ============================================================
# IDENTIFICACIÓN DE SECUENCIAS
# ============================================================

def informacion_archivo(path):
    nombre = path.stem
    coincidencia = re.match(r"(.+)_frame_(\d+)$", nombre)

    if coincidencia:
        grupo = coincidencia.group(1)
        frame = int(coincidencia.group(2))
    else:
        grupo = nombre
        frame = -1

    return grupo, frame


def cargar_secuencias(clase):
    carpeta = DATASET / clase / "Train"

    if not carpeta.exists():
        raise FileNotFoundError(f"No existe: {carpeta}")

    archivos = sorted(
        p for p in carpeta.iterdir()
        if p.suffix.lower() in EXTENSIONES
    )

    grupos = {}

    for archivo in archivos:
        grupo, frame = informacion_archivo(archivo)
        grupos.setdefault(grupo, []).append((archivo, frame))

    return grupos


# ============================================================
# CARACTERÍSTICAS VISUALES
# ============================================================

def extraer_caracteristicas(path):
    """
    Combina:
    - Apariencia espacial RGB reducida.
    - Histogramas de color.

    No utiliza etiquetas ni información externa.
    """

    with Image.open(path) as original:
        img = original.convert("RGB")

        reducida = img.resize((24, 24))
        rgb = np.asarray(reducida, dtype=np.float32).flatten() / 255.0

        hist = []
        for canal in range(3):
            valores = np.asarray(img)[:, :, canal]
            h, _ = np.histogram(
                valores,
                bins=16,
                range=(0, 256),
                density=False
            )
            h = h.astype(np.float32)
            h /= max(h.sum(), 1)
            hist.extend(h)

    return np.concatenate([rgb, np.array(hist, dtype=np.float32) * 0.5])


# ============================================================
# DISTRIBUCIÓN DE CUPOS ENTRE SECUENCIAS
# ============================================================

def repartir_cupos(grupos, total):
    nombres = list(grupos)
    cantidades = np.array([len(grupos[n]) for n in nombres])

    if total > cantidades.sum():
        raise ValueError("No hay suficientes imágenes.")

    proporciones = cantidades / cantidades.sum()
    cupos = np.floor(proporciones * total).astype(int)

    # Repartir los lugares restantes por mayor residuo
    residuos = proporciones * total - cupos
    restantes = total - cupos.sum()

    orden = np.argsort(-residuos)

    for i in orden[:restantes]:
        cupos[i] += 1

    return dict(zip(nombres, cupos))


# ============================================================
# CANDIDATOS ESPACIADOS TEMPORALMENTE
# ============================================================

def crear_candidatos(archivos, maximo):
    archivos = sorted(archivos, key=lambda x: x[1])

    if len(archivos) <= maximo:
        return archivos

    indices = np.linspace(
        0, len(archivos) - 1,
        maximo,
        dtype=int
    )

    return [archivos[i] for i in sorted(set(indices))]


# ============================================================
# SELECCIÓN POR DIVERSIDAD VISUAL
# ============================================================

def seleccionar_diversas(archivos, cantidad):
    if cantidad == 0:
        return []

    if cantidad >= len(archivos):
        return archivos

    caracteristicas = np.stack([
        extraer_caracteristicas(path)
        for path, _ in archivos
    ])

    # Distancia euclidiana al cuadrado
    media = caracteristicas.mean(axis=0)

    # Comenzar con una imagen cercana al aspecto promedio
    dist_media = np.sum((caracteristicas - media) ** 2, axis=1)
    primero = int(np.argmin(dist_media))

    seleccionados = [primero]

    distancias_minimas = np.sum(
        (caracteristicas - caracteristicas[primero]) ** 2,
        axis=1
    )

    for _ in range(1, cantidad):
        siguiente = int(np.argmax(distancias_minimas))
        seleccionados.append(siguiente)

        nuevas_distancias = np.sum(
            (caracteristicas - caracteristicas[siguiente]) ** 2,
            axis=1
        )

        distancias_minimas = np.minimum(
            distancias_minimas,
            nuevas_distancias
        )

        distancias_minimas[seleccionados] = -1

    return [archivos[i] for i in seleccionados]


# ============================================================
# HOJAS DE CONTACTO
# ============================================================

def crear_hoja_contacto(clase, imagenes):
    columnas = 5
    ancho, alto = 240, 190
    filas = math.ceil(len(imagenes) / columnas)

    hoja = Image.new(
        "RGB",
        (columnas * ancho, filas * alto),
        "white"
    )

    draw = ImageDraw.Draw(hoja)

    for i, (archivo, _) in enumerate(imagenes):
        x = (i % columnas) * ancho
        y = (i // columnas) * alto

        with Image.open(archivo) as original:
            img = original.convert("RGB")
            img.thumbnail((ancho - 12, alto - 42))

        hoja.paste(
            img,
            (x + (ancho - img.width) // 2, y + 5)
        )

        draw.text(
            (x + 5, y + alto - 30),
            archivo.name[:34],
            fill="black"
        )

    destino = SALIDA / f"Revision_{clase}.jpg"
    hoja.save(destino, quality=90)

    print(f"Hoja de contacto: {destino}")


# ============================================================
# PROCESAMIENTO PRINCIPAL
# ============================================================

def main():
    SALIDA.mkdir(parents=True, exist_ok=True)

    destino_imagenes = SALIDA / "images"
    destino_imagenes.mkdir(exist_ok=True)

    registro = []
    resumen = {}

    for clase, cantidad in CANTIDADES.items():
        print("\n" + "=" * 60)
        print(f"Procesando {clase}: objetivo {cantidad} imágenes")

        grupos = cargar_secuencias(clase)

        total = sum(len(v) for v in grupos.values())
        print(f"Imágenes disponibles: {total}")
        print(f"Secuencias identificadas: {len(grupos)}")

        cupos = repartir_cupos(grupos, cantidad)

        seleccion_clase = []

        for grupo, archivos in grupos.items():
            cupo = cupos[grupo]

            if cupo == 0:
                continue

            candidatos = crear_candidatos(
                archivos,
                MAX_CANDIDATOS_SECUENCIA
            )

            seleccion = seleccionar_diversas(
                candidatos,
                cupo
            )

            seleccion_clase.extend(
                (archivo, frame, grupo)
                for archivo, frame in seleccion
            )

            print(
                f"  {grupo}: {len(archivos)} disponibles, "
                f"{len(seleccion)} seleccionadas"
            )

        seleccion_clase.sort(
            key=lambda x: (x[2], x[1])
        )

        for numero, (origen, frame, grupo) in enumerate(
            seleccion_clase, start=1
        ):
            nombre_destino = f"{clase}__{origen.name}"
            destino = destino_imagenes / nombre_destino

            shutil.copy2(origen, destino)

            registro.append({
                "clase": clase,
                "archivo_original": str(origen),
                "archivo_seleccionado": str(destino),
                "secuencia": grupo,
                "frame": frame,
                "orden_seleccion": numero
            })

        resumen[clase] = len(seleccion_clase)

        crear_hoja_contacto(clase, [
            (archivo, frame)
            for archivo, frame, _ in seleccion_clase
        ])

    # CSV de trazabilidad
    csv_path = SALIDA / "seleccion.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(
            f,
            fieldnames=registro[0].keys()
        )
        escritor.writeheader()
        escritor.writerows(registro)

    # ZIP para importar las imágenes a CVAT
    zip_path = SALIDA / "Seleccion_Manual_V1.zip"

    with zipfile.ZipFile(
        zip_path, "w", zipfile.ZIP_DEFLATED
    ) as z:
        for archivo in sorted(destino_imagenes.iterdir()):
            if archivo.suffix.lower() in EXTENSIONES:
                z.write(archivo, arcname=archivo.name)

    print("\n" + "=" * 60)
    print("SELECCIÓN TERMINADA")
    print("=" * 60)

    for clase, cantidad in resumen.items():
        print(f"{clase:12}: {cantidad}")

    print(f"TOTAL       : {sum(resumen.values())}")
    print(f"\nCSV: {csv_path}")
    print(f"ZIP: {zip_path}")
    print("\nEl dataset original no fue modificado.")


if __name__ == "__main__":
    main()
