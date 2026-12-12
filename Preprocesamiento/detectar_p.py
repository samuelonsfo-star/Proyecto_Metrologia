"""
detectar_p.py
Encuentra P: la fila (contada desde arriba) donde está la superficie del agua en una foto.

Uso:
    python detectar_p.py foto.jpg
    python detectar_p.py foto.jpg --roi 500 600 200 1800
    python detectar_p.py carpeta_de_fotos/ --roi 500 600 200 1800

    --roi x0 x1 y0 y1  -> rectángulo donde buscar (columnas x0..x1, filas y0..y1)
    --canal r|g|b|gris -> canal de color a usar (rojo por defecto, sirve para agua azul)

Por cada foto guarda una imagen *_diag.png con la línea detectada y el perfil,
para revisar a ojo que el algoritmo no se haya equivocado.
Con una carpeta, además guarda resultados_P.csv con el P de cada foto.

Solo usa numpy (la matemática), Pillow (abrir fotos) y matplotlib (gráficas).
"""

import argparse
import csv
import os

import numpy as np
from PIL import Image, ImageOps
import matplotlib
matplotlib.use("Agg")  # para guardar gráficas sin abrir ventanas
import matplotlib.pyplot as plt


# ---------------------------------------------------------------
# 1. Cargar la foto como una matriz de números
# ---------------------------------------------------------------
def cargar_imagen(ruta):
    img = Image.open(ruta)
    # Los celulares guardan la rotación aparte (EXIF); esto la aplica
    # para que la foto quede derecha y las filas sean de verdad "de arriba a abajo".
    img = ImageOps.exif_transpose(img).convert("RGB")
    return np.asarray(img)  # forma: (filas, columnas, 3) con valores 0..255


# ---------------------------------------------------------------
# 2. Perfil vertical: un valor de brillo por cada fila del recorte
# ---------------------------------------------------------------
def perfil_vertical(img, roi, canal="r"):
    x0, x1, y0, y1 = roi
    recorte = img[y0:y1, x0:x1, :].astype(float)

    if canal == "gris":
        valores = recorte.mean(axis=2)
    else:
        indice = {"r": 0, "g": 1, "b": 2}[canal]
        valores = recorte[:, :, indice]

    # Mediana por fila (no promedio): si una columna tiene un reflejo
    # brillante del vidrio, la mediana lo ignora.
    return np.median(valores, axis=1)


def suavizar(perfil, ventana=7):
    # Promedio móvil: cada punto pasa a ser el promedio de sus vecinos.
    # Quita el ruido fino de la cámara sin correr el borde.
    nucleo = np.ones(ventana) / ventana
    return np.convolve(perfil, nucleo, mode="same")


# ---------------------------------------------------------------
# 3. Buscar el borde: la caída de brillo más fuerte (aire claro -> agua oscura)
# ---------------------------------------------------------------
def encontrar_borde(perfil, margen=10):
    # diferencia[i] = perfil[i+1] - perfil[i]  (cuánto cambia el brillo de una fila a la siguiente)
    diferencia = np.diff(perfil)

    # Ignoramos los bordes del recorte, donde el suavizado deja valores raros
    zona = diferencia[margen:-margen]
    i = int(np.argmin(zona)) + margen  # la caída más negativa

    # Afinar a subpíxel: ajustamos una parábola con el mínimo y sus dos vecinos
    # y tomamos el vértice. Así P puede valer, por ejemplo, 1250.37
    a, b, c = diferencia[i - 1], diferencia[i], diferencia[i + 1]
    denominador = a - 2 * b + c
    corrimiento = 0.5 * (a - c) / denominador if denominador != 0 else 0.0

    # +0.5 porque la diferencia i está "entre" la fila i y la fila i+1
    posicion = i + 0.5 + corrimiento

    # Contraste: qué tan grande es el salto de brillo. Si es muy pequeño,
    # probablemente no encontró el agua sino ruido.
    contraste = perfil[max(i - 15, 0)] - perfil[min(i + 15, len(perfil) - 1)]
    return posicion, contraste, diferencia


def detectar_p(img, roi, canal="r", ventana=7):
    perfil = suavizar(perfil_vertical(img, roi, canal), ventana)
    posicion, contraste, diferencia = encontrar_borde(perfil)
    P = roi[2] + posicion  # pasar de "fila dentro del recorte" a "fila de la foto"
    return P, contraste, perfil, diferencia


# ---------------------------------------------------------------
# 4. Imagen de diagnóstico para revisar a ojo
# ---------------------------------------------------------------
def guardar_diagnostico(img, roi, P, perfil, diferencia, ruta_salida, titulo=""):
    x0, x1, y0, y1 = roi
    filas = np.arange(y0, y0 + len(perfil))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 8),
                                   gridspec_kw={"width_ratios": [1.3, 1]})

    # Izquierda: la foto con el recorte (verde) y el borde detectado (rojo)
    ax1.imshow(img)
    ax1.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                fill=False, edgecolor="lime", linewidth=1.5))
    ax1.axhline(P, color="red", linewidth=1.2)
    ax1.set_title(f"{titulo}\nP = {P:.2f}")
    ax1.set_xlabel("columna (px)")
    ax1.set_ylabel("fila (px)")

    # Derecha: el perfil de brillo y su derivada, con la fila como eje vertical
    ax2.plot(perfil, filas, label="brillo (perfil)")
    ax2.plot(diferencia, filas[:-1] + 0.5, label="cambio fila a fila")
    ax2.axhline(P, color="red", linewidth=1.2, label="P detectado")
    ax2.invert_yaxis()  # para que coincida con la foto (fila 0 arriba)
    ax2.set_xlabel("valor")
    ax2.legend(loc="lower left")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(ruta_salida, dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------
# 5. Programa principal
# ---------------------------------------------------------------
EXTENSIONES = (".jpg", ".jpeg", ".png", ".heic")


def roi_por_defecto(img):
    # Si no nos dan recorte: una franja delgada en el centro, de arriba a abajo
    filas, columnas = img.shape[:2]
    centro = columnas // 2
    ancho = max(columnas // 40, 10)
    return (centro - ancho, centro + ancho, 20, filas - 20)


def procesar_foto(ruta, roi, canal):
    img = cargar_imagen(ruta)
    if roi is None:
        roi = roi_por_defecto(img)
    P, contraste, perfil, diferencia = detectar_p(img, roi, canal)

    base, _ = os.path.splitext(ruta)
    guardar_diagnostico(img, roi, P, perfil, diferencia,
                        base + "_diag.png", os.path.basename(ruta))

    aviso = "  <- contraste bajo, revisar" if contraste < 20 else ""
    print(f"{os.path.basename(ruta)}: P = {P:.2f}  (contraste {contraste:.0f}){aviso}")
    return P, contraste


def main():
    parser = argparse.ArgumentParser(description="Detecta la fila P del nivel del agua.")
    parser.add_argument("ruta", help="una foto o una carpeta con fotos")
    parser.add_argument("--roi", nargs=4, type=int, metavar=("X0", "X1", "Y0", "Y1"))
    parser.add_argument("--canal", default="r", choices=["r", "g", "b", "gris"])
    args = parser.parse_args()

    if os.path.isdir(args.ruta):
        fotos = sorted(f for f in os.listdir(args.ruta)
                       if f.lower().endswith(EXTENSIONES) and "_diag" not in f)
        ruta_csv = os.path.join(args.ruta, "resultados_P.csv")
        with open(ruta_csv, "w", newline="") as archivo:
            escritor = csv.writer(archivo)
            escritor.writerow(["foto", "P", "contraste"])
            for f in fotos:
                P, contraste = procesar_foto(os.path.join(args.ruta, f), args.roi, args.canal)
                escritor.writerow([f, f"{P:.2f}", f"{contraste:.1f}"])
        print(f"\nGuardado: {ruta_csv}")
    else:
        procesar_foto(args.ruta, args.roi, args.canal)


if __name__ == "__main__":
    main()
