"""
perfil_botella.py
Mide el diámetro interno de la botella a cada altura, usando las fotos del último escalón
(540 mL), donde el agua llena el cuerpo, el hombro y el cuello.

Idea: en cada fila de la foto, el agua azul ocupa todo el ancho interno de la botella.
    ancho en píxeles / px_por_mm  ->  diámetro en mm
    fila -> d (mm desde la regla) -> h con la curva patrón
Así obtenemos D(h): el perfil de la botella. Girándolo alrededor del eje tenemos un sólido
de revolución, y el volumen sale de la integral  V = ∫ (π/4) D(z)^2 dz.

Uso (desde la carpeta Preprocesamiento):
    python perfil_botella.py ../Imagenes/540 --modelo ../Datos/modelo_curva_patron.json --salida ../Datos

Guarda:
    perfil_botella.csv  -> h_mm, D_mm (promedio de las fotos), s_D_mm (desviación entre fotos)
"""

import argparse
import csv
import json
import os

import numpy as np

from detectar_p import cargar_imagen, analizar_foto, es_foto

UMBRAL_AZUL = -60      # rojo - azul por debajo de esto = agua
HUECO_MAXIMO = 60      # px: reflejos blancos dentro del agua cortan el azul; unimos huecos menores a esto
PASO_H = 0.5           # mm: resolución del perfil final
H_MINIMO = 5.0         # mm: más abajo ya no es la botella (fondo y reflejo en la mesa)


def ancho_agua(fila_rb, eje_x):
    """Ancho del bloque azul que contiene el eje de la botella (uniendo huecos por reflejos)."""
    azul = np.nonzero(fila_rb < UMBRAL_AZUL)[0]
    if len(azul) == 0:
        return np.nan
    bloques = np.split(azul, np.nonzero(np.diff(azul) > HUECO_MAXIMO)[0] + 1)
    for b in bloques:
        if b[0] <= eje_x <= b[-1]:
            return b[-1] - b[0] + 1
    return np.nan


def perfil_de_una_foto(ruta, coef):
    img = cargar_imagen(ruta)
    r = analizar_foto(img)
    rb = img[:, :, 0] - img[:, :, 2]

    filas = np.arange(int(r["P"]) + 8, img.shape[0])   # desde un poco debajo de la superficie
    anchos = np.array([ancho_agua(rb[y], r["eje_x"]) for y in filas])

    # el fondo de la botella: donde el agua deja de ocupar al menos la mitad del ancho máximo
    valido = anchos > 0.5 * np.nanmax(anchos)
    ultima = np.nonzero(valido)[0][-1]
    filas, anchos = filas[:ultima], anchos[:ultima]

    d = (filas - r["regla_y"]) / r["px_por_mm"]                 # mm desde la regla (en la foto)
    h = np.polynomial.Polynomial(coef)(d)                       # curva patrón -> altura en mm
    D = anchos / r["px_por_mm"]                                 # diámetro en mm

    # Por debajo de h ≈ 5 mm está el fondo de la botella y el reflejo azul sobre la mesa: no es perfil
    dentro = h > H_MINIMO
    return h[dentro], D[dentro]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("carpeta", help="carpeta con las fotos del escalón más alto (540)")
    parser.add_argument("--modelo", default=os.path.join("..", "Datos", "modelo_curva_patron.json"))
    parser.add_argument("--salida", default=os.path.join("..", "Datos"))
    args = parser.parse_args()

    coef = json.load(open(args.modelo))["coeficientes_d"]

    perfiles = []
    for f in sorted(filter(es_foto, os.listdir(args.carpeta))):
        h, D = perfil_de_una_foto(os.path.join(args.carpeta, f), coef)
        perfiles.append((h, D))
        print(f"{f}: perfil de h = {h.min():.1f} a {h.max():.1f} mm")

    # Pasar todas las fotos a una misma rejilla de alturas y promediar
    h_min = max(p[0].min() for p in perfiles)
    h_max = min(p[0].max() for p in perfiles)
    rejilla = np.arange(np.ceil(h_min), np.floor(h_max), PASO_H)
    matriz = []
    for h, D in perfiles:
        orden = np.argsort(h)
        D_suave = np.convolve(D[orden], np.ones(5) / 5, mode="same")   # quitar ruido de 1-2 px
        matriz.append(np.interp(rejilla, h[orden], D_suave))
    matriz = np.array(matriz)
    D_prom = matriz.mean(axis=0)
    D_desv = matriz.std(axis=0, ddof=1)

    ruta = os.path.join(args.salida, "perfil_botella.csv")
    with open(ruta, "w", newline="") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["h_mm", "D_mm", "s_D_mm"])
        for h, D, s in zip(rejilla, D_prom, D_desv):
            escritor.writerow([f"{h:.1f}", f"{D:.3f}", f"{s:.3f}"])
    print(f"\nPerfil guardado en {ruta}  ({len(rejilla)} alturas)")


if __name__ == "__main__":
    main()
