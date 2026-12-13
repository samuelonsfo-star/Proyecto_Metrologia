"""
unir_datos.py
Junta las 89 detecciones (una por foto) con las etiquetas de la regla (una por escalón)
y deja UNA fila por escalón: el dataset para entrenar la curva patrón.

Entradas:
    ../Datos/resultados_P.csv   -> sale de detectar_p.py (volumen_ml, foto, d_mm, ...)
    ../Datos/etiquetas.csv      -> volumen_ml, h_afinada_cm, h_en_vivo_cm

Salida:
    ../Datos/dataset_escalones.csv con columnas:
        volumen_ml   -> volumen agregado con la jeringa (referencia, NO se usa para entrenar)
        n_fotos      -> cuántas fotos tiene el escalón
        d_mm         -> promedio de d en el escalón (entrada del modelo)
        s_d_mm       -> desviación estándar de d entre las fotos (repetibilidad)
        u_d_mm       -> incertidumbre del promedio = s / raíz(n)   (tipo A)
        h_mm         -> etiqueta: lectura afinada de la regla, en mm (salida del modelo)
        h_vivo_mm    -> lectura en vivo, en mm (para estimar la incertidumbre de lectura)

Uso (desde la carpeta Modelo):
    python unir_datos.py
"""

import csv
import os
from collections import defaultdict

import numpy as np

CARPETA_DATOS = os.path.join("..", "Datos")
MAX_DESVIACION_MM = 1.0   # si una foto se aleja más que esto de la mediana de su escalón, se descarta


def leer_detecciones(ruta):
    por_escalon = defaultdict(list)   # volumen -> lista de (foto, d_mm)
    with open(ruta, newline="") as archivo:
        for fila in csv.DictReader(archivo):
            por_escalon[int(fila["volumen_ml"])].append((fila["foto"], float(fila["d_mm"])))
    return por_escalon


def leer_etiquetas(ruta):
    etiquetas = {}
    with open(ruta, newline="") as archivo:
        for fila in csv.DictReader(archivo):
            etiquetas[int(fila["volumen_ml"])] = (float(fila["h_afinada_cm"]) * 10,   # cm -> mm
                                                 float(fila["h_en_vivo_cm"]) * 10)
    return etiquetas


def main():
    detecciones = leer_detecciones(os.path.join(CARPETA_DATOS, "resultados_P.csv"))
    etiquetas = leer_etiquetas(os.path.join(CARPETA_DATOS, "etiquetas.csv"))

    filas = []
    for volumen in sorted(detecciones):
        if volumen not in etiquetas:
            print(f"AVISO: el escalón {volumen} mL no tiene etiqueta, se omite")
            continue

        fotos = [f for f, _ in detecciones[volumen]]
        d = np.array([v for _, v in detecciones[volumen]])

        # Limpieza: descartar fotos muy alejadas de la mediana del escalón
        mediana = np.median(d)
        buenas = np.abs(d - mediana) <= MAX_DESVIACION_MM
        for foto, ok in zip(fotos, buenas):
            if not ok:
                print(f"Descartada {foto}: d se aleja más de {MAX_DESVIACION_MM} mm de la mediana")
        d = d[buenas]

        n = len(d)
        s = d.std(ddof=1)          # ddof=1: desviación estándar muestral (divide entre n-1)
        h, h_vivo = etiquetas[volumen]
        filas.append([volumen, n, d.mean(), s, s / np.sqrt(n), h, h_vivo])

    ruta_salida = os.path.join(CARPETA_DATOS, "dataset_escalones.csv")
    with open(ruta_salida, "w", newline="") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["volumen_ml", "n_fotos", "d_mm", "s_d_mm", "u_d_mm", "h_mm", "h_vivo_mm"])
        for v, n, d, s, u, h, hv in filas:
            escritor.writerow([v, n, f"{d:.3f}", f"{s:.3f}", f"{u:.3f}", f"{h:.1f}", f"{hv:.1f}"])

    print(f"\n{len(filas)} escalones guardados en {ruta_salida}\n")
    print(" volumen  n    d_mm    s_d    h_mm")
    for v, n, d, s, u, h, hv in filas:
        print(f"{v:7d}  {n}  {d:7.2f}  {s:5.3f}  {h:6.1f}")


if __name__ == "__main__":
    main()
