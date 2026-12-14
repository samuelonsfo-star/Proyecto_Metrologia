"""
detectar_p.py  (versión 2)
De cada foto saca:
    P          -> fila (desde arriba) donde está la superficie del agua
    regla_y    -> fila del borde superior de la regla
    px_por_mm  -> cuántos píxeles mide 1 mm en ESA foto (medido con las marcas de la regla)
    d_mm       -> distancia, en mm, desde el borde superior de la regla hasta el agua

¿Por qué d_mm y no solo P?
    Entre escalones la cámara se movió (cambió de altura y de distancia). Entonces la misma
    altura de agua cae en filas P distintas según la foto. La regla sí está siempre en el
    mismo lugar físico, así que medir el agua "respecto a la regla y en mm" corrige ese movimiento:
        d_mm = (P - regla_y) / px_por_mm
    Esa es la entrada que usaremos en la curva patrón.

Uso (desde la carpeta Preprocesamiento):
    python detectar_p.py ../Imagenes/30/301.heic      -> una sola foto (para probar)
    python detectar_p.py ../Imagenes                  -> todas (una subcarpeta por escalón: 30, 60, ..., 540)

Guarda:
    resultados_P.csv                          -> una fila por foto
    diagnosticos/<escalon>/<foto>_diag.png    -> la foto con lo detectado, para revisar a ojo

Necesita: numpy, pillow, matplotlib y pillow-heif (para las fotos .heic del iPhone)
"""

import argparse
import csv
import os

import numpy as np
from PIL import Image, ImageOps
import matplotlib
matplotlib.use("Agg")  # guardar gráficas sin abrir ventanas
import matplotlib.pyplot as plt

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIC_DISPONIBLE = True
except ImportError:
    HEIC_DISPONIBLE = False

EXTENSIONES = (".jpg", ".jpeg", ".png", ".heic")

# Ajustes (en píxeles de la foto original de 3024 x 4032)
MEDIO_ANCHO_FRANJA = 40   # la franja de búsqueda mide 80 px de ancho: cabe dentro del cuello de la botella
VENTANA_SUAVIZADO = 9     # promedio móvil del perfil
FILAS_SOSTENIDAS = 15     # el cambio de color debe mantenerse estas filas (para no confundirse con ruido)
FRACCION_UMBRAL = 0.65    # el borde es donde el perfil ya recorrió el 65 % del camino de "aire" a "agua"


# ---------------------------------------------------------------
# 1. Cargar la foto
# ---------------------------------------------------------------
def cargar_imagen(ruta):
    if ruta.lower().endswith(".heic") and not HEIC_DISPONIBLE:
        raise RuntimeError("para abrir fotos .heic instala primero: pip install pillow-heif")
    img = ImageOps.exif_transpose(Image.open(ruta)).convert("RGB")  # enderezar según el celular
    return np.asarray(img).astype(np.int16)  # int16 para poder restar sin desbordar


def rojo_menos_azul(img):
    # Agua azul -> muy negativo. Tela, mesa, texto, plástico (grises) -> cerca de 0. Regla naranja -> positivo.
    return img[:, :, 0] - img[:, :, 2]


# ---------------------------------------------------------------
# 2. La regla: dónde está y cuántos píxeles mide 1 mm en esta foto
# ---------------------------------------------------------------
def medir_regla(img):
    rojo, azul = img[:, :, 0], img[:, :, 2]
    naranja = ((rojo - azul) > 90) & (rojo > 170)

    # Zona de la regla: es la franja naranja MÁS ALTA de la foto (20 cm de alto). Así no la
    # confundimos con otras cosas naranjas o rojas que salgan en la foto (ropa, cuadernos...).
    alto = naranja.sum(axis=0)
    if alto.max() < 0.25 * img.shape[0]:
        raise RuntimeError("no encontré la regla: debe verse completa, parada al lado de la botella")
    cols = np.nonzero(alto > 0.5 * alto.max())[0]
    bloques = np.split(cols, np.nonzero(np.diff(cols) > 25)[0] + 1)
    bloque = max(bloques, key=lambda g: alto[g].sum())
    c0 = max(int(bloque[0]) - 150, 0)
    c1 = min(int(bloque[-1]) + 150, img.shape[1])
    zona = naranja[:, c0:c1]

    # Altura aproximada del borde superior: primera fila con bastante naranja (dentro de la zona)
    y_aprox = np.nonzero(zona[:, ::4].sum(axis=1) > 40)[0][0]

    # Columnas de la regla, mirando solo su parte de arriba (ahí no la tapa la botella)
    conteo = zona[y_aprox + 30:y_aprox + 330, :].sum(axis=0)
    columnas = np.nonzero(conteo > 0.3 * conteo.max())[0]
    grupos = np.split(columnas, np.nonzero(np.diff(columnas) > 25)[0] + 1)
    grupos = [g for g in grupos if len(g) >= 100]   # la regla: el primer bloque ancho
    if not grupos:
        raise RuntimeError("no encontré la regla: debe verse completa, parada al lado de la botella")
    x0, x1 = int(grupos[0][0]) + c0, int(grupos[0][-1]) + c0

    # Borde superior con precisión subpíxel: donde la fracción de naranja cruza 50 %
    centro = (x0 + x1) // 2
    fraccion = naranja[:, centro - 60:centro + 60].mean(axis=1)
    i = int(np.argmax(fraccion > 0.5))
    regla_y = (i - 1) + (0.5 - fraccion[i - 1]) / (fraccion[i] - fraccion[i - 1])

    # Escala: las marcas de 1 mm forman un patrón que se repite. La transformada de Fourier
    # encuentra cada cuántos píxeles se repite -> eso es px por mm.
    gris = img.mean(axis=2)
    tira = gris[int(regla_y) + 80:int(regla_y) + 1300, x0 + 4:x0 + 30].mean(axis=1)  # ~10 cm de marcas cortas
    tira = tira - np.convolve(tira, np.ones(41) / 41, mode="same")  # quitar cambios lentos de luz
    tira = tira[30:-30] * np.hanning(len(tira) - 60)
    n = 1 << 18
    espectro = np.abs(np.fft.rfft(tira, n))
    frecuencias = np.fft.rfftfreq(n)
    zona = (frecuencias > 1 / 14) & (frecuencias < 1 / 10.5)   # buscamos periodos de 10.5 a 14 px
    px_por_mm = 1 / frecuencias[np.argmax(np.where(zona, espectro, 0))]

    return regla_y, px_por_mm, (x0, x1)


# ---------------------------------------------------------------
# 3. El agua: eje de la botella y borde superior del agua
# ---------------------------------------------------------------
def eje_botella(rb):
    # Columna central de los píxeles azules (mirando la foto reducida, es más rápido)
    reducida = rb[::8, ::8]
    _, xs = np.nonzero(reducida < -40)
    return int(np.median(xs)) * 8


def perfil_vertical(rb, eje_x):
    franja = rb[:, eje_x - MEDIO_ANCHO_FRANJA:eje_x + MEDIO_ANCHO_FRANJA]
    perfil = np.median(franja, axis=1)    # mediana: ignora reflejos y texto
    nucleo = np.ones(VENTANA_SUAVIZADO) / VENTANA_SUAVIZADO
    return np.convolve(perfil, nucleo, mode="same")


def primera_fila_sostenida(perfil, umbral, desde):
    # Primera fila (de arriba hacia abajo) donde el perfil baja del umbral y SE QUEDA abajo
    for i in range(desde, len(perfil) - FILAS_SOSTENIDAS):
        if perfil[i:i + FILAS_SOSTENIDAS].max() < umbral:
            return i
    raise RuntimeError("no se encontró el borde del agua")


def borde_agua(perfil, desde):
    """
    Buscamos el nivel del aire y el del agua, y el borde es donde el perfil ya recorrió
    el 65 % del camino entre los dos. Con la cámara por encima del agua, la superficie se ve
    como una elipse: arriba una línea azul tenue (el borde de atrás) y abajo el azul fuerte
    (el borde de adelante). El 65 % deja pasar la línea tenue y marca SIEMPRE el borde de
    adelante, que es el que se ve en todas las fotos. Tomamos el PRIMER cruce desde arriba,
    así que lo que esté dentro del agua (texto del lote, reflejos) no lo confunde.
    """
    nivel_aire = np.median(perfil[desde - 150:desde])
    i0 = primera_fila_sostenida(perfil, nivel_aire - 40, desde)       # dónde empieza el azul
    nivel_agua = np.percentile(perfil[i0:i0 + 400], 10)
    umbral = nivel_aire + FRACCION_UMBRAL * (nivel_agua - nivel_aire)

    i = primera_fila_sostenida(perfil, umbral, max(i0 - 30, desde))
    if perfil[i - 1] <= umbral:
        # Ya estaba "en agua" desde que empezó a buscar: no hay un cruce de aire a agua.
        # Pasa cuando detrás de la botella hay cosas azules u oscuras (fondo no liso).
        raise RuntimeError("no encontré un borde claro del agua: revisa que detrás de la botella "
                           "haya un fondo claro y liso (tela o papel blanco)")
    # interpolación lineal entre la fila i-1 (arriba del umbral) y la fila i (abajo): subpíxel
    P = (i - 1) + (perfil[i - 1] - umbral) / (perfil[i - 1] - perfil[i])
    contraste = nivel_aire - nivel_agua
    return P, contraste, umbral


# ---------------------------------------------------------------
# 4. Todo junto para una foto
# ---------------------------------------------------------------
def analizar_foto(img):
    rb = rojo_menos_azul(img)
    regla_y, px_por_mm, regla_x = medir_regla(img)
    eje_x = eje_botella(rb)
    perfil = perfil_vertical(rb, eje_x)
    P, contraste, umbral = borde_agua(perfil, desde=int(regla_y))
    d_mm = (P - regla_y) / px_por_mm

    # Comprobación: debajo del borde encontrado tiene que haber AGUA hasta cerca del fondo.
    # Si lo azul que encontró era algo del fondo de la foto (un toldo, una pared pintada),
    # debajo aparece botella vacía y el resultado no sirve. En las 89 fotos del experimento
    # al menos el 87 % de esas filas es agua; pedimos 60 %.
    fondo_y = int(regla_y + 185 * px_por_mm)          # unos 15 mm por encima de la mesa
    if fondo_y > int(P) + 70:
        agua_debajo = np.mean(perfil[int(P) + 20:fondo_y] < umbral)
        if agua_debajo < 0.6:
            raise RuntimeError("el borde que encontré no es el del agua (debajo no hay agua): "
                               "probablemente detrás de la botella hay algo azul u oscuro")
    return dict(P=P, eje_x=eje_x, regla_y=regla_y, px_por_mm=px_por_mm, d_mm=d_mm,
                contraste=contraste, perfil=perfil, umbral=umbral, regla_x=regla_x)


def guardar_diagnostico(img, r, ruta_salida, titulo):
    # Recorte alrededor de la botella y la regla, para que se vea bien
    x_izq = max(r["eje_x"] - 700, 0)
    x_der = min(r["regla_x"][1] + 150, img.shape[1])
    y_arr = max(int(r["regla_y"]) - 150, 0)
    y_aba = min(int(r["P"]) + 500, img.shape[0])
    paso = 2  # mostrar a la mitad de resolución
    recorte = img[y_arr:y_aba:paso, x_izq:x_der:paso].astype(np.uint8)
    extension = [x_izq, x_der, y_aba, y_arr]  # para que los ejes sigan en píxeles de la foto original

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 9), gridspec_kw={"width_ratios": [1.4, 1]})
    ax1.imshow(recorte, extent=extension)
    ax1.axvspan(r["eje_x"] - MEDIO_ANCHO_FRANJA, r["eje_x"] + MEDIO_ANCHO_FRANJA,
                color="lime", alpha=0.25, label="franja de búsqueda")
    ax1.axhline(r["P"], color="red", lw=1.2, label="agua (P)")
    ax1.axhline(r["regla_y"], color="magenta", lw=1.2, label="borde superior de la regla")
    ax1.set_title(f"{titulo}\nP = {r['P']:.1f}   d = {r['d_mm']:.2f} mm   escala = {r['px_por_mm']:.3f} px/mm")
    ax1.legend(loc="lower left", fontsize=8)

    filas = np.arange(len(r["perfil"]))
    zona = slice(y_arr, y_aba)
    ax2.plot(r["perfil"][zona], filas[zona], label="rojo − azul (franja)")
    ax2.axvline(r["umbral"], color="gray", ls="--", label="umbral 65 %")
    ax2.axhline(r["P"], color="red", lw=1.2)
    ax2.axhline(r["regla_y"], color="magenta", lw=1.2)
    ax2.set_ylim(y_aba, y_arr)
    ax2.set_xlabel("rojo − azul")
    ax2.grid(alpha=0.3)
    ax2.legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    fig.savefig(ruta_salida, dpi=80)
    plt.close(fig)


def procesar_foto(ruta, ruta_diag=None):
    r = analizar_foto(cargar_imagen(ruta))
    if ruta_diag is None:
        ruta_diag = os.path.splitext(ruta)[0] + "_diag.png"
    guardar_diagnostico(cargar_imagen(ruta), r, ruta_diag, os.path.basename(ruta))
    aviso = "  <- contraste bajo, revisar" if r["contraste"] < 60 else ""
    print(f"{os.path.basename(ruta)}: P = {r['P']:.1f}  d = {r['d_mm']:.2f} mm  "
          f"({r['px_por_mm']:.3f} px/mm){aviso}")
    return r


# ---------------------------------------------------------------
# 5. Todas las fotos del proyecto
# ---------------------------------------------------------------
def es_foto(nombre):
    return nombre.lower().endswith(EXTENSIONES) and "_diag" not in nombre


def procesar_proyecto(carpeta_imagenes, carpeta_salida):
    # El volumen sale del nombre de la subcarpeta; se ordenan como números (30, 60, ..., 540)
    escalones = sorted((d for d in os.listdir(carpeta_imagenes)
                        if d.isdigit() and os.path.isdir(os.path.join(carpeta_imagenes, d))), key=int)
    carpeta_diag = os.path.join(carpeta_salida, "diagnosticos")
    ruta_csv = os.path.join(carpeta_salida, "resultados_P.csv")

    with open(ruta_csv, "w", newline="") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["volumen_ml", "foto", "P", "regla_y", "px_por_mm", "d_mm", "eje_x", "contraste"])
        for escalon in escalones:
            print(f"\n--- Escalón {escalon} mL ---")
            carpeta = os.path.join(carpeta_imagenes, escalon)
            os.makedirs(os.path.join(carpeta_diag, escalon), exist_ok=True)
            for f in sorted(filter(es_foto, os.listdir(carpeta))):
                ruta_diag = os.path.join(carpeta_diag, escalon, os.path.splitext(f)[0] + "_diag.png")
                try:
                    r = procesar_foto(os.path.join(carpeta, f), ruta_diag)
                    escritor.writerow([escalon, f, f"{r['P']:.2f}", f"{r['regla_y']:.2f}",
                                       f"{r['px_por_mm']:.4f}", f"{r['d_mm']:.3f}",
                                       r["eje_x"], f"{r['contraste']:.1f}"])
                except Exception as error:  # una foto con problemas no debe tumbar todo
                    print(f"{f}: ERROR -> {error}")

    print(f"\nGuardado: {ruta_csv}")
    print(f"Imágenes de diagnóstico en: {carpeta_diag}")


def main():
    parser = argparse.ArgumentParser(description="Detecta el nivel del agua y la escala de la regla.")
    parser.add_argument("ruta", help="una foto, o la carpeta Imagenes con subcarpetas por escalón")
    parser.add_argument("--salida", default=".", help="dónde guardar resultados (por defecto, la carpeta actual)")
    args = parser.parse_args()

    if os.path.isdir(args.ruta):
        procesar_proyecto(args.ruta, args.salida)
    else:
        procesar_foto(args.ruta)


if __name__ == "__main__":
    main()
