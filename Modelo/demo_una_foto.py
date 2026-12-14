"""
demo_una_foto.py
Corre TODO el análisis sobre una sola foto y muestra el resultado paso a paso.
Pensado para la presentación en clase.

    Foto -> regla (borde y escala) -> borde del agua (P) -> d -> curva patrón (h)
         -> perfil de la botella (V) -> incertidumbre (GUM y Monte Carlo) -> comparación con la referencia

Uso (desde la carpeta Modelo):
    python demo_una_foto.py ../Imagenes/300/300-1.heic
    python demo_una_foto.py ../Imagenes/300/300-1.heic --mostrar     (abre las figuras al terminar)

Por defecto solo predice el volumen (V ± U). Referencia para comparar (opcional):
    --masa 312        -> masa del agua en gramos, pesada en la balanza (botella tarada, luego llena)
    o, si la foto está en una carpeta de escalón (30, 60, ..., 540), se compara con los escalones
    del experimento (cada escalón = 6 jeringazos de 5 mL ≈ 26.95 mL reales).

Ejemplo con balanza:
    python demo_una_foto.py ../Imagenes_clase/foto1.heic --masa 312 --mostrar
Genera dos figuras que se REEMPLAZAN en cada corrida:
    ../Figuras/demo/1_paso_a_paso.png   -> los 8 pasos con sus números
    ../Figuras/demo/2_resultado.png     -> la foto, el perfil, el resultado y la incertidumbre
"""

import argparse
import os
import sys

import numpy as np

# Las funciones del detector viven en Preprocesamiento
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Preprocesamiento"))
from detectar_p import cargar_imagen, analizar_foto, MEDIO_ANCHO_FRANJA  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

from incertidumbre import (cargar_contexto, altura, presupuesto, montecarlo,  # noqa: E402
                           error_normalizado, K)

VOLUMEN_NOMINAL_ESCALON = 30     # nombre de las carpetas: 30, 60, ... (6 jeringazos de 5 mL)
AZUL = "#1f77b4"


def figura_pasos(pasos, nombre, ruta):
    """Una diapositiva con los 8 pasos en dos columnas, unidos por flechas."""
    fig = plt.figure(figsize=(19.2, 10.8))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.5, 0.95, f"Paso a paso: {nombre}", ha="center", va="center", fontsize=26, weight="bold")

    ancho, alto = 0.42, 0.17
    posiciones = [(0.05, 0.70 - i * 0.215) for i in range(4)] + [(0.53, 0.70 - i * 0.215) for i in range(4)]
    for i, ((titulo, lineas), (x, y)) in enumerate(zip(pasos, posiciones)):
        ultimo = i == len(pasos) - 1
        caja = plt.Rectangle((x, y), ancho, alto, facecolor="#eaf2fb" if not ultimo else "#e8f6e8",
                             edgecolor=AZUL if not ultimo else "green", lw=2)
        ax.add_patch(caja)
        # círculo con el número (Ellipse para que se vea redondo en una figura 16:9)
        ax.add_patch(Ellipse((x + 0.025, y + alto - 0.035), 0.044 * 10.8 / 19.2, 0.044,
                             color=AZUL if not ultimo else "green"))
        ax.text(x + 0.025, y + alto - 0.035, str(i + 1), ha="center", va="center", color="white",
                fontsize=17, weight="bold")
        ax.text(x + 0.06, y + alto - 0.035, titulo, va="center", fontsize=17, weight="bold")
        for j, texto in enumerate(lineas):
            ax.text(x + 0.06, y + alto - 0.075 - j * 0.033, texto, va="center", fontsize=15)
        # flechas: hacia abajo dentro de la columna, y de la columna 1 a la 2
        if i in (0, 1, 2, 4, 5, 6):
            ax.annotate("", xy=(x + ancho / 2, y - 0.045), xytext=(x + ancho / 2, y),
                        arrowprops=dict(arrowstyle="-|>", color="gray", lw=2))
    fig.savefig(ruta, dpi=100)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Análisis completo de una foto.")
    parser.add_argument("foto")
    parser.add_argument("--mostrar", action="store_true", help="abrir la figura al terminar")
    parser.add_argument("--masa", type=float, help="masa del agua en gramos (balanza)")
    parser.add_argument("--resolucion", type=float, default=1.0, help="resolución de la balanza en g (por defecto 1)")
    parser.add_argument("--exactitud", type=float, default=2.0, help="exactitud de la balanza, ± g (por defecto 2)")
    parser.add_argument("--densidad", type=float, default=0.997, help="densidad del agua en g/mL (por defecto 0.997, ~23 °C)")
    args = parser.parse_args()

    nombre = os.path.basename(args.foto)
    carpeta = os.path.basename(os.path.dirname(os.path.abspath(args.foto)))
    escalones = int(carpeta) // VOLUMEN_NOMINAL_ESCALON if carpeta.isdigit() else None

    ctx = cargar_contexto()

    # --- Detección ---
    img = cargar_imagen(args.foto)
    try:
        r = analizar_foto(img)
    except (RuntimeError, IndexError, ValueError) as error:
        print(f"\nNo pude analizar la foto: {error}.")
        print("Revisa el montaje: fondo claro y liso detrás de la botella, la regla parada al lado "
              "y completa (sin manos encima), y el agua con colorante azul.\n")
        sys.exit(1)
    d = r["d_mm"]

    # --- Curva patrón, volumen e incertidumbre ---
    h = altura(ctx, d)
    pres = presupuesto(ctx, h)
    u_mc, intervalo = montecarlo(ctx, pres)
    seccion = "cuerpo" if h < ctx["vol"]["z_hombro_mm"] else "hombro / cuello"
    principal = int(np.argmax(pres["contrib"]))
    nombres_cortos = ["repetibilidad de la detección", "resolución del píxel", "curva patrón",
                      "perfil (entre fotos)", "perfil (borde)", "volumen del fondo", "escala de la regla"]

    # --- Referencia ---
    comparacion = None
    if args.masa is not None:
        # Balanza: V_ref = m / densidad. Incertidumbre: resolución (rectangular, ±resolución/2)
        # y exactitud (rectangular, ±exactitud), pasadas a mL dividiendo por la densidad.
        V_ref = args.masa / args.densidad
        u_ref = np.sqrt((args.resolucion / 2 / np.sqrt(3)) ** 2 + (args.exactitud / np.sqrt(3)) ** 2) / args.densidad
        error = pres["V"] - V_ref
        En = abs(error) / np.sqrt(pres["U"] ** 2 + (K * u_ref) ** 2)
        comparacion = (V_ref, K * u_ref, error, En)
        texto_referencia = f"Balanza: {args.masa:g} g ÷ {args.densidad} g/mL = {V_ref:.1f} ± {K * u_ref:.1f} mL"
    elif escalones:
        comparacion = error_normalizado(ctx, pres, escalones, pres["V"])
        texto_referencia = (f"{escalones} escalones × {ctx['vol']['V_jeringa_ml']:.2f} mL = "
                            f"{comparacion[0]:.1f} ± {comparacion[1]:.1f} mL")

    # --- Texto de cada paso (para la figura del paso a paso) ---
    pasos = [
        ("Foto", [f"{img.shape[1]} × {img.shape[0]} píxeles, archivo original del celular",
                  "la botella y la regla aparecen en la misma imagen"]),
        ("Regla: el patrón dentro de la foto", [f"borde superior en la fila {r['regla_y']:.1f}",
                                                f"escala con las marcas de 1 mm: {r['px_por_mm']:.3f} px/mm"]),
        ("Borde del agua", [f"franja en el eje de la botella (columna {r['eje_x']})",
                            "canal rojo − azul, umbral al 65 %",
                            f"P = {r['P']:.1f}  (fila, subpíxel)"]),
        ("Corrección por la posición de la cámara", ["d = (P − regla_y) / escala",
                                                     f"d = ({r['P']:.1f} − {r['regla_y']:.1f}) / {r['px_por_mm']:.3f}"
                                                     f" = {d:.2f} mm"]),
        ("Curva patrón (regresión lineal)", [f"h = {ctx['c0']:.2f} − {abs(ctx['c1']):.4f}·d",
                                             f"h = {h:.1f} ± {pres['U_h']:.1f} mm  (k = {pres['k_h']:.2f})"]),
        ("Volumen con el perfil de la botella", ["V = V_fondo + ∫ (π/4)·D(z)² dz",
                                                 f"sección: {seccion}  ·  1 mm de altura = {pres['A_h']:.2f} mL",
                                                 f"V = {pres['V']:.1f} mL"]),
        ("Incertidumbre", [f"GUM: ± {pres['U']:.1f} mL  (k = {pres['k']:.2f}, {100 * pres['U'] / pres['V']:.1f} %)",
                           f"Monte Carlo 95 %: [{intervalo[0]:.1f}, {intervalo[1]:.1f}] mL",
                           f"domina: {nombres_cortos[principal]} "
                           f"({100 * pres['contrib'][principal] / pres['u_c'] ** 2:.0f} %)"]),
    ]
    if comparacion:
        V_ref, U_ref, error, En = comparacion
        lineas = [texto_referencia,
                  f"error = {error:+.1f} mL ({100 * error / V_ref:+.2f} %)  ·  En = {En:.2f} "
                  f"{'✓ concuerdan' if En <= 1 else '✗ no concuerdan'}"]
        if args.masa is None and escalones == 1:
            lineas.append("(primer escalón: fondo irregular, no representativo)")
        pasos.append(("Comparación con la referencia", lineas))
    else:
        pasos.append(("Resultado", [f"V = {pres['V']:.1f} ± {pres['U']:.1f} mL   (k = {pres['k']:.2f})",
                                    f"el volumen está entre {pres['V'] - pres['U']:.1f} y {pres['V'] + pres['U']:.1f} mL "
                                    f"con ~95 % de confianza"]))

    carpeta_salida = os.path.join("..", "Figuras", "demo")
    os.makedirs(carpeta_salida, exist_ok=True)
    ruta_pasos = os.path.join(carpeta_salida, "1_paso_a_paso.png")
    ruta_resultado = os.path.join(carpeta_salida, "2_resultado.png")
    figura_pasos(pasos, nombre, ruta_pasos)

    # ---------------------------------------------------------------
    # Figura para proyectar
    # ---------------------------------------------------------------
    fig = plt.figure(figsize=(19.2, 10.8))
    rejilla = fig.add_gridspec(2, 3, width_ratios=[1.1, 0.75, 1.0], height_ratios=[1, 1],
                               left=0.03, right=0.98, top=0.86, bottom=0.07, wspace=0.42, hspace=0.35)
    fig.suptitle(f"Medición del volumen con una foto: {nombre}", fontsize=22, weight="bold", y=0.97)

    # Panel 1: la foto con lo detectado
    ax = fig.add_subplot(rejilla[:, 0])
    y_fondo = r["regla_y"] + (-ctx["c0"] / ctx["c1"]) * r["px_por_mm"]       # fila donde h = 0
    x0, x1 = max(r["eje_x"] - 650, 0), min(r["regla_x"][1] + 150, img.shape[1])
    y0, y1 = max(int(r["regla_y"]) - 150, 0), min(int(y_fondo) + 150, img.shape[0])
    ax.imshow(img[y0:y1:2, x0:x1:2].astype(np.uint8), extent=[x0, x1, y1, y0])
    ax.axvspan(r["eje_x"] - MEDIO_ANCHO_FRANJA, r["eje_x"] + MEDIO_ANCHO_FRANJA, color="lime", alpha=0.3)
    ax.axhline(r["P"], color="red", lw=2)
    ax.axhline(r["regla_y"], color="magenta", lw=2)
    x_flecha = r["regla_x"][0] - 60
    ax.annotate("", xy=(x_flecha, r["P"]), xytext=(x_flecha, r["regla_y"]),
                arrowprops=dict(arrowstyle="<->", color="black", lw=2))
    if r["P"] - r["regla_y"] > 600:     # flecha larga: texto vertical al lado
        ax.text(x_flecha - 20, (r["P"] + r["regla_y"]) / 2, f"d = {d:.2f} mm", rotation=90,
                ha="right", va="center", fontsize=15, weight="bold",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
    else:                               # flecha corta (botella casi llena): texto horizontal debajo
        ax.text(x_flecha, r["P"] + 80, f"d = {d:.2f} mm", ha="center", va="top", fontsize=15,
                weight="bold", bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
    ax.text(x0 + 30, r["P"] - 25, f"agua: P = {r['P']:.1f}", color="red", fontsize=13, weight="bold",
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
    ax.text(x0 + 30, r["regla_y"] - 25, f"borde de la regla · {r['px_por_mm']:.3f} px/mm",
            color="magenta", fontsize=13, weight="bold", bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
    ax.set_title("1. Detección en la foto", fontsize=17)
    ax.set_xticks([])
    ax.set_yticks([])

    # Panel 2: el perfil de la botella lleno hasta h
    ax = fig.add_subplot(rejilla[:, 1])
    ph, pD = ctx["perfil_h"], ctx["perfil_D"]
    ax.plot(pD / 2, ph, color="black", lw=1.5)
    ax.plot(-pD / 2, ph, color="black", lw=1.5)
    lleno = ph <= h
    ax.fill_betweenx(ph[lleno], -pD[lleno] / 2, pD[lleno] / 2, color=AZUL, alpha=0.6)
    h1 = ctx["vol"]["h_1_mm"]
    fondo = ph <= h1
    ax.fill_betweenx(ph[fondo], -pD[fondo] / 2, pD[fondo] / 2, color="gray", alpha=0.5, hatch="//")
    ax.axhline(h, color="red", lw=2)
    ax.axhspan(h - pres["U_h"], h + pres["U_h"], color="red", alpha=0.15)
    ax.text(0, h + 3, f"h = {h:.1f} ± {pres['U_h']:.1f} mm", ha="center", va="bottom", fontsize=15,
            weight="bold", color="darkred", bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
    ax.text(0, h1 / 2 + 1, "fondo", ha="center", va="center", fontsize=11)
    ax.set_aspect("equal")
    ax.set_xlim(-40, 40)
    ax.set_ylim(0, max(ph.max(), h) + 15)
    ax.set_xlabel("radio (mm)", fontsize=12)
    ax.set_ylabel("altura h (mm)", fontsize=12)
    ax.set_title("2. Curva patrón y perfil\nV = V_fondo + ∫(π/4)·D(z)² dz", fontsize=17)
    ax.grid(alpha=0.3)

    # Panel 3: resultado
    ax = fig.add_subplot(rejilla[0, 2])
    ax.axis("off")
    ax.set_title("3. Resultado", fontsize=17)
    texto = [
        (f"V = {pres['V']:.1f} ± {pres['U']:.1f} mL", 30, "bold", AZUL),
        (f"incertidumbre expandida, k = {pres['k']:.2f}  ({100 * pres['U'] / pres['V']:.1f} %)", 13, "normal", "black"),
        (f"Monte Carlo 95 %: [{intervalo[0]:.1f}, {intervalo[1]:.1f}] mL", 13, "normal", "black"),
        ("", 8, "normal", "black"),
    ]
    if comparacion:
        V_ref, U_ref, error, En = comparacion
        concuerda = En <= 1
        texto += [
            (f"Referencia: {texto_referencia.replace('Balanza: ', 'balanza, ')}", 14, "normal", "black"),
            (f"Error: {error:+.1f} mL  ({100 * error / V_ref:+.2f} %)", 18, "bold", "black"),
            (f"En = {En:.2f}  →  {'concuerdan ✓' if concuerda else 'no concuerdan ✗'}", 18, "bold",
             "green" if concuerda else "red"),
        ]
    y = 0.95
    for t, tam, peso, color in texto:
        ax.text(0.0, y, t, fontsize=tam, weight=peso, color=color, va="top", transform=ax.transAxes)
        y -= 0.06 + tam / 180

    # Panel 4: de dónde viene la incertidumbre
    ax = fig.add_subplot(rejilla[1, 2])
    porcentajes = 100 * pres["contrib"] / pres["u_c"] ** 2
    nombres = ["Repetibilidad (detección)", "Resolución del píxel", "Curva patrón", "Perfil: entre fotos",
               "Perfil: borde", "Volumen del fondo", "Escala de la regla"]
    barras = ax.barh(nombres[::-1], porcentajes[::-1], color=AZUL)
    for b, p in zip(barras, porcentajes[::-1]):
        ax.text(b.get_width() + 1, b.get_y() + b.get_height() / 2, f"{p:.1f} %", va="center", fontsize=11)
    ax.set_xlim(0, 110)
    ax.set_xlabel("aporte a la incertidumbre (%)", fontsize=12)
    ax.set_title("4. ¿De dónde viene la incertidumbre?", fontsize=17)
    ax.tick_params(axis="y", labelsize=11)
    ax.grid(alpha=0.3, axis="x")

    fig.savefig(ruta_resultado, dpi=100)
    plt.close(fig)

    print(f"{nombre}: V = {pres['V']:.1f} ± {pres['U']:.1f} mL")
    print(f"Figuras actualizadas: {ruta_pasos}  y  {ruta_resultado}")

    if args.mostrar:
        for ruta in (ruta_pasos, ruta_resultado):
            try:
                os.startfile(os.path.abspath(ruta))      # Windows: abre la imagen con el visor
            except AttributeError:
                print("(abre las imágenes manualmente)")
                break


if __name__ == "__main__":
    main()
