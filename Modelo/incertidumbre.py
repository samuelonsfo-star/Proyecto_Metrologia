"""
incertidumbre.py
Presupuesto de incertidumbre (GUM) del volumen medido con UNA foto, en tres niveles de llenado
(cuerpo bajo, cuerpo alto y hombro), y comprobación con Monte Carlo (GUM Suplemento 1).

Cadena de medición:
    d = (P - regla_y) / px_por_mm                     (foto)
    h = c0 + c1·d                                     (curva patrón)
    V = V_fondo + ∫ desde h_1 hasta h de (π/4)·D(z)² dz   (perfil de la botella)

Las funciones cargar_contexto, presupuesto y montecarlo también las usa demo_una_foto.py.

Uso (desde la carpeta Modelo):
    python incertidumbre.py
"""

import csv
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CARPETA_DATOS = os.path.join("..", "Datos")
CARPETA_FIGURAS = os.path.join("..", "Figuras")

NIVELES = [150, 330, 510]     # escalones (volumen nominal) donde se evalúa el presupuesto
K = 2                         # factor de cobertura de la REFERENCIA (jeringas, muchos grados de libertad)
# El factor de cobertura del MODELO sale de la t de Student (95 %) con los grados de libertad efectivos
# (Welch-Satterthwaite), igual que en las prácticas del curso: k = TINV(0,05; ν_eff) en Excel.
T_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
        20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048,
        29: 2.045, 30: 2.042, 31: 2.040, 32: 2.037, 33: 2.035, 34: 2.032, 35: 2.030, 36: 2.028,
        37: 2.026, 38: 2.024, 39: 2.023, 40: 2.021, 45: 2.014, 50: 2.009, 60: 2.000, 80: 1.990, 100: 1.984, 120: 1.980}
N_MONTECARLO = 200_000

# --- Valores tipo B (supuestos, justificar en el informe) ---
PX_POR_MM = 12.4              # escala típica de las fotos
SEMI_BORDE_PX = 1.0           # el borde del agua en el perfil puede correrse ±1 px a cada lado
TOLERANCIA_REGLA = 0.001      # ±0.1 % en la escala de una regla escolar (±0.2 mm en 20 cm)


def factor_cobertura(gl):
    """t de Student bilateral al 95 % para gl grados de libertad (se trunca al entero, criterio conservador)."""
    if not np.isfinite(gl) or gl > 120:
        return 1.960
    gl = max(1, int(gl))
    if gl in T_95:
        return T_95[gl]
    tabla = sorted(T_95)
    arriba = min(g for g in tabla if g > gl)
    abajo = max(g for g in tabla if g < gl)
    # interpolación en 1/gl (la forma usual de interpolar la tabla t)
    f = (1 / abajo - 1 / gl) / (1 / abajo - 1 / arriba)
    return T_95[abajo] + f * (T_95[arriba] - T_95[abajo])


def leer_csv(ruta):
    with open(ruta, newline="") as archivo:
        return list(csv.DictReader(archivo))


# ---------------------------------------------------------------
# Cargar todo lo que se aprendió en los pasos anteriores
# ---------------------------------------------------------------
def cargar_contexto(carpeta_datos=CARPETA_DATOS):
    curva = json.load(open(os.path.join(carpeta_datos, "modelo_curva_patron.json")))
    vol = json.load(open(os.path.join(carpeta_datos, "modelo_volumen.json")))
    datos = leer_csv(os.path.join(carpeta_datos, "dataset_escalones.csv"))
    perfil = leer_csv(os.path.join(carpeta_datos, "perfil_botella.csv"))

    perfil_h = np.array([float(f["h_mm"]) for f in perfil])
    perfil_D = np.array([float(f["D_mm"]) for f in perfil])
    perfil_sD = np.array([float(f["s_D_mm"]) for f in perfil])
    ok = ~np.isnan(perfil_D)

    # Repetibilidad agrupada de la detección (todas las fotos de todos los escalones)
    s = np.array([float(f["s_d_mm"]) for f in datos])
    nf = np.array([int(f["n_fotos"]) for f in datos])

    ctx = dict(curva=curva, vol=vol,
               c0=curva["coeficientes_d"][0], c1=curva["coeficientes_d"][1],
               perfil_h=perfil_h[ok], perfil_D=perfil_D[ok], perfil_sD=perfil_sD[ok],
               s_rep=np.sqrt(np.sum((nf - 1) * s ** 2) / np.sum(nf - 1)), gl_rep=int(np.sum(nf - 1)))

    # Volumen geométrico acumulado F(h) = ∫ (π/4) D² dz desde h_1 (tabla para interpolar)
    z = np.linspace(vol["h_1_mm"], ctx["perfil_h"].max() + 2, 4000)
    area = np.pi / 4 * np.interp(z, ctx["perfil_h"], ctx["perfil_D"]) ** 2 / 1000   # mL por mm
    ctx["z"] = z
    ctx["F"] = np.concatenate([[0], np.cumsum((area[1:] + area[:-1]) / 2 * np.diff(z))])
    return ctx


def altura(ctx, d):
    return ctx["c0"] + ctx["c1"] * d


def volumen(ctx, h, factor_D=1.0, factor_escala=1.0, V_fondo=None):
    if V_fondo is None:
        V_fondo = ctx["vol"]["V_fondo_ml"]
    return V_fondo + factor_D ** 2 * factor_escala ** 3 * np.interp(h, ctx["z"], ctx["F"])


def area_en(ctx, h):
    return np.pi / 4 * np.interp(h, ctx["perfil_h"], ctx["perfil_D"]) ** 2 / 1000   # mL/mm = ∂V/∂h


# ---------------------------------------------------------------
# Presupuesto GUM para una altura h
# ---------------------------------------------------------------
def presupuesto(ctx, h):
    V = volumen(ctx, h)
    A_h = area_en(ctx, h)
    V_geo = V - ctx["vol"]["V_fondo_ml"]
    en_rango = (ctx["perfil_h"] >= ctx["vol"]["h_1_mm"]) & (ctx["perfil_h"] <= h)
    D_ef = np.sqrt(np.mean(ctx["perfil_D"][en_rango] ** 2))
    u_D_tipoA = np.mean(ctx["perfil_sD"][en_rango]) / np.sqrt(4)      # 4 fotos del perfil
    u_D_tipoB = (2 * SEMI_BORDE_PX / PX_POR_MM) / np.sqrt(3)          # ±2 px en el ancho, rectangular
    c1 = abs(ctx["c1"])

    # (nombre, tipo, distribución, u en su unidad, unidad, coeficiente c, grados de libertad)
    fuentes = [
        ("Repetibilidad de la detección (d)", "A", "normal", ctx["s_rep"], "mm", c1 * A_h, ctx["gl_rep"]),
        ("Resolución del píxel (d)", "B", "rectangular", (0.5 / PX_POR_MM) / np.sqrt(3), "mm", c1 * A_h, np.inf),
        ("Curva patrón (error estándar)", "A", "normal", ctx["curva"]["error_estandar_mm"], "mm", A_h, 12),
        ("Perfil: diferencia entre fotos (D)", "A", "normal", u_D_tipoA, "mm", 2 * V_geo / D_ef, 3),
        ("Perfil: definición del borde (D)", "B", "rectangular", u_D_tipoB, "mm", 2 * V_geo / D_ef, np.inf),
        ("Volumen del fondo", "A", "normal", ctx["vol"]["u_V_fondo_ml"], "mL", 1.0, 6),
        ("Escala de la regla", "B", "rectangular", TOLERANCIA_REGLA / np.sqrt(3), "relativa", 3 * V_geo, np.inf),
    ]
    contrib = np.array([(c * u) ** 2 for _, _, _, u, _, c, _ in fuentes])
    u_c = np.sqrt(contrib.sum())
    gl_ef = u_c ** 4 / sum((c * u) ** 4 / gl for _, _, _, u, _, c, gl in fuentes if np.isfinite(gl))

    # incertidumbre de la altura sola (las fuentes que afectan h)
    u_h = np.sqrt((c1 * ctx["s_rep"]) ** 2 + (c1 * fuentes[1][3]) ** 2 + ctx["curva"]["error_estandar_mm"] ** 2)
    gl_h = u_h ** 4 / ((c1 * ctx["s_rep"]) ** 4 / ctx["gl_rep"] + ctx["curva"]["error_estandar_mm"] ** 4 / 12)
    k = factor_cobertura(gl_ef)
    k_h = factor_cobertura(gl_h)

    return dict(h=h, V=V, A_h=A_h, D_ef=D_ef, u_D_A=u_D_tipoA, u_D_B=u_D_tipoB, fuentes=fuentes,
                contrib=contrib, u_c=u_c, U=k * u_c, k=k, gl_ef=gl_ef, u_h=u_h, U_h=k_h * u_h, k_h=k_h)


def montecarlo(ctx, pres, n=N_MONTECARLO, semilla=0):
    rng = np.random.default_rng(semilla)
    normal = lambda u: rng.normal(0, u, n)
    rect = lambda u: rng.uniform(-u * np.sqrt(3), u * np.sqrt(3), n)
    d = (pres["h"] - ctx["c0"]) / ctx["c1"] + normal(ctx["s_rep"]) + rect(pres["fuentes"][1][3])
    h = altura(ctx, d) + normal(ctx["curva"]["error_estandar_mm"])
    factor_D = 1 + (normal(pres["u_D_A"]) + rect(pres["u_D_B"])) / pres["D_ef"]
    factor_escala = 1 + rect(TOLERANCIA_REGLA / np.sqrt(3))
    V = volumen(ctx, h, factor_D, factor_escala, ctx["vol"]["V_fondo_ml"] + normal(ctx["vol"]["u_V_fondo_ml"]))
    return V.std(), np.percentile(V, [2.5, 97.5])


def error_normalizado(ctx, pres, jeringas, V_modelo):
    V_ref = jeringas * ctx["vol"]["V_jeringa_ml"]
    u_ref = jeringas * ctx["vol"]["u_V_jeringa_ml"]   # el error de la jeringa se repite en cada jeringazo
    error = V_modelo - V_ref
    En = abs(error) / np.sqrt(pres["U"] ** 2 + (K * u_ref) ** 2)
    return V_ref, K * u_ref, error, En


# ---------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------
def main():
    ctx = cargar_contexto()
    resultados = {int(f["volumen_nominal_ml"]): f for f in leer_csv(os.path.join(CARPETA_DATOS, "resultados_volumen.csv"))}

    resumen = []
    os.makedirs(CARPETA_FIGURAS, exist_ok=True)
    fig, ejes = plt.subplots(1, len(NIVELES), figsize=(17, 5))

    for eje, nivel in zip(ejes, NIVELES):
        p = presupuesto(ctx, float(resultados[nivel]["h_mm"]))
        u_mc, intervalo = montecarlo(ctx, p)

        print(f"\n===== Nivel {nivel} mL nominal  (h = {p['h']:.1f} mm,  V = {p['V']:.1f} mL,  "
              f"∂V/∂h = {p['A_h']:.3f} mL/mm) =====")
        print(f"{'Fuente':38s} {'Tipo':4s} {'Distribución':12s} {'u(xi)':>10s} {'unidad':>9s} {'ci':>10s} {'ci·u (mL)':>10s} {'aporte':>7s}")
        for (nombre, tipo, dist, u, unidad, c, _), cu2 in zip(p["fuentes"], p["contrib"]):
            print(f"{nombre:38s} {tipo:4s} {dist:12s} {u:10.4f} {unidad:>9s} {c:10.3f} {np.sqrt(cu2):10.3f} {100 * cu2 / p['u_c'] ** 2:6.1f}%")
        print(f"Incertidumbre combinada u_c(V) = {p['u_c']:.2f} mL   (grados de libertad efectivos ≈ {p['gl_ef']:.0f})")
        print(f"Incertidumbre expandida U = k·u_c = {p['U']:.2f} mL  (k = {p['k']:.3f}, t de Student 95 %)  ->  V = {p['V']:.1f} ± {p['U']:.1f} mL"
              f"  ({100 * p['U'] / p['V']:.1f} %)")
        print(f"Monte Carlo: u = {u_mc:.2f} mL, intervalo 95 % = [{intervalo[0]:.1f}, {intervalo[1]:.1f}] mL")

        resumen.append([nivel, p["h"], p["V"], p["u_c"], p["gl_ef"], p["k"], p["U"], u_mc] + list(100 * p["contrib"] / p["u_c"] ** 2))
        eje.barh([f[0] for f in p["fuentes"]][::-1], (100 * p["contrib"] / p["u_c"] ** 2)[::-1])
        eje.set_title(f"{nivel} mL nominal: V = {p['V']:.0f} ± {p['U']:.1f} mL (k={p['k']:.2f})")
        eje.set_xlabel("aporte a u_c² (%)")
        eje.grid(alpha=0.3, axis="x")

    fig.tight_layout()
    fig.savefig(os.path.join(CARPETA_FIGURAS, "presupuesto_incertidumbre.png"), dpi=120)

    with open(os.path.join(CARPETA_DATOS, "presupuesto_incertidumbre.csv"), "w", newline="") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["nivel_nominal_ml", "h_mm", "V_ml", "u_c_ml", "gl_efectivos", "k", "U_ml", "u_montecarlo_ml",
                           "aporte_repetibilidad", "aporte_pixel", "aporte_curva", "aporte_perfil_A",
                           "aporte_perfil_B", "aporte_fondo", "aporte_regla"])
        for fila in resumen:
            escritor.writerow([fila[0]] + [f"{x:.3f}" for x in fila[1:]])

    # Comprobación con la referencia (error normalizado En = |error| / raíz(U_modelo² + U_ref²))
    print("\n===== Error normalizado contra la referencia (jeringas) =====")
    print("En ≤ 1: el modelo y la referencia concuerdan dentro de sus incertidumbres")
    for nivel in sorted(resultados):
        r = resultados[nivel]
        jeringas = int(r["jeringas"])
        if jeringas == 1:
            continue
        p = presupuesto(ctx, float(r["h_mm"]))
        V_ref, U_ref, error, En = error_normalizado(ctx, p, jeringas, float(r["V_modelo_ml"]))
        print(f"  {nivel:4d} mL: error = {error:+6.2f} mL   U_modelo = {p['U']:4.1f}   "
              f"U_ref = {U_ref:4.1f}   En = {En:.2f}  {'✓' if En <= 1 else '✗'}")

    print(f"\nGráfica: {os.path.join(CARPETA_FIGURAS, 'presupuesto_incertidumbre.png')}")


if __name__ == "__main__":
    main()
