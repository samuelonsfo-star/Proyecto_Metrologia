"""
volumen.py
Submodelo 3: de la altura h al volumen V, y validación contra las jeringas.

    V(h) = V(h_1) + ∫ desde h_1 hasta h de (π/4)·D(z)² dz

    h_1 = nivel del primer escalón (solo como punto de partida de la integral)
    V(h_1) = volumen por debajo de ese nivel. El fondo de la botella es irregular y no se puede
             modelar con el perfil, así que se ESTIMA junto con el volumen de la jeringa.
    D(z) = perfil interno de la botella, medido en las fotos (perfil_botella.csv)

Opción 2 (acordada): el volumen real de la jeringa NO es 30 mL. Lo estimamos con los
escalones de ENTRENAMIENTO que están en el CUERPO de la botella, y validamos con:
    - los escalones de prueba del cuerpo (90, 210, 330)       -> consistencia
    - los escalones del hombro y el cuello (420 a 540)          -> validación real del modelo geométrico,
                                                                  porque no se usaron para estimar la jeringa

Uso (desde la carpeta Modelo):
    python volumen.py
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
VOLUMEN_NOMINAL_JERINGA = 30.0   # mL


def leer_csv(ruta):
    with open(ruta, newline="") as archivo:
        return list(csv.DictReader(archivo))


def volumen_entre(perfil_h, perfil_D, h_a, h_b):
    """∫ (π/4) D(z)² dz entre h_a y h_b, en mL (regla del trapecio sobre el perfil medido)."""
    z = np.linspace(h_a, h_b, 2000)
    D = np.interp(z, perfil_h, perfil_D)        # fuera del perfil usa el último valor medido
    area = np.pi / 4 * D ** 2                   # mm²
    return np.trapezoid(area, z) / 1000         # mm³ -> mL


def main():
    modelo = json.load(open(os.path.join(CARPETA_DATOS, "modelo_curva_patron.json")))
    curva = np.polynomial.Polynomial(modelo["coeficientes_d"])
    prueba = modelo["escalones_prueba"]

    perfil = leer_csv(os.path.join(CARPETA_DATOS, "perfil_botella.csv"))
    perfil_h = np.array([float(f["h_mm"]) for f in perfil])
    perfil_D = np.array([float(f["D_mm"]) for f in perfil])
    medido = ~np.isnan(perfil_D)               # quitar alturas sin medición
    perfil_h, perfil_D = perfil_h[medido], perfil_D[medido]

    datos = leer_csv(os.path.join(CARPETA_DATOS, "dataset_escalones.csv"))
    volumen_nom = np.array([int(f["volumen_ml"]) for f in datos])
    n = volumen_nom // 30                                   # número de jeringas
    h = curva(np.array([float(f["d_mm"]) for f in datos]))  # altura según la curva patrón

    # Dónde termina el cuerpo: donde el diámetro baja más de 1 mm respecto al cuerpo
    cuerpo = (perfil_h > 20) & (perfil_h < 100)
    D_cuerpo = np.median(perfil_D[cuerpo])
    z_hombro = perfil_h[(perfil_h > 20) & (perfil_D < D_cuerpo - 1.0)][0]
    print(f"Diámetro interno del cuerpo (mediana): {D_cuerpo:.2f} mm")
    print(f"El hombro empieza en h ≈ {z_hombro:.0f} mm")

    # Volumen geométrico acumulado desde el primer escalón
    V_geom = np.array([volumen_entre(perfil_h, perfil_D, h[0], hi) for hi in h])

    # Estimar el volumen real de la jeringa: escalones de entrenamiento dentro del cuerpo.
    # El primero (30 mL) se excluye: ese nivel todavía está en el fondo curvo de la botella.
    en_cuerpo = h < z_hombro
    usar = en_cuerpo & ~np.isin(volumen_nom, prueba) & (n > 1)
    pendiente, intercepto = np.polyfit(n[usar], V_geom[usar], 1)   # V_geom ≈ V_jer·n + b
    residuos = V_geom[usar] - (pendiente * n[usar] + intercepto)
    u_pendiente = np.sqrt(np.sum(residuos ** 2) / (usar.sum() - 2) / np.sum((n[usar] - n[usar].mean()) ** 2))
    x = n[usar]
    sigma_ajuste = np.sqrt(np.sum(residuos ** 2) / (usar.sum() - 2))
    u_intercepto = sigma_ajuste * np.sqrt(1 / len(x) + x.mean() ** 2 / np.sum((x - x.mean()) ** 2))
    V_jer = pendiente
    V_fondo = -intercepto            # volumen por debajo de h_1 que hace cuadrar la recta
    print(f"\nVolumen real de la jeringa (estimado con {usar.sum()} escalones del cuerpo): "
          f"{V_jer:.2f} ± {u_pendiente:.2f} mL  (nominal {VOLUMEN_NOMINAL_JERINGA:.0f} mL)")
    print(f"Volumen por debajo del primer nivel (fondo irregular): {V_fondo:.1f} ± {u_intercepto:.2f} mL")

    # Predicción del modelo y referencia
    V_pred = V_geom + V_fondo
    V_ref = n * V_jer
    error = V_pred - V_ref
    error_rel = 100 * error / V_ref

    print("\n volumen  jeringas   h (mm)   V modelo   V referencia   error (mL)   error %   uso")
    for i in range(len(n)):
        if n[i] == 1:
            uso = "fondo irregular (no se evalúa)"
        elif usar[i]:
            uso = "estimar jeringa"
        elif en_cuerpo[i]:
            uso = "prueba (cuerpo)"
        else:
            uso = "VALIDACIÓN (hombro/cuello)"
        print(f"{volumen_nom[i]:7d}  {n[i]:8d}   {h[i]:6.1f}   {V_pred[i]:8.1f}   {V_ref[i]:12.1f}"
              f"   {error[i]:+9.2f}   {error_rel[i]:+6.2f}   {uso}")

    validacion = ~en_cuerpo
    prueba_cuerpo = en_cuerpo & ~usar & (n > 1)
    print(f"\nRMSE en el cuerpo (prueba): {np.sqrt(np.mean(error[prueba_cuerpo] ** 2)):.2f} mL")
    print(f"RMSE en hombro y cuello:     {np.sqrt(np.mean(error[validacion] ** 2)):.2f} mL")

    # Guardar resultados
    with open(os.path.join(CARPETA_DATOS, "modelo_volumen.json"), "w") as f:
        json.dump(dict(V_jeringa_ml=V_jer, u_V_jeringa_ml=u_pendiente, V_fondo_ml=V_fondo,
                       u_V_fondo_ml=u_intercepto, h_1_mm=h[0], z_hombro_mm=float(z_hombro),
                       D_cuerpo_mm=float(D_cuerpo)), f, indent=2)
    with open(os.path.join(CARPETA_DATOS, "resultados_volumen.csv"), "w", newline="") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["volumen_nominal_ml", "jeringas", "h_mm", "V_modelo_ml", "V_ref_ml", "error_ml", "error_pct"])
        for fila in zip(volumen_nom, n, h, V_pred, V_ref, error, error_rel):
            escritor.writerow([fila[0], fila[1]] + [f"{x:.3f}" for x in fila[2:]])

    # Gráficas
    os.makedirs(CARPETA_FIGURAS, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(13, 6))
    ax[0].plot(perfil_D / 2, perfil_h, color="tab:blue")
    ax[0].plot(-perfil_D / 2, perfil_h, color="tab:blue")
    ax[0].axhline(z_hombro, color="gray", ls="--", lw=1)
    for hi in h:
        ax[0].axhline(hi, color="tab:orange", lw=0.4)
    ax[0].set_aspect("equal")
    ax[0].set_xlabel("radio (mm)")
    ax[0].set_ylabel("h (mm)")
    ax[0].set_title("Perfil interno medido en las fotos\n(líneas naranjas: nivel de cada escalón)")
    ax[0].grid(alpha=0.3)

    colores = np.where(n == 1, "lightgray", np.where(usar, "tab:blue", np.where(en_cuerpo, "tab:orange", "tab:red")))
    ax[1].axhline(0, color="black", lw=1)
    ax[1].scatter(V_ref, error, c=colores)
    ax[1].scatter([], [], c="lightgray", label="primer escalón (fondo irregular)")
    ax[1].scatter([], [], c="tab:blue", label="usados para estimar la jeringa")
    ax[1].scatter([], [], c="tab:orange", label="prueba (cuerpo)")
    ax[1].scatter([], [], c="tab:red", label="validación (hombro y cuello)")
    ax[1].set_xlabel("volumen de referencia (mL)")
    ax[1].set_ylabel("V modelo − V referencia (mL)")
    ax[1].set_title(f"Error del submodelo 3  (jeringa = {V_jer:.2f} mL)")
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(CARPETA_FIGURAS, "volumen.png"), dpi=120)
    print(f"\nGráfica guardada en {CARPETA_FIGURAS}")


if __name__ == "__main__":
    main()
