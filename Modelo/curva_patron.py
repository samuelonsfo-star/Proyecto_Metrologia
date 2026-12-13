"""
curva_patron.py
Entrena la curva patrón: una regresión polinomial que convierte d (mm, medido en la foto)
en h (mm, la altura del agua según la regla).

    h = w0 + w1*z + w2*z^2 + w3*z^3        con  z = (d - media) / desviación   (d escalado)

Pasos:
    1. Separar escalones de PRUEBA (no se tocan hasta el final) y de ENTRENAMIENTO.
    2. Validación cruzada "dejando uno por fuera" para escoger el grado (1, 2 o 3).
    3. Entrenar el grado escogido de dos formas: ecuación normal y descenso de gradiente.
    4. Evaluar en los escalones de prueba.
    5. Guardar los pesos, el RMSE y las gráficas.

Uso (desde la carpeta Modelo):
    python curva_patron.py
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

ESCALONES_PRUEBA = [90, 210, 330, 450]   # repartidos por el rango, sin los extremos
GRADOS = [1, 2, 3]

TASA_APRENDIZAJE = 0.05
ITERACIONES = 20000
SEMILLAS = [0, 1, 2]


# ---------------------------------------------------------------
# Datos
# ---------------------------------------------------------------
def leer_dataset(ruta):
    volumen, d, h = [], [], []
    with open(ruta, newline="") as archivo:
        for fila in csv.DictReader(archivo):
            volumen.append(int(fila["volumen_ml"]))
            d.append(float(fila["d_mm"]))
            h.append(float(fila["h_mm"]))
    return np.array(volumen), np.array(d), np.array(h)


def matriz_diseno(z, grado):
    # Matriz de Vandermonde: columnas 1, z, z^2, ..., z^grado
    return np.column_stack([z ** j for j in range(grado + 1)])


# ---------------------------------------------------------------
# Los dos métodos de entrenamiento
# ---------------------------------------------------------------
def ecuacion_normal(Phi, Y):
    # W = (Phi^T Phi)^-1 Phi^T Y
    # Con np.linalg.solve resolvemos el sistema sin calcular la inversa (más estable numéricamente)
    return np.linalg.solve(Phi.T @ Phi, Phi.T @ Y)


def descenso_gradiente(Phi, Y, W_inicial, tasa=TASA_APRENDIZAJE, iteraciones=ITERACIONES):
    W = W_inicial.copy()
    N = len(Y)
    historial = []
    for _ in range(iteraciones):
        error = Phi @ W - Y                      # predicción menos etiqueta
        historial.append((error ** 2).mean() / 2)  # costo J = (1/2N) * suma de errores al cuadrado
        gradiente = Phi.T @ error / N            # derivada de J respecto a W
        W = W - tasa * gradiente                 # un paso "cuesta abajo"
    return W, np.array(historial)


def rmse(y_real, y_pred):
    return np.sqrt(np.mean((y_real - y_pred) ** 2))


# ---------------------------------------------------------------
# Validación cruzada dejando uno por fuera (LOO)
# ---------------------------------------------------------------
def validacion_cruzada(z, h, grado):
    errores = []
    for i in range(len(z)):
        entrenar = np.arange(len(z)) != i              # todos menos el i
        W = ecuacion_normal(matriz_diseno(z[entrenar], grado), h[entrenar])
        prediccion = matriz_diseno(z[i:i + 1], grado) @ W
        errores.append(h[i] - prediccion[0])
    return np.sqrt(np.mean(np.square(errores)))


def coeficientes_en_d(W, media, desv):
    # Pasar h(z) a h(d) sustituyendo z = (d - media)/desv, para escribir la curva en mm directamente
    z_de_d = np.polynomial.Polynomial([-media / desv, 1 / desv])
    return np.polynomial.Polynomial(W)(z_de_d).coef


# ---------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------
def main():
    os.makedirs(CARPETA_FIGURAS, exist_ok=True)
    volumen, d, h = leer_dataset(os.path.join(CARPETA_DATOS, "dataset_escalones.csv"))

    # 1. Separar prueba y entrenamiento (por escalones completos)
    es_prueba = np.isin(volumen, ESCALONES_PRUEBA)
    d_ent, h_ent = d[~es_prueba], h[~es_prueba]
    d_pru, h_pru = d[es_prueba], h[es_prueba]
    print(f"Entrenamiento: {len(d_ent)} escalones | Prueba: {len(d_pru)} escalones {ESCALONES_PRUEBA}")

    # Escalar d con la media y desviación del ENTRENAMIENTO (la prueba no debe influir en nada)
    media, desv = d_ent.mean(), d_ent.std()
    z_ent = (d_ent - media) / desv
    z_pru = (d_pru - media) / desv

    # 2. Escoger el grado con validación cruzada
    print("\nValidación cruzada (dejando uno por fuera):")
    rmse_cv = {}
    for g in GRADOS:
        W = ecuacion_normal(matriz_diseno(z_ent, g), h_ent)
        rmse_cv[g] = validacion_cruzada(z_ent, h_ent, g)
        print(f"  grado {g}: RMSE entrenamiento = {rmse(h_ent, matriz_diseno(z_ent, g) @ W):.3f} mm"
              f"   RMSE validación = {rmse_cv[g]:.3f} mm")
    grado = min(rmse_cv, key=rmse_cv.get)
    print(f"-> Grado escogido: {grado}")

    # 3. Entrenar con los dos métodos
    Phi_ent = matriz_diseno(z_ent, grado)
    W_normal = ecuacion_normal(Phi_ent, h_ent)

    print("\nDescenso de gradiente con distintos pesos iniciales:")
    print("  ecuación normal :", np.round(W_normal, 4))
    historiales = {}
    for semilla in SEMILLAS:
        W0 = np.random.default_rng(semilla).normal(0, 50, grado + 1)   # pesos iniciales al azar
        W_gd, hist = descenso_gradiente(Phi_ent, h_ent, W0)
        historiales[semilla] = hist
        print(f"  semilla {semilla}       :", np.round(W_gd, 4),
              f"  (diferencia máx. con la ecuación normal: {np.abs(W_gd - W_normal).max():.1e})")

    # 4. Evaluar
    N, k = len(h_ent), grado + 1
    residuos_ent = h_ent - Phi_ent @ W_normal
    error_estandar = np.sqrt(np.sum(residuos_ent ** 2) / (N - k))   # RMSE con N-k (para la incertidumbre)
    pred_pru = matriz_diseno(z_pru, grado) @ W_normal
    residuos_pru = h_pru - pred_pru
    print(f"\nError estándar del ajuste (N-k = {N - k}): {error_estandar:.3f} mm")
    print(f"RMSE en PRUEBA: {rmse(h_pru, pred_pru):.3f} mm")
    for v, real, pred in zip(volumen[es_prueba], h_pru, pred_pru):
        print(f"  {v} mL: regla = {real:6.1f} mm   modelo = {pred:7.2f} mm   error = {real - pred:+.2f} mm")

    coef_d = coeficientes_en_d(W_normal, media, desv)
    texto = " + ".join(f"({c:.6g})·d^{j}" for j, c in enumerate(coef_d))
    print(f"\nCurva patrón en mm:  h = {texto}")

    # 5. Guardar modelo
    modelo = dict(grado=grado, media_d=media, desv_d=desv, pesos_z=W_normal.tolist(),
                  coeficientes_d=coef_d.tolist(), error_estandar_mm=error_estandar,
                  rmse_prueba_mm=rmse(h_pru, pred_pru), rmse_cv_mm=rmse_cv,
                  escalones_prueba=ESCALONES_PRUEBA)
    with open(os.path.join(CARPETA_DATOS, "modelo_curva_patron.json"), "w") as f:
        json.dump(modelo, f, indent=2)

    # Gráficas
    fig, ax = plt.subplots(2, 1, figsize=(8, 9), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    d_linea = np.linspace(d.min() - 5, d.max() + 5, 300)
    h_linea = matriz_diseno((d_linea - media) / desv, grado) @ W_normal
    ax[0].plot(d_linea, h_linea, color="black", lw=1, label=f"curva patrón (grado {grado})")
    ax[0].scatter(d_ent, h_ent, label="entrenamiento", zorder=3)
    ax[0].scatter(d_pru, h_pru, marker="s", color="tab:orange", label="prueba", zorder=3)
    ax[0].set_ylabel("h según la regla (mm)")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    ax[1].axhline(0, color="black", lw=1)
    ax[1].scatter(d_ent, residuos_ent, label="entrenamiento")
    ax[1].scatter(d_pru, residuos_pru, marker="s", color="tab:orange", label="prueba")
    ax[1].axhspan(-error_estandar, error_estandar, color="gray", alpha=0.15, label="± error estándar")
    ax[1].set_xlabel("d medido en la foto (mm)")
    ax[1].set_ylabel("residuo (mm)")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(CARPETA_FIGURAS, "curva_patron.png"), dpi=120)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].bar([str(g) for g in GRADOS], [rmse_cv[g] for g in GRADOS])
    ax[0].set_xlabel("grado del polinomio")
    ax[0].set_ylabel("RMSE de validación (mm)")
    ax[0].set_title("Validación cruzada")
    for semilla, hist in historiales.items():
        ax[1].semilogy(hist, label=f"semilla {semilla}")
    ax[1].set_xlabel("iteración")
    ax[1].set_ylabel("costo J")
    ax[1].set_title("Descenso de gradiente")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(CARPETA_FIGURAS, "validacion_y_gradiente.png"), dpi=120)
    print(f"\nGráficas guardadas en {CARPETA_FIGURAS}")


if __name__ == "__main__":
    main()
