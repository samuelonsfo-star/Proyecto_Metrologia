# Proyecto de Metrología: volumen de agua en una botella con una foto

Medimos el volumen de agua dentro de una botella PET con **una foto de celular** y una regla al lado. El programa encuentra el borde del agua y el de la regla, una curva patrón convierte esa distancia en la altura del agua, y el perfil de la botella convierte la altura en volumen. Todo con su presupuesto de incertidumbre (GUM + Monte Carlo).

**Integrantes:** Samuel Fernández Ortiz y Karen Vanessa Guevara · Metrología 2026

## ¿Qué hay en cada carpeta?

| Carpeta | Qué tiene |
|---|---|
| `Preprocesamiento/` | `detectar_p.py` (detecta el borde del agua y la escala de la regla en cada foto) y `perfil_botella.py` (mide el diámetro interno de la botella en las fotos de 540 mL) |
| `Modelo/` | La curva patrón, el volumen, el presupuesto de incertidumbre y la demo con una foto |
| `Datos/` | Lo que sale de cada script (CSV y JSON) |
| `Figuras/` | Las gráficas que generan los scripts |
| `Imagenes/` | Las fotos originales. **No se suben** (están en Drive y traen metadatos con ubicación) |

## ¿En qué orden se corren?

Todo se corre desde la carpeta donde está cada script:

```
cd Preprocesamiento
python detectar_p.py ../Imagenes --salida ../Datos     # 1. d de cada foto -> Datos/resultados_P.csv

cd ../Modelo
python unir_datos.py                                   # 2. une d con las alturas de la regla -> dataset_escalones.csv
python curva_patron.py                                 # 3. regresión h = c0 + c1·d -> modelo_curva_patron.json

cd ../Preprocesamiento
python perfil_botella.py ../Imagenes/540               # 4. diámetro de la botella -> perfil_botella.csv

cd ../Modelo
python volumen.py                                      # 5. volumen de cada escalón, jeringa y fondo -> modelo_volumen.json
python incertidumbre.py                                # 6. presupuesto GUM + Monte Carlo -> presupuesto_incertidumbre.csv
python demo_una_foto.py ruta/a/la/foto.heic            # demo: volumen ± U de UNA foto -> Figuras/demo/
```

Las fotos de `Imagenes/` van en una subcarpeta por escalón, con el volumen nominal como nombre (`30`, `60`, …, `540`).

## Lo que se necesita

Python 3 con `numpy`, `matplotlib`, `pillow` y `pillow-heif` (para leer las fotos `.heic` del iPhone):

```
pip install numpy matplotlib pillow pillow-heif
```

## Resultados principales

- Curva patrón: **h = 206.623 − 0.98378·d**. Ganó la recta en validación cruzada (0.98 mm contra 1.05 y 1.88 mm de los grados 2 y 3), con 0.90 mm de error en los escalones de prueba.
- Incertidumbre expandida (k de la t de Student con los grados de libertad efectivos, 95 %):

| Nivel | V | k | U |
|---|---|---|---|
| 150 mL | 134.3 mL | 2.14 | ± 7.1 mL |
| 330 mL | 298.4 mL | 2.12 | ± 7.1 mL |
| 510 mL | 452.7 mL | 2.02 | ± 4.5 mL |

- Monte Carlo (200 000 sorteos) da la misma incertidumbre que la GUM.
- Todos los escalones concuerdan con la referencia de las jeringas (En ≤ 1).
