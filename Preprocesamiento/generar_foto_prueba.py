"""Genera fotos sintéticas de una botella con agua azul sobre pared blanca, con nivel conocido."""
import sys, numpy as np
from PIL import Image
def generar(nivel, ruta, semilla=0):
    rng=np.random.default_rng(semilla)
    H,W=1600,1200
    img=np.full((H,W,3),235.0)
    img*= (0.92+0.08*np.linspace(0,1,W))[None,:,None]     # luz no uniforme
    x0,x1,base=430,770,1450                                 # botella
    cols=np.arange(W)
    # paredes de vidrio (grisecitas)
    for xc in (x0,x1):
        img[200:base, xc-6:xc+6]*=0.75
    # agua azul por debajo del nivel, con menisco curvo cerca de las paredes
    for x in range(x0+6,x1-6):
        d=min(x-x0,x1-x)
        top=nivel-int(6*np.exp(-d/12))
        img[top:base,x]=[40,110,200]
        img[top:top+3,x]*=0.6                                # línea del menisco
    # reflejo vertical en el vidrio
    img[220:base,520:532]=250
    # regla a la izquierda con marcas
    img[150:base,330:400]=[245,230,120]
    for y in range(base,150,-10):
        img[y:y+2,330:350 if (base-y)%50 else 370]=20
    img+=rng.normal(0,4,img.shape)                         # ruido de cámara
    Image.fromarray(np.clip(img,0,255).astype(np.uint8)).save(ruta,quality=92)
if __name__=="__main__":
    for k,n in enumerate([1300,1100,900,700,500]):
        generar(n,f"prueba/foto_nivel_{n}.jpg",k)
