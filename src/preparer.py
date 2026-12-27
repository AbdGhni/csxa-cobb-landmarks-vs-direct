"""Télécharge les radiographies CSXA et les ramène à 512 x 416 sans les déformer. Les points et le découpage sont dans donnees_csxa/.

python src/preparer.py --brut brut --sortie donnees
"""
import argparse
import io
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image

from angles import POINTS, cobb

DEPOT, REV = "MartialTerran/Cervical_Spine_X-ray_Atlas_CSXA_V3.0", "ddc69d7760b9497623ff145dd09ea38cb88a3605"
H, L = 512, 416
ICI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--brut", default="brut"); ap.add_argument("--sortie", default="donnees"); a = ap.parse_args(); os.makedirs(a.sortie, exist_ok=True)
    r = pd.read_csv(f"{ICI}/donnees_csxa/points.csv", dtype={"image": str}); r = r[r.jeu != "ecarte"].reset_index(drop=True); z = f"{a.brut}/datasets-PNG.zip"
    if not os.path.exists(z): z = hf_hub_download(DEPOT, "datasets-PNG.zip", repo_type="dataset", revision=REV, local_dir=a.brut)
    P = r[[f"{p} {c}" for p in POINTS for c in "xy"]].values.reshape(-1, 23, 2); zf = zipfile.ZipFile(z); octets = [zf.read(f"datasets-PNG/{i}.png") for i in r.image]

    def un(i):
        im = np.asarray(Image.open(io.BytesIO(octets[i])).convert("L")); h, l = im.shape; assert (l, h) == (r.largeur[i], r.hauteur[i]); e = min(H / h, L / l); n = (round(l * e), round(h * e))
        o = np.zeros((H, L), np.uint8); dx, dy = (L - n[0]) // 2, (H - n[1]) // 2; o[dy:dy + n[1], dx:dx + n[0]] = cv2.resize(im, n, interpolation=cv2.INTER_AREA if e < 1 else cv2.INTER_LINEAR)
        return o, (P[i] + .5) * [n[0] / l, n[1] / h] - .5 + [dx, dy], e
    with ThreadPoolExecutor(4) as ex: R = list(ex.map(un, range(len(r))))
    X, K = np.stack([x[0] for x in R]), np.stack([x[1] for x in R]).astype(np.float32); d = np.abs(cobb(K) - r.cobb_source.values); assert d.max() < .3, d.max()
    np.savez(f"{a.sortie}/images.tmp.npz", X=X, points=K, echelle=np.array([x[2] for x in R], np.float32), image=np.array(r.image.tolist()), test=(r.jeu == "test").values); os.replace(f"{a.sortie}/images.tmp.npz", f"{a.sortie}/images.npz"); print(X.shape, "| test", int((r.jeu == "test").sum()), "| écart maximal d'angle dû à la mise à l'échelle", round(float(d.max()), 3))
