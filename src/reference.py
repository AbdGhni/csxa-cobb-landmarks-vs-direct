"""Sans aucun modèle : précision de la référence et prix d'un pixel. python src/reference.py --sortie results"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from angles import POINTS, Q, cobb

ICI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--sortie", default="results"); a = ap.parse_args(); os.makedirs(a.sortie, exist_ok=True)
    r = pd.read_csv(f"{ICI}/donnees_csxa/points.csv", dtype={"image": str}); P = r[[f"{p} {c}" for p in POINTS for c in "xy"]].values.reshape(-1, 23, 2); Y = cobb(P); i = {n: k for k, n in enumerate(r.image)}; rng = np.random.default_rng(0)
    d = pd.read_csv(f"{ICI}/donnees_csxa/doublons.csv", dtype=str); A, B = d.a.map(i).values, d.b.map(i).values; e = np.abs(Y[A] - Y[B]); g = r.exemplaire_de.values[A]; U = np.unique(g); ou = [np.where(g == u)[0] for u in U]
    t = [e[np.concatenate([ou[k] for k in rng.integers(0, len(U), len(U))])] for _ in range(5000)]; ic = lambda f: np.percentile([f(x) for x in t], [2.5, 97.5]).tolist()
    long_ = np.hypot(*(P[:, Q[1]] - P[:, Q[0]]).T), np.hypot(*(P[:, Q[3]] - P[:, Q[2]]).T)
    R = {"meme_image_annotee_deux_fois": {"paires": len(e), "radiographies": len(U), "ecart_moyen": float(e.mean()), "ic95": ic(np.mean), "ecart_median": float(np.median(e)), "plus_de_5_degres": float((e > 5).mean()), "ecart_maximal": float(e.max()), "ecart_moyen_age_annees": float(np.abs(r.age.values[A] - r.age.values[B]).mean())},
         "longueur_mediane_plaque_px": {"C2": float(np.median(long_[0])), "C7": float(np.median(long_[1]))}, "erreur_moyenne_si_chaque_point_bouge_de": {}}
    for s in (1, 2, 3, 5): R["erreur_moyenne_si_chaque_point_bouge_de"][f"{s} px"] = float(np.mean([np.abs(cobb(P + rng.normal(0, s, P.shape)) - Y).mean() for _ in range(20)]))   # écart-type s en x et en y, pixels de l'image d'origine
    json.dump(R, open(f"{a.sortie}/reference.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(R, indent=1, ensure_ascii=False))
