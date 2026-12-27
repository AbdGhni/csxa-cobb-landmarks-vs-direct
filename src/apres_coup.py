"""Calculs ajoutés après les résultats, donc descriptifs : grosses erreurs, et médiane des trois graines.

python src/apres_coup.py --sortie results
"""
import argparse
import json

import numpy as np
import pandas as pd

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--sortie", default="results"); a = ap.parse_args()
    t = pd.read_csv(f"{a.sortie}/par_image.csv"); y = t.reference.values; A = {k: t[[f"{k}_{g}" for g in range(3)]].values for k in ("points", "direct")}; e = {k: np.abs(v - y[:, None]) for k, v in A.items()}
    b = np.random.default_rng(0).integers(0, len(y), (5000, len(y))); ic = lambda v: np.percentile(v[b].mean(1), [2.5, 97.5]).tolist(); m = {k: np.abs(np.median(v, 1) - y) for k, v in A.items()}; d = m["points"] - m["direct"]
    R = {"erreurs_de_plus_de_20_degres_par_graine": {k: (v > 20).sum(0).tolist() for k, v in e.items()}, "images_ou_une_graine_depasse_20_degres": {k: int((v > 20).any(1).sum()) for k, v in e.items()}, "images_ou_les_points_sont_plus_proches": int((e["points"].mean(1) < e["direct"].mean(1)).sum()),
         "mediane_des_trois_graines": {**{k: {"erreur_moyenne": float(v.mean()), "erreur_maximale": float(v.max()), "plus_de_10_degres": int((v > 10).sum())} for k, v in m.items()}, "points - direct": {"difference": float(d.mean()), "ic95": ic(d)}},
         "erreurs_moyennes_sans_les_erreurs_de_plus_de_20_degres": {k: float(v[v <= 20].mean()) for k, v in e.items()}}
    json.dump(R, open(f"{a.sortie}/apres_coup.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(R, indent=1, ensure_ascii=False))
