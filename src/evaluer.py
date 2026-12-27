"""Mesures du protocole, sur le test. python src/evaluer.py --donnees donnees --predictions predictions --sortie results"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from angles import Q, cobb

MARGE, GRAINES, ICI = 0.5, (0, 1, 2), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def lecture(b, h):
    assert np.isfinite([b, h]).all()
    if h < -MARGE: return "les points sont plus précis, écart utile"
    if b > MARGE: return "les points sont moins précis, écart utile"
    if b >= -MARGE and h <= MARGE: return "équivalents à 0,5° près" + ("" if b <= 0 <= h else ", sens établi")
    return "non conclu" + ("" if b <= 0 <= h else " : sens établi, ampleur non conclue")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--donnees", default="donnees"); ap.add_argument("--predictions", default="predictions"); ap.add_argument("--sortie", default="results"); a = ap.parse_args(); os.makedirs(a.sortie, exist_ok=True)
    z = np.load(f"{a.donnees}/images.npz"); te = z["test"]; nom, P, ech = z["image"][te], z["points"][te], z["echelle"][te]; r = pd.read_csv(f"{ICI}/donnees_csxa/points.csv", dtype={"image": str}).set_index("image").loc[nom]; Y, moy = cobb(P), float(cobb(z["points"][~te]).mean()); A, K, W = {}, [], {}; ligne = {n: i for i, n in enumerate(z["image"])}
    for m in ("points", "direct"):
        A[m] = []
        for g in GRAINES:
            q = np.load(f"{a.predictions}/{m}_g{g}.npz"); assert (q["image"] == nom).all(); A[m].append(cobb(q["sortie"]) if m == "points" else q["sortie"]); w = cobb(q["sortie_temoin"]) if m == "points" else q["sortie_temoin"]; W.setdefault(m, []).append(float(np.abs(w - cobb(z["points"][[ligne[i] for i in q["image_temoin"]]])).mean()))
            if m == "points": K.append(np.linalg.norm(q["sortie"] - P, axis=-1) / ech[:, None])   # pixels de l'image d'origine
    A["constante"] = [np.full(len(Y), moy)]; A = {k: np.stack(v) for k, v in A.items()}; E = {k: np.abs(v - Y).mean(0) for k, v in A.items()}   # erreur par image, moyenne des graines
    b = np.random.default_rng(0).integers(0, len(Y), (5000, len(Y))); ic = lambda v: np.percentile(v[b].mean(1), [2.5, 97.5]).tolist(); D = E["points"] - E["direct"]; K = np.stack(K)
    net = np.abs(Y) > 5
    def resume(k): e = A[k] - Y; return {"erreur_absolue_moyenne": float(E[k].mean()), "ic95": ic(E[k]), "par_graine": np.abs(e).mean(1).tolist(), "erreur_mediane": float(np.median(np.abs(e))), "biais": float(e.mean()), "a_5_degres_pres": float((np.abs(e) <= 5).mean()), "plus_de_10_degres": float((np.abs(e) > 10).mean()), "erreur_maximale": float(np.abs(e).max()), "signe_faux": float(((A[k] > 0) != (Y > 0)).mean()), "signe_faux_si_angle_de_plus_de_5": float(((A[k][:, net] > 0) != (Y[net] > 0)).mean())}
    l = np.hypot(*(P[:, Q[3]] - P[:, Q[2]]).T); t = np.quantile(l, [1 / 3, 2 / 3]); G = {"plaque C7 courte": l <= t[0], "plaque C7 moyenne": (l > t[0]) & (l <= t[1]), "plaque C7 longue": l > t[1], **{f"courbure {n}": (r.courbure == c).values for c, n in ((1, "lordose"), (2, "droite"), (3, "sigmoïde 1"), (4, "sigmoïde 2"), (5, "cyphose"))}, "angle au-delà de 30° en valeur absolue": np.abs(Y) > 30}
    R = {"test": {"images": len(Y), "angle_moyen": float(Y.mean()), "ecart_type": float(Y.std())}, "modeles": {k: resume(k) for k in A}, "C1 points - direct": {"difference": float(D.mean()), "ic95": ic(D), "par_graine": (np.abs(A["points"] - Y) - np.abs(A["direct"] - Y)).mean(1).tolist(), "lecture": lecture(*ic(D)) + ("" if np.ptp(np.sign((np.abs(A["points"] - Y) - np.abs(A["direct"] - Y)).mean(1))) == 0 else " ; sens variable selon la graine")},
         "erreur_sur_500_images_d_entrainement": W,
         "erreur_des_points_px": {"mediane": float(np.median(K)), "moyenne": float(K.mean()), "quatre_points_de_l_angle_mediane": float(np.median(K[..., Q])), "au_dela_de_10_px": float((K[..., Q] > 10).mean())}, "sous_groupes": {n: {"images": int(i.sum()), "points": float(E["points"][i].mean()), "direct": float(E["direct"][i].mean())} for n, i in G.items()}}
    e = np.abs(A["points"][0] - Y); o = sorted(range(len(Y)), key=lambda i: (e[i], nom[i])); R["cas"] = {f"centile_{c}": str(nom[o[round(c / 100 * (len(o) - 1))]]) for c in (5, 50, 95)}; R["cas"]["pire"] = str(nom[o[-1]])
    json.dump(R, open(f"{a.sortie}/resultats.json", "w"), indent=1, ensure_ascii=False); pd.DataFrame({"image": nom, "reference": Y, **{f"{k}_{g}": A[k][g] for k in ("points", "direct") for g in GRAINES}}).round(3).to_csv(f"{a.sortie}/par_image.csv", index=False); print(json.dumps(R, indent=1, ensure_ascii=False))
