"""Deux façons de mesurer l'angle, avec le même encodeur (ResNet34) : « direct » (l'angle sort du réseau) et « points » (23 points repères, puis la géométrie).

Aucune mesure n'est calculée ici. python src/entrainer.py --donnees donnees --sortie predictions
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import segmentation_models_pytorch as smp
import timm
import torch
import torch.nn.functional as F

from angles import cobb

LOT, SIGMA = 16, 2.0


def modele(nom):
    return smp.Unet("resnet34", encoder_weights="imagenet", in_channels=1, classes=23) if nom == "points" else timm.create_model("resnet34.tv_in1k", pretrained=True, in_chans=1, num_classes=1)


def augmente(x, p, g):
    """Rotation ± 10°, échelle ± 10 %, décalage ± 5 %, contraste et luminosité. La même transformation est appliquée aux points."""
    n, _, h, l = x.shape; dev = x.device; u = lambda b: ((torch.rand(n, generator=g) * 2 - 1) * b).to(dev); a, e, tx, ty = u(np.pi / 18), 1 + u(.1), u(.05) * l, u(.05) * h; c, s = torch.cos(a) * e, torch.sin(a) * e
    m = torch.tensor([(l - 1) / 2, (h - 1) / 2], device=dev); A = torch.stack([torch.stack([c, -s], 1), torch.stack([s, c], 1)], 1); t = torch.stack([tx, ty], 1)
    p2 = torch.einsum("nij,nkj->nki", A, p - m) + m + t[:, None]
    yy, xx = torch.meshgrid(torch.arange(h, device=dev), torch.arange(l, device=dev), indexing="ij"); o = torch.stack([xx, yy], -1).float().view(-1, 2)
    src = torch.einsum("nij,nkj->nki", torch.linalg.inv(A), o[None] - m - t[:, None]) + m; gr = torch.stack([(src[..., 0] * 2 + 1) / l - 1, (src[..., 1] * 2 + 1) / h - 1], -1).view(n, h, l, 2)
    x = F.grid_sample(x, gr, align_corners=False); return (x * (1 + u(.2))[:, None, None, None] + u(.1)[:, None, None, None]).clamp(0, 1), p2


def perte_points(s, p):
    """Entropie croisée entre la carte prédite et une gaussienne centrée sur le point. Les points sortis du cadre ne comptent pas."""
    n, k, h, l = s.shape; dev = s.device; gx = torch.exp(-(torch.arange(l, device=dev) - p[..., :1]) ** 2 / (2 * SIGMA ** 2)); gy = torch.exp(-(torch.arange(h, device=dev) - p[..., 1:]) ** 2 / (2 * SIGMA ** 2)); q = gy[..., None] * gx[..., None, :]
    dans = ((p[..., 0] > 2) & (p[..., 0] < l - 3) & (p[..., 1] > 2) & (p[..., 1] < h - 3)).float(); q = q / q.sum((2, 3), keepdim=True).clamp(min=1e-6)
    return (-(q * F.log_softmax(s.flatten(2), -1).view(n, k, h, l)).sum((2, 3)) * dans).sum() / dans.sum().clamp(min=1)


def lit_points(s):
    """Maximum de chaque carte, affiné par la moyenne pondérée des 11 x 11 pixels voisins."""
    n, k, h, l = s.shape; i = s.flatten(2).argmax(-1); y, x = i // l, i % l; r = torch.arange(-5, 6, device=s.device); Y, X = (y[..., None, None] + r[:, None]).clamp(0, h - 1).expand(n, k, 11, 11), (x[..., None, None] + r[None]).clamp(0, l - 1).expand(n, k, 11, 11)
    v = torch.gather(s.flatten(2), 2, (Y * l + X).flatten(2)).float().softmax(-1); return torch.stack([(v * X.flatten(2)).sum(-1), (v * Y.flatten(2)).sum(-1)], -1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--donnees", default="donnees"); ap.add_argument("--sortie", default="predictions"); ap.add_argument("--epoques", type=int, default=25); ap.add_argument("--essai", type=int, default=0); a = ap.parse_args(); os.makedirs(a.sortie, exist_ok=True)
    z = np.load(f"{a.donnees}/images.npz"); X, P, te = z["X"], z["points"], z["test"]; dev = "cuda" if torch.cuda.is_available() else "cpu"; app, test = np.where(~te)[0], np.where(te)[0]
    if a.essai: app, test = app[:a.essai], test[:a.essai]
    temoin = np.random.default_rng(0).permutation(app)[:500]   # images d'entraînement relues sans augmentation, pour voir si un réseau est sous-entraîné
    Y = cobb(P); moy, ect = float(Y[app].mean()), float(Y[app].std()); env = {"torch": torch.__version__, "smp": smp.__version__, "timm": timm.__version__, "epoques": a.epoques, "entrainement": len(app), "test": len(test), "empreinte": hashlib.md5(open(__file__, "rb").read() + X[::50].tobytes() + P.tobytes() + te.tobytes()).hexdigest()}; f = f"{a.sortie}/environnement.json"
    if os.path.exists(f): assert json.load(open(f)) == env, "environnement différent de celui des entraînements déjà faits"
    json.dump(env, open(f, "w"), indent=1); X, P = torch.from_numpy(X), torch.from_numpy(P); norme = lambda x: (x - .449) / .226; amp = dev == "cuda"
    for graine in (0, 1, 2):
        for nom in ("points", "direct"):
            f = f"{a.sortie}/{nom}_g{graine}.npz"
            if os.path.exists(f): continue
            t = time.time(); torch.manual_seed(graine); g = torch.Generator().manual_seed(graine); m = modele(nom).to(dev); pas = len(app) // LOT; opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-2); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=a.epoques * pas, pct_start=.1); ech = torch.amp.GradScaler(dev, enabled=amp); m.train()
            for e in range(a.epoques):
                perm, cumul = app[torch.randperm(len(app), generator=g).numpy()], 0.
                for j in range(pas):
                    i = perm[j * LOT:(j + 1) * LOT]; x, p = augmente(X[i].to(dev).float()[:, None] / 255, P[i].to(dev), g)
                    with torch.autocast(dev, enabled=amp): s = m(norme(x))
                    perte = perte_points(s.float(), p) if nom == "points" else F.smooth_l1_loss(s.float()[:, 0], (torch.tensor(Y[i], dtype=torch.float32, device=dev) - moy) / ect, beta=.1)
                    opt.zero_grad(); ech.scale(perte).backward(); ech.step(opt); ech.update(); sched.step(); cumul += perte.item() / pas
                assert np.isfinite(cumul)
                if e % 5 == 4 or e == 0: print(f"  {nom} g{graine} époque {e + 1}, perte d'entraînement {cumul:.4f}, {time.time() - t:.0f} s", flush=True)
            m.eval()

            @torch.no_grad()
            def predit(ix):
                o = []
                for j in range(0, len(ix), LOT):
                    with torch.autocast(dev, enabled=amp): s = m(norme(X[ix[j:j + LOT]].to(dev).float()[:, None] / 255))
                    o.append((lit_points(s.float()) if nom == "points" else s.float()[:, 0] * ect + moy).cpu().numpy())
                return np.concatenate(o)
            sortie = predit(test)
            if graine == 0: torch.save({k: v.half() if v.is_floating_point() else v for k, v in m.state_dict().items()}, f"{a.sortie}/{nom}_g0.pt")
            np.savez(f + ".tmp.npz", image=z["image"][test], sortie=sortie, image_temoin=z["image"][temoin], sortie_temoin=predit(temoin)); os.replace(f + ".tmp.npz", f); print(os.path.basename(f), f"{time.time() - t:.0f} s", flush=True)
