"""Angle de Cobb C2-C7 à partir des points repères. Lordose positive, comme dans CSXA."""
import numpy as np

POINTS = ["C2 centroid", "C2 bottom left", "C2 bottom right"] + [f"C{v} {a} {b}" for v in range(3, 8) for a in ("top", "bottom") for b in ("left", "right")]
Q = [POINTS.index(p) for p in ("C2 bottom left", "C2 bottom right", "C7 bottom left", "C7 bottom right")]


def cobb(p):
    """p : (..., 23, 2) en pixels de même échelle en x et en y. Différence de pente des plaques inférieures de C2 et de C7, en degrés."""
    u, v = p[..., Q[1], :] - p[..., Q[0], :], p[..., Q[3], :] - p[..., Q[2], :]
    d = np.degrees(np.arctan2(u[..., 1], u[..., 0]) - np.arctan2(v[..., 1], v[..., 0])); return (d + 180) % 360 - 180
