"""Closed, watertight hull OBJs in the BEM frame for SEA-Stack's nonlinear hydrostatics / Froude-Krylov.

SEA-Stack wants one closed OBJ per hydro body, in the same frame as the BEM data (float at its
real (x, y) position, still-water level z = 0); it subtracts the H5 centre of gravity itself.
The visual OBJs in geometry/ are in the float's own frame (origin on the float axis at the SWL), so
this script welds duplicate vertices (the keel apex), drops degenerate faces, makes the face
winding outward, checks that every edge is shared by exactly two faces, and translates each hull
to its float position (x, y taken from the BEM H5).

Usage: python make_bem_objs.py            -> meshes_bem_obj/{bow,mid_port,mid_stbd,aft}.obj
"""
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
NAMES = ["bow", "mid_port", "mid_stbd", "aft"]           # = body1 .. body4 in the H5


def load_obj(path):
    v, f = [], []
    for ln in path.read_text().splitlines():
        t = ln.split()
        if not t:
            continue
        if t[0] == "v":
            v.append([float(x) for x in t[1:4]])
        elif t[0] == "f":
            f.append([int(x.split("/")[0]) - 1 for x in t[1:]])
    return np.array(v), f


def weld(v, faces, tol=1e-6):
    key = np.round(v / tol).astype(np.int64)
    uniq, inv = {}, np.empty(len(v), int)
    out = []
    for i, k in enumerate(map(tuple, key)):
        if k not in uniq:
            uniq[k] = len(out)
            out.append(v[i])
        inv[i] = uniq[k]
    new = []
    for f in faces:
        g = [inv[i] for i in f]
        g = [x for j, x in enumerate(g) if x != g[j - 1]]      # drop repeated neighbours
        if len(g) >= 3:
            new.append(g)
    return np.array(out), new


def triangulate(faces):
    tris = []
    for f in faces:
        for k in range(1, len(f) - 1):
            tris.append([f[0], f[k], f[k + 1]])
    return tris


def check_closed(tris):
    edges = {}
    for t in tris:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            edges[(a, b)] = edges.get((a, b), 0) + 1
    bad = [e for e, n in edges.items() if n != 1 or edges.get((e[1], e[0]), 0) != 1]
    return len(bad)


def volume(v, tris):
    a, b, c = (v[[t[i] for t in tris]] for i in range(3))
    return float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0)


def main():
    out = HERE / "meshes_bem_obj"
    out.mkdir(exist_ok=True)
    with h5py.File(HERE / "hydroData" / "m4_newcog_dirs.h5", "r") as f:
        xy = [np.asarray(f[f"body{i}/properties/cg"]).ravel()[:2] for i in range(1, 5)]
    for name, (x, y) in zip(NAMES, xy):
        v, faces = load_obj(HERE / "geometry" / f"{name}.obj")
        v, faces = weld(v, faces)
        tris = triangulate(faces)
        vol = volume(v, tris)
        if vol < 0:
            tris = [[t[0], t[2], t[1]] for t in tris]
            vol = -vol
        nbad = check_closed(tris)
        v = v + np.array([x, y, 0.0])
        with open(out / f"{name}.obj", "w") as fh:
            fh.write(f"# {name}: closed hull in the BEM frame, welded, outward winding\n")
            for p in v:
                fh.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
            for t in tris:
                fh.write(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")
        print(f"{name:9s} verts {len(v):5d} tris {len(tris):5d} | open edges {nbad} | enclosed volume {vol:7.3f} m^3 "
              f"| z range {v[:, 2].min():.3f} .. {v[:, 2].max():.3f}")


if __name__ == "__main__":
    main()
