"""
Dual triangle meshes of the hex meshes in data/hmeshes/.

Every face of the hex mesh becomes a vertex, its barycentre (the mean of its
corners); every inner vertex of the hex mesh becomes a face, joining the
barycentres of the faces around it in cyclic order. Boundary vertices have no
closed ring of faces and give no face. Where every inner vertex has valence 3,
as in these meshes, the dual is a triangle mesh; a higher valence would give
a polygon, which is reported and fan-triangulated.

The cyclic order follows the half-edges, so the dual faces are oriented like
the hex faces; this is checked against the hex face normals.

    python scripts/hex_dual.py            # every data/hmeshes/*.obj
    python scripts/hex_dual.py dome1_hex  # one mesh

Writes data/trimeshes/<name>_dual.obj.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Chakana_Geo" / "hanan" / "src"))

from hanan.geometry.io import read_obj, write_obj  # noqa: E402

HEX_DIR = ROOT / "data" / "hmeshes"
TRI_DIR = ROOT / "data" / "trimeshes"


def _normal(P):
    """Unit normal of a polygon by Newell's formula."""
    n = np.cross(P, np.roll(P, -1, axis=0)).sum(axis=0)
    return n / np.linalg.norm(n)


def hex_dual(V, F):
    """(barycentres, dual faces, number of non-triangular rings)."""
    V = np.asarray(V, float)
    bary = np.array([V[f].mean(axis=0) for f in F])

    # half-edge a -> b  ->  the face it belongs to
    face_of = {}
    for fi, f in enumerate(F):
        for k in range(len(f)):
            face_of[(f[k], f[(k + 1) % len(f)])] = fi
    # at vertex v of face f (... p -> v -> n ...): the next face around v is
    # the one holding the half-edge v -> p
    prev_at = {}
    for fi, f in enumerate(F):
        for k in range(len(f)):
            prev_at[(fi, f[k])] = f[k - 1]

    seen, dual, n_poly = set(), [], 0
    for fi, f in enumerate(F):
        for v in f:
            if v in seen:
                continue
            ring, g = [], fi
            while True:
                ring.append(g)
                g = face_of.get((v, prev_at[(g, v)]))
                if g is None or g == fi:
                    break
            seen.add(v)
            if g is None:
                continue                       # boundary vertex: open ring
            if len(ring) > 3:
                n_poly += 1
                dual += [[ring[0], ring[i], ring[i + 1]] for i in range(1, len(ring) - 1)]
            else:
                dual.append(ring)
    return bary, np.array(dual, dtype=np.int32), n_poly


def main(names):
    TRI_DIR.mkdir(parents=True, exist_ok=True)
    for name in names:
        V, F = read_obj(HEX_DIR / f"{name}.obj")
        V = np.asarray(V, float)
        bary, T, n_poly = hex_dual(V, F)

        # orientation check: each dual triangle against the mean normal of
        # its three hex faces
        hex_n = np.array([_normal(V[f]) for f in F])
        tri_n = np.cross(bary[T[:, 1]] - bary[T[:, 0]], bary[T[:, 2]] - bary[T[:, 0]])
        agree = np.einsum("ij,ij->i", tri_n, hex_n[T].sum(axis=1)) > 0
        if agree.mean() < 0.5:
            T = T[:, ::-1]
            agree = ~agree

        out = TRI_DIR / f"{name}_dual.obj"
        write_obj(out, bary, T)
        print(f"{name}: {len(F)} hex faces -> {len(bary)} vertices, {len(T)} triangles"
              + (f" ({n_poly} rings of valence > 3 fan-triangulated)" if n_poly else "")
              + f"; orientation agrees with the hex mesh on {agree.mean():.1%}; -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1:] or sorted(p.stem for p in HEX_DIR.glob("*.obj")))
