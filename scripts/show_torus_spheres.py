"""
Initial and optimised spheres of torus_inverted_gui_circular in the kayviz
viewer, in the input units:

    initial      the discrete central spheres (paper Sec. 6.1)
    angle0       optimised, target angle 0 (smooth)       } from torus_moebius.py
    angle60      optimised, target angle pi/3             } (output/scripts/sqmesh/<mesh>/)

each as bisector panels, their boundary curves and the sphere centres (joined
along neighbouring faces), and the input mesh coloured by the largest
intersection angle of each face for every set. The three sets are shown side
by side (shifted along x) unless --overlay.

    python scripts/show_torus_spheres.py [--overlay]
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
for sub in ("hanan/src", "kayviz/src"):
    sys.path.insert(0, str(ROOT / "Chakana_Geo" / sub))

import kayviz as kv  # noqa: E402
from hanan.geometry.construction import merge_curves  # noqa: E402

import moebius.striangle as stri  # noqa: E402
from moebius.glyphs import panels_from_spheres  # noqa: E402
from moebius.utils.spheres import (  # noqa: E402
    center_radius_from_implicit, implicit_sphere_from_center_radius,
)

MESH = "torus_inverted_gui_circular"
COLORS = {"initial": (0.75, 0.75, 0.75), "angle0": (0.55, 0.7, 0.9), "angle60": (0.95, 0.7, 0.45)}


def read_spheres_dat(path):
    rows = [line.split() for line in open(path) if line.startswith("s ")]
    S = np.array([[float(x) for x in r[1:5]] for r in rows])
    return implicit_sphere_from_center_radius(S[:, :3], S[:, 3])


def sphere_sets():
    """(name, V, F, A, B, C) in the input units."""
    st = stri.load_trimesh(MESH, "show", mesh_dir=stri.QMESH_DIR)
    stri.init_spheres(st, fit="central")
    V = st.V / st.scale + st.offset
    sets = [("initial", V, st.F, *stri.unscaled_spheres(st, st.A0, st.B0, st.C0))]
    root = os.path.join(str(stri.SQMESH_DIR), MESH)
    for run in ("angle0", "angle60"):
        path = os.path.join(root, run, "spheres.dat")
        if not os.path.isfile(path):
            raise SystemExit(f"{path} missing: run scripts/torus_moebius.py first")
        sets.append((run, V, st.F, *read_spheres_dat(path)))
    return st, sets


def angles(A, B, C, f1, f2):
    p = np.einsum("ij,ij->i", B[f1], B[f2]) - 2.0 * (A[f2] * C[f1] + A[f1] * C[f2])
    u = np.einsum("ij,ij->i", B, B) - 4.0 * A * C
    c = np.abs(p) / np.sqrt(np.maximum(u[f1] * u[f2], 1e-300))
    out = np.full(len(c), np.nan)
    out[c <= 1] = np.degrees(np.arccos(c[c <= 1]))
    return out


def show(overlay: bool):
    st, sets = sphere_sets()
    width = np.ptp(sets[0][1][:, 0])
    for k, (name, V, F, A, B, C) in enumerate(sets):
        shift = np.zeros(3) if overlay else np.array([1.3 * width * k, 0.0, 0.0])
        Vs = V + shift
        # sphere centres move with the shift: translate the spheres too
        A2, B2, C2 = A, B + 2.0 * A[:, None] * shift, C + B @ shift + A * (shift @ shift)
        a = angles(A, B, C, st.e_f1, st.e_f2)
        face_max = np.zeros(len(F))
        np.maximum.at(face_max, st.e_f1, np.nan_to_num(a, nan=90.0))
        np.maximum.at(face_max, st.e_f2, np.nan_to_num(a, nan=90.0))
        ok = np.isfinite(a)
        print(f"{name:8}: intersection angle mean {a[ok].mean():.2f}°, median "
              f"{np.median(a[ok]):.2f}°, max {a[ok].max():.2f}°")

        kv.register_surface_mesh(f"{name}: mesh", Vs, F, color=(0.8, 0.8, 0.8),
                                 show_edges=True, show=False)
        kv.add_scalar_quantity(f"{name}: mesh", "max intersection angle (deg)", face_max,
                               defined_on="faces", cmap="inferno", show=False)
        pV, pF, curves = panels_from_spheres(Vs, F, A2, B2, C2, method="bisector",
                                             target_triangles=30, return_boundaries=True)
        kv.register_surface_mesh(f"{name}: panels", pV, pF, color=COLORS[name])
        kv.register_curve_network(f"{name}: panel boundaries", *merge_curves(curves),
                                  color=(0.1, 0.1, 0.1), radius=0)
        c, _, plane = center_radius_from_implicit(A2, B2, C2)
        keep = ~plane
        idx = -np.ones(len(c), dtype=int)
        idx[keep] = np.arange(keep.sum())
        E = idx[np.column_stack([st.e_f1, st.e_f2])]
        E = E[(E >= 0).all(axis=1)]
        kv.register_point_cloud(f"{name}: sphere centres", c[keep], color=(0.6, 0.02, 0.8),
                                radius=0.004 * width)
        kv.register_curve_network(f"{name}: sphere centres: neighbours", c[keep], E,
                                  color=(0.6, 0.02, 0.8), radius=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--overlay", action="store_true", help="no side-by-side shift")
    args = ap.parse_args()
    kv.init()
    show(args.overlay)
    kv.show()


if __name__ == "__main__":
    main()
