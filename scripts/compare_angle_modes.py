"""
Target angle pi/3 on torus_inverted_gui_circular with the two angle energies,
both starting from the discrete central spheres (paper Sec. 6.1):

    squared   paper Eq. (9), p^2 - cos^2(alpha)  -> run angle60
    oriented  p - cos(alpha) (not in the paper)  -> run angle60_oriented

Paper weights, 60 iterations. Exports each run like the other STriangle
scripts (output/scripts/striangle/<mesh>/<run>/) and writes compare_angle_modes.png there: the faces coloured
by the side of their sphere centre, and the angle histograms.

    python scripts/compare_angle_modes.py
"""

import io
import os
import sys
import contextlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
for sub in ("hanan/src", "kayviz/src"):
    sys.path.insert(0, str(ROOT / "Chakana_Geo" / sub))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

import moebius.striangle as stri  # noqa: E402

MESH = "torus_inverted_gui_circular"
ALPHA = 60.0
MAX_ITER = 60
WEIGHTS = dict(w_sphere=1.0, w_unit=100.0, w_angle=0.01, w_reg=0.0)
MODES = (("squared", "angle60", "Eq. (9): p² − cos²α"),
         ("oriented", "angle60_oriented", "oriented: p − cos α"))
NORMAL, OTHER, FLAT = "#2a78d6", "#eb6834", "#b0b0b0"   # centre side; near-plane
FLAT_RADIUS = 1e3     # radius / median edge above which a sphere counts as a plane


def run(mode, tag):
    st = stri.load_trimesh(MESH, tag, mesh_dir=stri.QMESH_DIR,
                           out_dir=stri.STRI_SCRIPTS_OUT_DIR)
    stri.init_spheres(st, fit="central")
    stri.setup_optimizer(st, alpha_deg=ALPHA, angle_mode=mode, **WEIGHTS)
    with contextlib.redirect_stdout(io.StringIO()):
        stri.run_optimizer(st, max_iter=MAX_ITER)
    stri.report(st, f"{tag}: ")
    stri.export_results(st, "bisector", 30)
    return st


def main():
    runs = [(run(mode, tag), title) for mode, tag, title in MODES]
    n = len(runs)

    fig = plt.figure(figsize=(6 * n, 8.5))
    for k, (st, title) in enumerate(runs):
        A, B, C = stri.spheres(st)
        side = stri.centre_side(A, B, st.V[st.F].mean(axis=1), st.n_face)
        L = np.median(np.linalg.norm(st.V[st.e_u] - st.V[st.e_w], axis=1))
        flat = 1.0 / (2.0 * np.abs(A)) > FLAT_RADIUS * L
        a = stri.intersection_angles(st)
        ok = np.isfinite(a)

        ax = fig.add_subplot(2, n, k + 1, projection="3d")
        colors = np.where(flat, FLAT, np.where(side > 0, NORMAL, OTHER))
        ax.add_collection3d(Poly3DCollection(st.V[st.F], facecolors=colors,
                                             edgecolors=(0.2, 0.2, 0.2), linewidths=0.2))
        lo, hi = st.V.min(axis=0), st.V.max(axis=0)
        c, s = 0.5 * (lo + hi), 0.5 * (hi - lo).max()
        ax.set_xlim(c[0] - s, c[0] + s); ax.set_ylim(c[1] - s, c[1] + s)
        ax.set_zlim(c[2] - s, c[2] + s)
        ax.view_init(35, -60); ax.set_axis_off()
        ax.set_title(f"{title}\ncentres: {np.sum((side > 0) & ~flat)} normal side (blue), "
                     f"{np.sum((side < 0) & ~flat)} other side (orange),\n"
                     f"{flat.sum()} near-planes (grey)", fontsize=10, loc="left")

        ax = fig.add_subplot(2, n, k + 1 + n)
        ax.hist(a[ok], bins=np.arange(0, 91, 2.5), histtype="step", linewidth=2, color="#2a78d6")
        ax.axvline(ALPHA, color="0.4", linestyle="--", linewidth=1)
        ax.text(ALPHA + 1, ax.get_ylim()[1] * 0.92, "target π/3", color="0.3", fontsize=9)
        ax.set_xlabel("intersection angle (deg)")
        ax.set_ylabel("edges")
        ax.set_title(f"mean {a[ok].mean():.1f}°, median {np.median(a[ok]):.1f}°, "
                     f"max {a[ok].max():.1f}°", fontsize=10, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="0.9"); ax.set_axisbelow(True)

    plt.tight_layout()
    out = os.path.join(os.path.dirname(runs[0][0].save_path), "compare_angle_modes.png")
    plt.savefig(out, dpi=110)
    print(f"figure -> {out}")


if __name__ == "__main__":
    main()
