"""
Run the STriangle notebook (notebooks/striangle.ipynb) on every triangle mesh
of data/trimeshes/, with the notebook's parameters, and export per mesh to
output/scripts/striangle/<mesh>/<experiment>/, in the input units:

    sphere_panels.obj       the spherical panels (one triangle mesh)
    panel_boundaries.obj    their boundary curves, merged with hanan's
                            merge_curves (OBJ points and "l i j" lines)
    spheres.dat             one row "s cx cy cz r" per sphere (= per face, in
                            face order), then one row "s_adj i j k" per sphere
                            in the same order: the indices (from 0) of the
                            spheres of the faces sharing an edge with it

    python scripts/run_striangle.py                  # every mesh
    python scripts/run_striangle.py blob catenoid    # some of them
"""

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
for sub in ("hanan/src", "kayviz/src"):
    sys.path.insert(0, str(ROOT / "Chakana_Geo" / sub))


import moebius.striangle as stri  # noqa: E402

# ── the notebook's parameters ────────────────────────────────────────────────
EXPERIMENT_NAME = "experiment0"
BOX          = 4.0          # vertices in [-BOX, BOX]^3 during the optimisation
RING         = "vertex"     # initial spheres: triangle + 1-ring (paper Sec. 5.4)
FIT          = "paper"      # least-squares sphere (paper Sec. 3 ii)
SIDE         = None
MAX_ITER     = 60           # Table 1, Fig. 20
ALPHA_DEG    = 0.0
W_SPHERE     = 1.0          # paper Table 1, w = lambda^2
W_UNIT       = 100.0
W_ANGLE      = 0.01
W_REG        = 0.0          # off: the paper adds it with the support structure
PANEL_METHOD = "bisector"   # paper Fig. 26 (d)
PANEL_TRIANGLES = 30        # target triangles per panel, as in the notebook viewer
# ─────────────────────────────────────────────────────────────────────────────


def run(name: str) -> None:
    t0 = time.time()
    st = stri.load_trimesh(name, EXPERIMENT_NAME, out_dir=stri.STRI_SCRIPTS_OUT_DIR, box=BOX)
    stri.init_spheres(st, ring=RING, fit=FIT, side=SIDE)
    stri.setup_optimizer(st, w_sphere=W_SPHERE, w_unit=W_UNIT, w_angle=W_ANGLE,
                         w_reg=W_REG, alpha_deg=ALPHA_DEG)
    stri.run_optimizer(st, max_iter=MAX_ITER)
    print()
    stri.report(st, "init:      ", st.A0, st.B0, st.C0)
    stri.report(st, "optimised: ")

    stri.export_results(st, panel_method=PANEL_METHOD, target_triangles=PANEL_TRIANGLES,
                        mesh=False)
    print(f"[{time.time() - t0:.0f} s]\n")


def main(names) -> None:
    names = names or sorted(p.stem for p in stri.TRIMESH_DIR.glob("*.obj"))
    failed = []
    for name in names:
        print(f"{'=' * 78}\n{name}\n{'=' * 78}")
        try:
            run(name)
        except Exception as exc:                 # keep going with the other meshes
            failed.append(name)
            print(f"{name}: FAILED — {type(exc).__name__}: {exc}\n")
    print(f"done: {len(names) - len(failed)} of {len(names)} meshes"
          + (f"; failed: {', '.join(failed)}" if failed else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
