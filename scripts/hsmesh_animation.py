"""
Growth animation of an SHex-mesh (Kilian et al. 2023, Sec. 7) for Blender:
the spheres start small and equal and grow towards the curvature spheres; a
frame is written every --every iterations to

    output/scripts/sh_meshes/animation/<mesh>/<name>/
        mesh.obj                         the input triangle mesh
        panels/panels_0000.obj ...       the hex panels per frame
        boundaries/boundaries_0000.obj   their boundary curves (OBJ lines)
        centres/centres_0000.obj         the mesh of sphere centres
        axes/axes_0000.obj               the node axes (OBJ lines)
        spheres/spheres_0000.dat         "s cx cy cz r" rows, then "s_adj" rows
        frames.txt                       iteration and state per frame

in the input units. Early frames have no panels while the spheres do not yet
meet their neighbours; the spheres themselves are in spheres_*.dat.
Same settings as scripts/hsmesh_gui.py.

Each LM step is scaled by --step (default 0.03) so the spheres grow slowly.

    python scripts/hsmesh_animation.py --mesh catenoid --frames 200 --every 1 --step 0.03
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Chakana_Geo" / "hanan" / "src"))

import moebius.hsmesh as hs  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mesh", default="catenoid")
    ap.add_argument("--name", default="anim")
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--every", type=int, default=1, help="iterations per frame")
    ap.add_argument("--step", type=float, default=0.03,
                    help="scale of each optimisation step (1 = full LM step)")
    ap.add_argument("--flip", action="store_true", help="the other side")
    ap.add_argument("--init-factor", type=float, default=0.01)
    ap.add_argument("--w-cs", type=float, default=1e-4)
    ap.add_argument("--w-ortho", type=float, default=1.0)
    ap.add_argument("--w-fair", type=float, default=0.1)
    ap.add_argument("--w-line", type=float, default=100.0)
    ap.add_argument("--delta", type=float, default=10.0, help="degrees")
    ap.add_argument("--no-cut", action="store_true", help="drop the boundary panels")
    args = ap.parse_args()

    st = hs.load_hsmesh(args.mesh)
    side = hs.choose_side(st) * (-1 if args.flip else 1)
    hs.init_spheres(st, side=side, init_factor=args.init_factor)
    root = os.path.join(str(hs.ANIMATION_DIR), args.mesh, args.name)
    hs.record_animation(st, root, n_frames=args.frames, iters_per_frame=args.every,
                        cut_boundary=not args.no_cut, delta_deg=args.delta,
                        step_scale=args.step,
                        w_cs=args.w_cs, w_ortho=args.w_ortho, w_fair=args.w_fair,
                        w_line=args.w_line)
    hs.report(st, args.delta, "last frame: ")


if __name__ == "__main__":
    main()
