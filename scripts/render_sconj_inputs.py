#!/usr/bin/env python
"""
Render the B-spline surfaces used as S-conjugacy inputs.

    python scripts/render_sconj_inputs.py                 # every surface with a run
    python scripts/render_sconj_inputs.py Roof rot        # just these

A surface counts as an input when output/notebooks/sconjugacy/<name>/ exists.
Each one is loaded as load_sconj_surface does (control points in [-BOX, BOX]^3)
and drawn in kayviz with its u/v isoparameter lines (u = const red, v = const
blue). Two views per surface go to output/images/sconjugacy_inputs/<name>_v0.png
and _v1.png; overview.png is the contact sheet.

The pixels come from a browser tab: the script opens one in headless Chrome
unless --no-browser is given (then open kv.url() yourself).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import kayviz as kv
from moebius.utils.bsplines import read_bspline_json, sample_bspline_surface
from moebius.sconjugacy import BOX

BSPLINE_DIR = ROOT / "data" / "bsplines"
RUN_DIR     = ROOT / "output" / "notebooks" / "sconjugacy"
OUT         = ROOT / "output" / "images" / "sconjugacy_inputs"
CHROME      = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

N_SAMPLES = 120     # grid for the surface
N_ISO     = 11      # isoparameter lines per direction
VIEWS = (
    {"dir": (1.0, 0.7, 1.0),   "zoom": 1.05},
    {"dir": (-1.0, 0.5, -0.8), "zoom": 1.05},
)


def isolines(bsp, fixed_u: bool):
    t = np.linspace(0.0, 1.0, N_SAMPLES)
    P, E = [], []
    for s in np.linspace(0.0, 1.0, N_ISO):
        c = (bsp(np.array([s]), t) if fixed_u else bsp(t, np.array([s]))).reshape(-1, 3)
        k = sum(len(p) for p in P)
        P.append(c)
        E.append(np.stack([np.arange(k, k + len(c) - 1), np.arange(k + 1, k + len(c))], 1))
    return np.concatenate(P), np.concatenate(E)


def show_surface(bsp):
    kv.clear()
    t = np.linspace(0.0, 1.0, N_SAMPLES)
    V, F = sample_bspline_surface(bsp, t, t)
    kv.register_surface_mesh("surface", V, F, color=(0.62, 0.72, 0.85),
                             back_color=(0.85, 0.75, 0.6))
    radius = 0.0022 * np.ptp(V, axis=0).max()
    P, E = isolines(bsp, fixed_u=True)
    kv.register_curve_network("u = const", P, E, color=(0.65, 0.15, 0.15), radius=radius)
    P, E = isolines(bsp, fixed_u=False)
    kv.register_curve_network("v = const", P, E, color=(0.15, 0.3, 0.65), radius=radius)


def wait_for_tab(timeout=60.0):
    t0 = time.time()
    while True:
        try:
            kv.screenshot_views(views=[VIEWS[0]], width=16, height=16, timeout=5)
            return
        except RuntimeError:
            if time.time() - t0 > timeout:
                raise
            time.sleep(1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--size", type=int, default=900)
    args = ap.parse_args()

    names = args.names or sorted((p.name for p in RUN_DIR.iterdir() if p.is_dir()),
                                 key=str.lower)
    OUT.mkdir(parents=True, exist_ok=True)

    kv.init()
    browser = None
    if not args.no_browser:
        browser = subprocess.Popen(
            [CHROME, "--headless=new", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
             "--window-size=1400,1000", f"--user-data-dir={tempfile.mkdtemp()}", kv.url()],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        print(f"open {kv.url()} and keep the tab open")

    try:
        show_surface(read_bspline_json(str(BSPLINE_DIR / f"{names[0]}.json"),
                                       normalize_factor=2.0 * BOX))
        wait_for_tab()
        rows, labels = [], []
        for name in names:
            path = BSPLINE_DIR / f"{name}.json"
            if not path.exists():
                print(f"skip {name}: no {path.relative_to(ROOT)}")
                continue
            show_surface(read_bspline_json(str(path), normalize_factor=2.0 * BOX))
            time.sleep(0.5)
            blobs = kv.screenshot_views(views=VIEWS, width=args.size, height=args.size)
            for i, b in enumerate(blobs):
                (OUT / f"{name}_v{i}.png").write_bytes(b)
            rows.append(blobs)
            labels.append(name)
            print(f"wrote {name}")
        if rows:
            kv.save_grid(str(OUT / "overview.png"), rows, labels=labels)
            print("wrote overview.png")
    finally:
        if browser is not None:
            browser.terminate()


if __name__ == "__main__":
    main()
