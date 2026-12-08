"""
STriangle pipeline — spheres on the faces of a triangle mesh, Kilian et al.
2023, "Meshes with Spherical Faces" (ACM TOG 42(6), 184).

The vertices of the triangle mesh are fixed; each face f gets a sphere s_f
through its three vertices, and the spheres are optimised so that neighbouring
spheres meet at a small intersection angle.

Stage overview
--------------
0. load_trimesh         read data/trimeshes/<name>.obj, interior edges, normals
1. init_spheres         least-squares sphere of the triangle and its 1-ring
                        (paper Sec. 3 ii, Sec. 5.4)
2. setup_optimizer      E_sphere (vertices fixed), E_unit, E_angle(alpha) —
   run_optimizer        paper Eq. (6) for an STriangle mesh without support
                        structure (Sec. 5.4); E_reg optional, off by default
3. save_results         OBJ files and state pickle

Weights and scale
-----------------
hanan's Optimizer minimises sum_t w_t |r_t|^2, and the paper's Eq. (6) is
sum_t lambda_t^2 E_t, so w = lambda^2. Table 1 (lambda_sphere = 1,
lambda_unit = 10, lambda_angle = 0.1, lambda_reg = 3.5) gives the defaults
w = 1, 100, 0.01, 12.25 (E_reg is off by default, see setup_optimizer).

The terms scale differently with the mesh — the normalised E_sphere residual
is a distance (E ~ L^2), E_reg ~ |n_e| |c - c'| / (r r') (E ~ 1/L^2), E_angle
is scale free — so one set of weights only means the same on every mesh at a
fixed size. load_trimesh therefore normalises the vertices to fit the box
[-box, box]^3 (box = 4) with hanan's normalize_vertices: bounding box centred
at the origin, uniformly scaled so its longest side is 2 box. save_results writes everything back in the input
units.
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.linalg import eig

from hanan.geometry.construction import merge_curves, normalize_vertices
from hanan.geometry.io import read_obj, write_obj
from hanan.optimization import Optimizer

from moebius.energies import SphereFit, SphereUnit, SphereAngle, SphereReg
from moebius.pipeline import DATA_DIR, OUT_DIR, SCRIPTS_OUT_DIR
from moebius.utils.spheres import (center_radius_from_implicit,
                                   implicit_sphere_from_center_radius)

TRIMESH_DIR = DATA_DIR / "trimeshes"
QMESH_DIR = DATA_DIR / "qmeshes"
STRI_OUT_DIR = OUT_DIR / "striangle"                  # notebook
STRI_SCRIPTS_OUT_DIR = SCRIPTS_OUT_DIR / "striangle"  # run_striangle, compare_angle_modes
SQMESH_DIR = SCRIPTS_OUT_DIR / "sqmesh"   # torus Möbius experiments, moebius_gui


# ── State ─────────────────────────────────────────────────────────────────────

@dataclass
class STriangleState:
    name: str = ""
    experiment_name: str = "experiment0"
    save_path: str = ""
    scale: float = 1.0                        # V = scale * (input - offset)
    offset: Optional[np.ndarray] = None       # centre of the input bounding box

    V: Optional[np.ndarray] = None            # (nv, 3) fixed vertices
    F: Optional[np.ndarray] = None            # (nf, 3) triangles, consistently oriented
    n_face: Optional[np.ndarray] = None       # (nf, 3) unit face normals

    # interior edges e = (u, w) between faces f1 (u -> w) and f2 (w -> u)
    e_u:  Optional[np.ndarray] = None
    e_w:  Optional[np.ndarray] = None
    e_f1: Optional[np.ndarray] = None
    e_f2: Optional[np.ndarray] = None
    face_nb: Optional[np.ndarray] = None      # (nf, 3) face across edge j, -1 on boundary

    # spheres: initial and current
    A0: Optional[np.ndarray] = None
    B0: Optional[np.ndarray] = None
    C0: Optional[np.ndarray] = None
    init_side: Optional[int] = None           # side of the initial centres (+1 / -1)
    alpha_deg: float = 0.0
    weights: dict = field(default_factory=dict)
    opt: Optional[Optimizer] = None


# ── Stage 0: load ─────────────────────────────────────────────────────────────

def _edges(F):
    """Interior edges and per-face neighbours of a mesh with k-gon faces
    ((nf, k) array; k = 3 for the triangle meshes).

    Returns (u, w, f1, f2, nb, n_flipped): f1 runs the edge as u -> w, f2 as
    w -> u when the orientation is consistent; n_flipped counts the interior
    edges both faces run the same way.
    """
    nf, k = F.shape
    half = {}
    for f in range(nf):
        for j in range(k):
            a, b = int(F[f, j]), int(F[f, (j + 1) % k])
            half.setdefault((min(a, b), max(a, b)), []).append((f, j, a, b))
    nb = -np.ones((nf, k), dtype=np.int32)
    u, w, f1, f2 = [], [], [], []
    n_flipped = n_nonmanifold = 0
    for hs in half.values():
        if len(hs) != 2:
            n_nonmanifold += len(hs) > 2
            continue
        (fa, ja, a, b), (fb, jb, c, d) = hs
        nb[fa, ja], nb[fb, jb] = fb, fa
        n_flipped += (a == c)
        u.append(a); w.append(b); f1.append(fa); f2.append(fb)
    if n_nonmanifold:
        print(f"  WARNING: {n_nonmanifold} non-manifold edge(s) treated as boundary")
    arr = lambda x: np.asarray(x, dtype=np.int32)
    return arr(u), arr(w), arr(f1), arr(f2), nb, n_flipped


def load_trimesh(name: str, experiment: str = "experiment0",
                 mesh_dir=TRIMESH_DIR, out_dir=STRI_OUT_DIR,
                 box: Optional[float] = 4.0) -> STriangleState:
    """Read <mesh_dir>/<name>.obj, normalised to fit [-box, box]^3 (None keeps
    the input vertices). Triangles, or faces of any one size k (e.g. the quads
    of a circular mesh, mesh_dir=QMESH_DIR): the energies are written for
    general faces (paper Sec. 3)."""
    V, F = read_obj(os.path.join(str(mesh_dir), name + ".obj"))
    return state_from_mesh(name, V, F, experiment, out_dir, box)


def state_from_mesh(name: str, V, F, experiment: str = "experiment0",
                    out_dir=STRI_OUT_DIR, box: Optional[float] = 4.0) -> STriangleState:
    """As load_trimesh, from vertices and faces in memory."""
    sizes = {len(f) for f in F}
    if len(sizes) != 1:
        raise ValueError(f"{name}: faces of mixed sizes {sorted(sizes)}")
    F = np.asarray(F, dtype=np.int32)

    st = STriangleState(name=name, experiment_name=experiment,
                        save_path=os.path.join(str(out_dir), name, experiment))
    V = np.asarray(V, float)
    st.offset = np.zeros(3)
    st.V = V
    if box:
        # hanan's normalize_vertices: centred, longest side = 2 box. Its offset
        # and scale are kept to write results back in the input units.
        lo, hi = V.min(axis=0), V.max(axis=0)
        st.offset = 0.5 * (lo + hi)
        st.scale = 2.0 * box / (hi - lo).max()
        st.V = normalize_vertices(V, 2.0 * box)
        assert np.allclose(st.V, st.scale * (V - st.offset))
    st.F = F
    st.e_u, st.e_w, st.e_f1, st.e_f2, st.face_nb, n_flipped = _edges(F)
    if n_flipped:
        # E_reg needs n + n' to lie in the bisector plane, which takes
        # consistently oriented normals
        raise ValueError(f"{name}: {n_flipped} interior edge(s) with inconsistent "
                         "face orientation; orient the mesh first")
    P = st.V[F]                                        # Newell: any polygon
    n = np.cross(P, np.roll(P, -1, axis=1)).sum(axis=1)
    st.n_face = n / np.linalg.norm(n, axis=1, keepdims=True)
    nb_bnd = int((st.face_nb < 0).sum())
    kind = "triangles" if F.shape[1] == 3 else f"{F.shape[1]}-gons"
    print(f"{name}: {len(V)} vertices, {len(F)} {kind}, "
          f"{len(st.e_u)} interior edges, {nb_bnd} boundary edges"
          + (f"; normalised to [-{box:g}, {box:g}]^3 (scale {st.scale:.4g})" if box else ""))
    return st


# ── Stage 1: initial spheres ──────────────────────────────────────────────────
#
# Paper (Sec. 3 ii, Sec. 5.4): the least-squares sphere of the triangle and its
# 1-ring. With rows (|p|^2, -p, 1) of all those points, x = (A, B, C)
# minimises |R x|^2 subject to x^T Q x = <B,B> - 4AC = 1 — a 5x5 generalised
# eigenproblem (Pratt's fit). The sphere need not pass through the vertices
# exactly; E_sphere does that in the optimisation.
#
# Alternative ("pencil"): a sphere psi(x) = A<x,x> - <B,x> + C = 0 through the three vertices of f is
# x = (A, B, C) in the 2D null space N of the three rows (|p|^2, -p, 1). Among
# them the fit to the extra points q minimises |M_q N y|^2 subject to the
# normalisation x^T Q x = <B,B> - 4AC = 1 — a 2x2 generalised eigenproblem.
# Near the sphere the normalised algebraic residual is the signed distance
# (psi = A (rho - r)(rho + r) ~ 2 A r (rho - r) = rho - r), so this is close
# to the geometric least-squares fit.

_Q = np.zeros((5, 5))
_Q[1:4, 1:4] = np.eye(3)
_Q[0, 4] = _Q[4, 0] = -2.0


def _rows(P):
    P = np.atleast_2d(P)
    return np.column_stack([np.einsum("ij,ij->i", P, P), -P, np.ones(len(P))])


def _least_squares_sphere(P):
    """Normalised (A, B, C) minimising sum psi(p)^2 over the points P."""
    R = _rows(P)
    M = R.T @ R
    lam, X = eig(M, _Q)
    best, best_val = None, np.inf
    for k in range(5):
        x = np.real(X[:, k])
        q = x @ _Q @ x
        if q <= 1e-14 or not np.isfinite(lam[k]):
            continue
        val = (x @ M @ x) / q
        if val < best_val:
            best, best_val = x / np.sqrt(q), val
    if best is None:
        return None
    if best[0] < 0:
        best = -best                                   # A >= 0: positive radius
    return best[0], best[1:4], best[4]


def _sphere_in_pencil(tri, extra):
    """(A, B, C), normalised, through the 3 points of `tri`, fitted to `extra`."""
    N = np.linalg.svd(_rows(tri))[2][3:].T            # (5, 2) null space
    Qn = N.T @ _Q @ N
    if len(extra) == 0:
        # no neighbour: the smallest sphere of the pencil (centre in the plane)
        M = np.eye(2)
    else:
        R = _rows(extra) @ N
        M = R.T @ R
    lam, Y = eig(M, Qn)
    best, best_val = None, np.inf
    for k in range(2):
        y = np.real(Y[:, k])
        q = y @ Qn @ y
        if q <= 1e-14 or not np.isfinite(lam[k]):
            continue
        val = (y @ M @ y) / q
        if val < best_val:
            best, best_val = y / np.sqrt(q), val
    if best is None:
        return None
    x = N @ best
    if x[0] < 0:
        x = -x                                         # A >= 0: positive radius
    return x[0], x[1:4], x[4]


def centre_side(A, B, points, normals):
    """Per face: +1 if the sphere centre lies on the side the face normal
    points to, -1 on the other, 0 for a plane.

    The spheres through a triangle have centres c = m + t n (m circumcentre),
    and for a point p of the face plane t = <B - 2A p, n> / (2A), so
    sign(t) = sign(A <B - 2A p, n>) — finite also for A = 0.
    """
    B = np.asarray(B, float).reshape(-1, 3)
    Bn = np.einsum("ij,ij->i", B, normals)
    pn = np.einsum("ij,ij->i", points, normals)
    return np.sign(A * Bn - 2.0 * A * A * pn)


def _ends_of_pencil(tri, n):
    """The two spheres of the pencil through `tri` where the centre changes
    side: the smallest one (centre at the circumcentre, t = 0) and the face
    plane (t = inf), both normalised."""
    a, b, c = tri
    u, v = b - a, c - a
    w = np.cross(u, v)
    m = a + (np.cross(w, u) * (v @ v) + np.cross(v, w) * (u @ u)) / (2.0 * (w @ w))
    R = np.linalg.norm(a - m)
    smallest = np.array([1.0 / (2.0 * R), *(m / R), 0.0])
    smallest[4] = (smallest[1:4] @ smallest[1:4] - 1.0) / (4.0 * smallest[0])
    plane = np.array([0.0, *n, n @ a])                 # <n, x> = <n, a>
    return smallest, plane


# ── discrete central spheres of a circular quad mesh (paper Sec. 6.1) ────────
#
# A normalised sphere x = (A, B, C), <B,B> - 4AC = 1, A > 0, is the paper's
# standard lift s^ = (2c, c^2 - r^2 - 1, c^2 - r^2 + 1) divided by 2r: in
# pentaspherical coordinates (B, C - A, C + A) it is a unit vector for the
# Minkowski product <<x, y>> = <B, B'> - 2 (A C' + A' C) (Eq. 5). The bisector
# of Lemma 6.1, eps r_k s^_i + r_i s^_k, is then eps x_i + x_k up to scale, and
# eps = sign <<x_i, x_k>> picks the acute angle.

def _mink(x, y):
    """<<x, y>> of spheres x = (A, B1, B2, B3, C)."""
    return x[1:4] @ y[1:4] - 2.0 * (x[0] * y[4] + y[0] * x[4])


def _bisector(x, y):
    """The sphere bisecting the acute angle of x and y (Lemma 6.1), normalised."""
    eps = 1.0 if _mink(x, y) >= 0.0 else -1.0
    z = eps * x + y
    z = z / np.sqrt(_mink(z, z))
    return -z if z[0] < 0 else z


def _central_sphere(state, f):
    """Discrete central sphere of the quad f (paper Sec. 6.1), or None.

    s_i: the sphere through the circumcircles of f and of its neighbour f_i
    across edge i (least squares through their 6 vertices; exact for a
    circular mesh). s_ik bisects s_i, s_k (opposite edges 0, 2), s_jl bisects
    s_j, s_l (edges 1, 3): the principal curvature spheres of f. The central
    sphere bisects their acute angle. All of them contain the circumcircle of
    f, so it passes through the vertices of f. Where a neighbour is missing
    (boundary), the sphere of the other edge of the pair stands in; where both
    are missing, the other pair alone gives the sphere.
    """
    V, F = state.V, state.F
    edge = []
    for g in state.face_nb[f]:
        if g < 0:
            edge.append(None)
            continue
        s = _least_squares_sphere(V[np.unique(np.concatenate([F[f], F[g]]))])
        edge.append(None if s is None else np.array([s[0], *s[1], s[2]]))

    def pair(a, b):
        if a is not None and b is not None:
            return _bisector(a, b)
        return a if a is not None else b

    s_ik, s_jl = pair(edge[0], edge[2]), pair(edge[1], edge[3])
    return pair(s_ik, s_jl)


def _face_circle(P, n):
    """Least-squares circle of the face corners P: (centre m, radius rho).
    Exact for a triangle or a circular face. n orients nothing here; the
    circle lies in the least-squares plane of P."""
    c0 = P.mean(axis=0)
    _, _, Vt = np.linalg.svd(P - c0)
    u, v = Vt[0], Vt[1]
    x, y = (P - c0) @ u, (P - c0) @ v
    # Kasa fit: x^2 + y^2 + D x + E y + F = 0
    M = np.column_stack([x, y, np.ones_like(x)])
    D, E, Fc = np.linalg.lstsq(M, -(x * x + y * y), rcond=None)[0]
    cx, cy = -D / 2.0, -E / 2.0
    return c0 + cx * u + cy * v, np.sqrt(max(cx * cx + cy * cy - Fc, 0.0))


def _equal_radius_spheres(state, R, side):
    """For every face the sphere of radius R through its circle, centre on the
    side `side` (+1: where the face normal points): c = m + side t n,
    t = sqrt(R^2 - rho^2). Faces with rho > R get t = 0 (radius rho)."""
    nf = len(state.F)
    centres, radii, n_small = np.zeros((nf, 3)), np.zeros(nf), 0
    for f in range(nf):
        m, rho = _face_circle(state.V[state.F[f]], state.n_face[f])
        t = np.sqrt(max(R * R - rho * rho, 0.0))
        n_small += rho > R
        centres[f] = m + side * t * state.n_face[f]
        radii[f] = max(R, rho)
    return centres, radii, n_small


def init_spheres(state: STriangleState, ring: str = "vertex", fit: str = "paper",
                 side=None, radius=None) -> None:
    """One sphere per face, fitted to the triangle and its neighbourhood:

    ring="vertex"  the 1-ring: the vertices of every face sharing a vertex
                   with f (paper Sec. 5.4, "the triangle plus its 1-ring")
    ring="edge"    the vertices of the faces sharing an edge with f (paper
                   Sec. 3, option ii)

    fit="paper"    the least-squares sphere of the triangle's vertices and
                   those points (paper Sec. 3 ii / 5.4); it need not pass
                   through the vertices exactly
    fit="central"  the discrete central sphere of a circular quad mesh (paper
                   Sec. 6.1, Lemma 6.1): the sphere bisecting the two discrete
                   principal curvature spheres; `ring` is not used
    fit="radius"   spheres of ONE radius for all faces (not in the paper): through
                   the circle of each face (least-squares circle of its
                   corners), radius `radius` (normalised units; default the
                   median radius of the central spheres for a quad mesh, of
                   the "paper" fit otherwise), every centre on the side
                   `side` (+1, the default: where the face normals point; -1)
    fit="pencil"   a sphere exactly through the three vertices, the member of
                   that pencil fitting the ring best (not in the paper); with

        side=+1 / -1 / "auto"   every centre on one side of the mesh (the
                   normal side, the other, or the side most fits are on): when
                   the best fit is on the wrong side, the best sphere on the
                   right side is an end of that half-line of the pencil — the
                   smallest sphere (t = 0) or the face plane (t = inf). The
                   fit error, a ratio of two quadratics on the projective line
                   of centres c = m + t n, has one minimum and one maximum.
        side=None  the best fit of each face
    """
    if ring not in ("vertex", "edge"):
        raise ValueError(f"ring must be 'vertex' or 'edge', not {ring!r}")
    if fit == "radius":
        if side not in (None, 1, -1):
            raise ValueError("fit='radius' takes side=+1 or -1")
        if radius is None:
            init_spheres(state, ring=ring, fit="central" if state.F.shape[1] == 4 else "paper")
            _, r0, plane = center_radius_from_implicit(state.A0, state.B0, state.C0)
            radius = float(np.median(np.abs(r0[~plane])))
        s = 1 if side is None else side
        c, r, n_small = _equal_radius_spheres(state, radius, s)
        state.A0, state.B0, state.C0 = implicit_sphere_from_center_radius(c, r)
        state.init_side = s
        print(f"  equal radius {radius:.4g} (normalised units), centres on the "
              f"{'normal' if s > 0 else 'opposite'} side"
              + (f"; {n_small} face(s) with a larger circle keep radius = circle radius"
                 if n_small else ""))
        return
    if fit not in ("paper", "central", "pencil"):
        raise ValueError(f"fit must be 'paper', 'central', 'radius' or 'pencil', not {fit!r}")
    if fit == "central" and state.F.shape[1] != 4:
        raise ValueError("fit='central' needs a quad mesh (paper Sec. 6.1)")
    if side not in (None, "auto", 1, -1):
        raise ValueError(f"side must be +1, -1, 'auto' or None, not {side!r}")
    if side is not None and fit != "pencil":
        raise ValueError("side applies to fit='pencil' only")
    if fit == "pencil" and state.F.shape[1] != 3:
        raise ValueError("fit='pencil' needs triangles (a sphere through 3 points)")
    V, F = state.V, state.F
    nf = len(F)
    A = np.zeros(nf); B = np.zeros((nf, 3)); C = np.zeros(nf)
    if ring == "vertex":
        vf = [[] for _ in range(len(V))]
        for f in range(nf):
            for v in F[f]:
                vf[v].append(f)
    failed = 0
    extras = []
    for f in range(nf):
        if ring == "vertex":
            near = {g for v in F[f] for g in vf[v]} - {f}
        else:
            near = {g for g in state.face_nb[f] if g >= 0}
        extra = sorted({v for g in near for v in F[g]} - set(F[f].tolist()))
        extras.append(extra)
        if fit == "central":
            x = _central_sphere(state, f)
            s = None if x is None else (x[0], x[1:4], x[4])
            if s is None:
                s = _least_squares_sphere(V[list(F[f]) + extra])
        elif fit == "paper":
            s = _least_squares_sphere(V[list(F[f]) + extra])
        else:
            s = _sphere_in_pencil(V[F[f]], V[extra])
        if s is None:
            failed += 1
            s = _sphere_in_pencil(V[F[f]], V[[]])
        A[f], B[f], C[f] = s
    if failed:
        print(f"  {failed} face(s) fell back to the smallest sphere through the vertices")

    if side is not None:
        bary = V[F].mean(axis=1)
        sg = centre_side(A, B, bary, state.n_face)
        if side == "auto":
            side = 1 if (sg > 0).sum() >= (sg < 0).sum() else -1
        wrong = np.flatnonzero(sg == -side)
        n_small = n_plane = 0
        for f in wrong:
            ends = _ends_of_pencil(V[F[f]], state.n_face[f])
            err = [np.sum((_rows(V[extras[f]]) @ x) ** 2) for x in ends]
            k = int(np.argmin(err))
            A[f], B[f], C[f] = ends[k][0], ends[k][1:4], ends[k][4]
            n_small += k == 0
            n_plane += k == 1
        print(f"  centres on the {'normal' if side > 0 else 'opposite'} side: "
              f"{nf - len(wrong)} fits already there; of the other {len(wrong)}, "
              f"{n_plane} set to the face plane, {n_small} to the smallest sphere")
    state.init_side = side
    state.A0, state.B0, state.C0 = A, B, C


def spheres(state: STriangleState):
    """Current (A, B, C): optimised if available, else the initial ones."""
    if state.opt is not None:
        return spheres_from(state.opt)
    return state.A0, state.B0, state.C0


# ── diagnostics ───────────────────────────────────────────────────────────────

def intersection_angles(state: STriangleState, A=None, B=None, C=None):
    """Per interior edge: the angle (deg, in [0, 90]) at which the two spheres
    meet, nan where they do not intersect in a real circle.

    |cos phi| = |<B,B'> - 2(A'C + AC')| / sqrt(u u'), u = <B,B> - 4AC, so the
    value is correct even while E_unit is not exactly satisfied.
    """
    if A is None:
        A, B, C = spheres(state)
    f, g = state.e_f1, state.e_f2
    p = np.einsum("ij,ij->i", B[f], B[g]) - 2.0 * (A[g] * C[f] + A[f] * C[g])
    u = np.einsum("ij,ij->i", B, B) - 4.0 * A * C
    c = np.abs(p) / np.sqrt(np.maximum(u[f] * u[g], 1e-300))
    ang = np.full(len(c), np.nan)
    ok = c <= 1.0
    ang[ok] = np.degrees(np.arccos(c[ok]))
    return ang


def sphere_fit_error(state: STriangleState, A=None, B=None, C=None):
    """Per face: max over its vertices of | |v - c| - r |."""
    if A is None:
        A, B, C = spheres(state)
    c, r, plane = center_radius_from_implicit(A, B, C)
    d = np.abs(np.linalg.norm(state.V[state.F] - c[:, None], axis=2) - np.abs(r)[:, None])
    if plane.any():
        # plane: distance |<B, v> - C| with |B| = 1
        P = state.V[state.F[plane]]
        d[plane] = np.abs(np.einsum("fkj,fj->fk", P, B[plane]) - C[plane][:, None])
    return d.max(axis=1)


def report(state: STriangleState, label: str = "", A=None, B=None, C=None) -> None:
    if A is None:
        A, B, C = spheres(state)
    ang = intersection_angles(state, A, B, C)
    err = sphere_fit_error(state, A, B, C)
    ok = np.isfinite(ang)
    _, r, plane = center_radius_from_implicit(A, B, C)
    print(f"{label}intersection angle: mean {np.mean(ang[ok]):.2f}°, "
          f"median {np.median(ang[ok]):.2f}°, max {np.max(ang[ok]):.2f}° "
          f"({(~ok).sum()} of {len(ang)} edges without a real circle)")
    sg = centre_side(A, B, state.V[state.F].mean(axis=1), state.n_face)
    print(f"{' ' * len(label)}vertex off sphere: median {np.median(err):.2e}, "
          f"max {err.max():.2e};  radius median {np.median(np.abs(r[~plane])):.3g}, "
          f"{plane.sum()} plane(s);  centres: {(sg > 0).sum()} on the normal side, "
          f"{(sg < 0).sum()} on the other")


# ── Stage 2: optimisation ─────────────────────────────────────────────────────

def setup_optimizer(state: STriangleState,
                    w_sphere: float = 1.0,
                    w_unit: float = 100.0,
                    w_angle: float = 0.01,
                    w_reg: float = 0.0,
                    alpha_deg: float = 0.0,
                    angle_mode: str = "squared",
                    adaptive_mu: bool = False) -> Optimizer:
    """Paper Eq. (6) without E_supp / E_dual, vertices fixed — the angle
    minimising STriangle mesh of Sec. 5.4.

    E_sphere  SphereFit with the vertices held: every sphere through its
              face's three vertices
    E_unit    SphereUnit: <B,B> - 4AC = 1
    E_angle   SphereAngle: neighbouring spheres meet at alpha (0 = tangent);
              angle_mode "squared" is the paper's Eq. (9), p^2 - cos^2(alpha),
              which also accepts pi - alpha; "oriented" (not in the paper) is
              p - cos(alpha)

    adaptive_mu: hanan's gain-ratio adaptive LM damping (recommended there);
    False keeps the fixed damping of the Moebius post-optimisation.
    E_reg     SphereReg: intersection planes close to the bisector planes.
              Off by default (w_reg = 0): the paper adds it with the support
              structure (Sec. 4.1, beside E_supp); Sec. 5.4 and Fig. 28 (left,
              "just angle minimization") use the angle alone. Table 1's
              lambda_reg = 3.5 is w_reg = 12.25.
    """
    if state.A0 is None:
        raise RuntimeError("Initialise the spheres first (init_spheres).")
    state.alpha_deg = alpha_deg
    state.weights = dict(sphere=w_sphere, unit=w_unit, angle=w_angle, reg=w_reg)

    opt = Optimizer()
    opt.add_variable("A", np.asarray(state.A0, float).copy())
    opt.add_variable("B", np.asarray(state.B0, float).ravel().copy())
    opt.add_variable("C", np.asarray(state.C0, float).copy())

    f1, f2 = state.e_f1, state.e_f2
    n_e = state.n_face[f1] + state.n_face[f2]
    d_e = state.V[state.e_u] - state.V[state.e_w]

    opt.add_objective_term(SphereFit(),   (state.F, state.V),    w=w_sphere, ce=True)
    opt.add_objective_term(SphereUnit(),  (),                    w=w_unit,   ce=True)
    if angle_mode not in ("squared", "oriented"):
        raise ValueError(f"angle_mode must be 'squared' or 'oriented', not {angle_mode!r}")
    opt.add_objective_term(SphereAngle(), (f1, f2, np.radians(alpha_deg),
                                           angle_mode == "oriented"),
                           w=w_angle, ce=True)
    if w_reg:
        opt.add_objective_term(SphereReg(), (f1, f2, n_e, d_e), w=w_reg, ce=True)
    opt.initialize_optimizer(verbose=True, adaptive_mu=adaptive_mu)
    state.opt = opt
    return opt


def run_optimizer(state: STriangleState, max_iter: int = 60) -> None:
    state.opt.optimize(max_iter=state.opt.it + max_iter)
    print(state.opt.get_report())


# ── Stage 3: save ─────────────────────────────────────────────────────────────

def unscaled_spheres(state: STriangleState, A=None, B=None, C=None):
    """(A, B, C) in the input units.

    With y = s (x - t) (s = state.scale, t = state.offset), the sphere
    A|y|^2 - <B,y> + C = 0 divided by s is A'|x|^2 - <B',x> + C' = 0 with

        A' = A s,   B' = B + 2 A' t,   C' = A'|t|^2 + <B,t> + C/s,

    and <B',B'> - 4A'C' = <B,B> - 4AC, so the normalisation is kept.
    """
    if A is None:
        A, B, C = spheres(state)
    s, t = state.scale, state.offset
    A1 = A * s
    return A1, B + 2.0 * A1[:, None] * t, A1 * (t @ t) + B @ t + C / s


def scaled_spheres(state: STriangleState, A, B, C):
    """Inverse of unscaled_spheres: (A, B, C) given in the input units, in the
    normalised coordinates y = s (x - t) of the state."""
    s, t = state.scale, state.offset
    A = np.asarray(A, float); B = np.asarray(B, float).reshape(-1, 3)
    C = np.asarray(C, float)
    B0 = B - 2.0 * A[:, None] * t
    return A / s, B0, s * (C - A * (t @ t) - B0 @ t)


def moebius_inversion(X, centre, radius):
    """Points under the inversion x -> o + rho^2 (x - o) / |x - o|^2."""
    D = np.asarray(X, float) - centre
    return centre + radius ** 2 * D / np.einsum("ij,ij->i", D, D)[:, None]


def invert_spheres(A, B, C, centre, radius):
    """Spheres (A, B, C), normalised, under the same inversion, normalised.

    Substituting x = o + rho^2 u / |u|^2 (u = y - o) into
    A|x|^2 - <B,x> + C = 0 and multiplying by |u|^2 gives, in u,

        A'' = psi(o),   B'' = -rho^2 (2A o - B),   C'' = A rho^4,

    with <B'',B''> - 4A''C'' = rho^4 (<B,B> - 4AC); shifted back to y and
    divided by rho^2 the normalisation is kept. A sphere through o becomes a
    plane (A' = 0).
    """
    A = np.asarray(A, float); B = np.asarray(B, float).reshape(-1, 3)
    C = np.asarray(C, float); o = np.asarray(centre, float); rho2 = radius ** 2
    psi_o = A * (o @ o) - B @ o + C
    A2 = psi_o
    B2 = -rho2 * (2.0 * A[:, None] * o - B)
    C2 = A * rho2 ** 2
    A1, B1, C1 = A2, B2 + 2.0 * A2[:, None] * o, A2 * (o @ o) + B2 @ o + C2
    A1, B1, C1 = A1 / rho2, B1 / rho2, C1 / rho2
    sgn = np.where(A1 < 0, -1.0, 1.0)                  # A >= 0: positive radius
    return sgn * A1, sgn[:, None] * B1, sgn * C1


def export_results(state: STriangleState, panel_method: str = "bisector",
                   target_triangles: int = 30, mesh: bool = True) -> None:
    """export_sphere_mesh of the state's mesh and current spheres, in the input
    units, to state.save_path."""
    V = state.V / state.scale + state.offset
    export_sphere_mesh(state.save_path, V, state.F, *unscaled_spheres(state),
                       panel_method=panel_method, target_triangles=target_triangles,
                       mesh=mesh, face_nb=state.face_nb, name=state.name)


def export_sphere_mesh(path, V, F, A, B, C, panel_method: str = "bisector",
                       target_triangles: int = 30, mesh: bool = True,
                       face_nb=None, name: str = "") -> None:
    """Write a sphere mesh (mesh V, F and one sphere (A, B, C) per face) to path:

    sphere_panels.obj       the spherical panels (one triangle mesh)
    panel_boundaries.obj    their boundary curves, merged with merge_curves
    spheres.dat             rows "s cx cy cz r" (one per face, in face order),
                            then rows "s_adj i j ..." in the same order: the
                            indices (from 0) of the spheres of the faces
                            sharing an edge with it; a plane is written as
                            "s nan nan nan inf"
    mesh.obj                the mesh the spheres belong to (if mesh)
    """
    from moebius.glyphs import panels_from_spheres
    F = np.asarray(F, dtype=np.int32)
    if face_nb is None:
        face_nb = _edges(F)[4]
    centres, radii, _ = center_radius_from_implicit(A, B, C)
    radii = np.abs(radii)
    pV, pF, curves = panels_from_spheres(V, F, A, B, C, method=panel_method,
                                         target_triangles=target_triangles,
                                         return_boundaries=True)
    os.makedirs(path, exist_ok=True)
    out = lambda f: os.path.join(path, f)
    write_obj(out("sphere_panels.obj"), pV, pF)
    write_curves_obj(out("panel_boundaries.obj"), *merge_curves(curves))
    with open(out("spheres.dat"), "w") as fh:
        for c, r in zip(centres, radii):
            fh.write(f"s {c[0]:.12g} {c[1]:.12g} {c[2]:.12g} {r:.12g}\n")
        for row in face_nb:
            fh.write("s_adj " + " ".join(str(int(g)) for g in row if g >= 0) + "\n")
    if mesh:
        write_obj(out("mesh.obj"), V, F)
    print(f"{name}: {len(F)} spheres, {len(pF)} panel triangles, "
          f"{len(curves)} boundary curves -> {path}")


def write_curves_obj(path, V, E) -> None:
    """Curve network as an OBJ of points and 2-point lines ("l i j")."""
    with open(path, "w") as fh:
        for v in V:
            fh.write(f"v {v[0]} {v[1]} {v[2]}\n")
        for i, j in E:
            fh.write(f"l {i + 1} {j + 1}\n")


def save_results(state: STriangleState, target_triangles: int = 60) -> None:
    """Write mesh, sphere coefficients and centres, panels (corners, circles
    and bisector) with their merged boundary curves, and the state, all in
    the input units."""
    from moebius.glyphs import panels_from_spheres
    os.makedirs(state.save_path, exist_ok=True)
    out = lambda f: os.path.join(state.save_path, f)

    V = state.V / state.scale + state.offset
    write_obj(out("trimesh.obj"), V, state.F)
    A, B, C = unscaled_spheres(state)
    c, _, plane = center_radius_from_implicit(A, B, C)
    np.savetxt(out("spheres_ABC.txt"), np.column_stack([A, B, C]),
               header="A B1 B2 B3 C  (A x^2 - <B, x> + C = 0, one row per face)")
    write_obj(out("sphere_centers.obj"), c[~plane], [])
    for method, suffix in (("corners", ""), ("circles", "_circles"),
                           ("bisector", "_bisector")):
        pV, pF, curves = panels_from_spheres(V, state.F, A, B, C, method=method,
                                             target_triangles=target_triangles,
                                             return_boundaries=True)
        write_obj(out(f"sphere_panels{suffix}.obj"), pV, pF)
        write_curves_obj(out(f"sphere_panel_boundaries{suffix}.obj"),
                         *merge_curves(curves))

    # the optimiser holds term objects and thread pools: store its result instead
    opt, state.opt = state.opt, None
    try:
        with open(out("state.pickle"), "wb") as fh:
            pickle.dump({"state": state,
                         "ABC": None if opt is None else spheres_from(opt)}, fh)
    finally:
        state.opt = opt
    print(f"Results saved to {state.save_path}")


def spheres_from(opt: Optimizer):
    A, B, C = opt.unpack("A", "B", "C")
    return A, B.reshape(-1, 3), C
