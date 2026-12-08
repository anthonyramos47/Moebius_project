"""
Hexagonal sphere meshes (SHex-meshes) — Kilian et al. 2023, "Meshes with
Spherical Faces" (ACM TOG 42(6), 184), Sec. 7.

A fixed triangle mesh M = (V, E, F) of the surface carries one sphere s_i per
vertex, tangent to the surface at v_i: centre c_i = v_i + lam_i n_i, radius
|lam_i|. The SHex-mesh is dual to M: the face of vertex i is a spherical
hexagon on s_i, the edge across (i, j) an arc of the circle s_i ∩ s_j, and the
vertex of triangle ijk the common point of s_i, s_j, s_k. The centres form a
triangle mesh with the combinatorics of M, so the sphere mesh has a support
structure: the planes of the intersection circles, and at each hex vertex the
node axis, orthogonal to c_i c_j c_k.

Stage overview
--------------
0. load_hsmesh       read data/trimeshes/<name>.obj, normalise to [-box, box]^3,
                     vertex normals, principal curvatures (igl), rings
1. choose_side       the side where most of the smallest principal curvature
                     radii point (flip in the GUI)
   targets           rho_i, the signed radius of the target curvature sphere
   init_spheres      equal small spheres on that side
2. setup_optimizer   E_cs, E_ortho (slack form of the inequality), E_fair
   run_optimizer     (hanan's Laplacian fairness on the centres) and the
                     normal-line coupling c_i = v_i + lam_i n_i
3. hex_panels        the spherical hexagons, cut at the mesh boundary
4. export_hsmesh     OBJ files and spheres.dat, in the input units
   export_frame      one frame of the growth animation

Targets (Sec. 7, completed by the authors)
------------------------------------------
Signed principal radii along n: r_a = -1/kappa_a (igl's kappa is positive on a
sphere with outward normals). Only radii on the chosen side count, and a
radius above r_flat counts as flat.

Only visually convex hexagons (the paper's bow-tie variant is not used): rho
is the smaller curvature radius if K > 0, the one on the chosen side if
K < 0. The spheres start equal, at init_factor x the smallest principal radius
of the mesh, and grow towards it. Where no target exists (flat, or no
curvature centre on the chosen side) rho is the smallest target radius of the
other vertices.
"""

from __future__ import annotations

import contextlib
import io
import os
from dataclasses import dataclass
from typing import Optional

import igl
import numpy as np

from hanan.geometry.construction import merge_curves, normalize_vertices
from hanan.geometry.io import read_obj, write_obj
from hanan.optimization import Optimizer

from moebius.energies import CurvatureSphere, NormalLine, Ortho
from moebius.glyphs import spherical_panel_from_loop
from moebius.pipeline import DATA_DIR, SCRIPTS_OUT_DIR

TRIMESH_DIR = DATA_DIR / "trimeshes"
HSMESH_DIR = SCRIPTS_OUT_DIR / "sh_meshes"
ANIMATION_DIR = HSMESH_DIR / "animation"


@dataclass
class HSState:
    name: str = ""
    V: np.ndarray = None            # normalised vertices
    F: np.ndarray = None            # (nt, 3) triangles
    N: np.ndarray = None            # unit vertex normals
    scale: float = 1.0              # V = scale (V_in - offset)
    offset: np.ndarray = None
    k1: np.ndarray = None           # principal curvatures (igl sign)
    k2: np.ndarray = None
    boundary: np.ndarray = None     # bool per vertex
    adj: list = None                # vertex adjacency
    rings: list = None              # per vertex (triangles in order, closed?)
    n_v: np.ndarray = None          # per triangle normalised n_i + n_j + n_k
    side: int = 1
    rho: np.ndarray = None          # signed target radii
    n_fallback: int = 0             # vertices without a target of their own
    lam0: np.ndarray = None         # initial signed radii
    lam: np.ndarray = None          # current signed radii
    opt: Optional[Optimizer] = None
    ortho: Optional[Ortho] = None


# ── Stage 0: load ────────────────────────────────────────────────────────────

def _rings(F, nv):
    """Per vertex its triangles in rotation order and whether the fan closes.

    For a triangle (i, a, b) (a after i, b before i), the next one around i
    is the triangle whose vertex after i is b. A boundary fan starts at the
    triangle whose 'after' vertex is no other triangle's 'before' vertex.
    """
    fan = [[] for _ in range(nv)]
    for t, tri in enumerate(F):
        for p in range(3):
            fan[tri[p]].append((t, int(tri[(p + 1) % 3]), int(tri[(p + 2) % 3])))
    rings = []
    for i in range(nv):
        by_after = {x[1]: x for x in fan[i]}
        befores = {b for _, _, b in fan[i]}
        starts = [x for x in fan[i] if x[1] not in befores]
        closed = not starts
        cur = fan[i][0] if closed else starts[0]
        order = []
        while cur is not None and len(order) <= len(fan[i]):
            order.append(cur)
            cur = by_after.get(cur[2])
            if cur == order[0]:
                break
        ok = len(order) == len(fan[i]) and len(starts) <= 1
        rings.append((order, closed, ok))
    return rings


def load_hsmesh(name: str, mesh_dir=TRIMESH_DIR, box: float = 4.0) -> HSState:
    """Read <mesh_dir>/<name>.obj (triangles), normalised into [-box, box]^3
    with hanan's normalize_vertices; normals, curvatures and rings."""
    V_in, F_list = read_obj(os.path.join(str(mesh_dir), name + ".obj"))
    V_in = np.asarray(V_in, float)
    F = np.asarray(F_list, dtype=np.int64)
    if F.ndim != 2 or F.shape[1] != 3:
        raise ValueError(f"{name}: an SHex-mesh needs a triangle mesh")
    lo, hi = V_in.min(axis=0), V_in.max(axis=0)
    st = HSState(name=name, F=F)
    st.V = normalize_vertices(V_in, 2.0 * box)
    st.scale = 2.0 * box / np.max(hi - lo)
    st.offset = 0.5 * (lo + hi)

    st.N = igl.per_vertex_normals(st.V, F)
    _, _, st.k1, st.k2 = igl.principal_curvature(st.V, F)[:4]
    E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    e, cnt = np.unique(E, axis=0, return_counts=True)
    st.boundary = np.zeros(len(st.V), dtype=bool)
    st.boundary[e[cnt == 1].ravel()] = True
    st.adj = igl.adjacency_list(F)
    st.rings = _rings(F, len(st.V))
    nv = st.N[F].sum(axis=1)
    st.n_v = nv / np.linalg.norm(nv, axis=1, keepdims=True)
    K = st.k1 * st.k2
    print(f"{name}: {len(st.V)} vertices ({st.boundary.sum()} on the boundary), "
          f"{len(F)} triangles; K > 0 at {(K > 0).sum()}, K < 0 at {(K < 0).sum()}; "
          f"normalised to [-{box:g}, {box:g}]^3 (scale {st.scale:.4g})")
    return st


# ── Stage 1: side, targets, initial spheres ──────────────────────────────────

def principal_radii(st: HSState):
    """Signed principal radii along n (centre v + r n), inf where kappa = 0."""
    with np.errstate(divide="ignore"):
        return -1.0 / st.k1, -1.0 / st.k2


def choose_side(st: HSState) -> int:
    """The side where most of the smallest principal curvature radii point."""
    r1, r2 = principal_radii(st)
    rmin = np.where(np.abs(r1) < np.abs(r2), r1, r2)
    return 1 if (rmin > 0).sum() >= (rmin < 0).sum() else -1


def _bbox_diag(st):
    return float(np.linalg.norm(np.ptp(st.V, axis=0)))


def targets(st: HSState, side: int, r_flat: float = None):
    """Signed target radii rho (see the module docstring); also sets st.rho,
    st.n_fallback."""
    if r_flat is None:
        r_flat = _bbox_diag(st)
    r1, r2 = principal_radii(st)
    R = np.column_stack([r1, r2])
    on = (side * R > 0) & (np.abs(R) <= r_flat)
    pick = np.argmin(np.where(on, np.abs(R), np.inf), axis=1)
    rho = R[np.arange(len(R)), pick]
    valid = on.any(axis=1)
    if not valid.any():
        raise ValueError("no vertex has a curvature centre on this side: flip the side")
    rho[~valid] = side * np.min(np.abs(rho[valid]))   # flat / wrong side
    st.side, st.rho = side, rho
    st.n_fallback = int((~valid).sum())
    return rho


def init_spheres(st: HSState, side: int = None, init_factor: float = 0.01,
                 r_flat: float = None) -> None:
    """Targets and initial radii st.lam0 (= st.lam)."""
    if side is None:
        side = choose_side(st)
    rho = targets(st, side, r_flat)
    r1, r2 = principal_radii(st)
    r_min = np.nanmin(np.minimum(np.abs(r1), np.abs(r2)))
    lam0 = np.full(len(st.V), side * init_factor * r_min)
    st.lam0, st.lam = lam0, lam0.copy()
    st.opt = st.ortho = None
    print(f"side {side:+d}: |rho| median {np.median(np.abs(rho)):.3g} "
          f"(range {np.abs(rho).min():.3g} - {np.abs(rho).max():.3g}), "
          f"{st.n_fallback} vertices with the fallback target; |lam0| median "
          f"{np.median(np.abs(lam0)):.3g}")


def centres(st: HSState, lam=None):
    lam = st.lam if lam is None else lam
    return st.V + lam[:, None] * st.N


# ── Stage 2: optimisation ────────────────────────────────────────────────────

def setup_optimizer(st: HSState, w_cs: float = 1e-4, w_ortho: float = 1.0,
                    w_fair: float = 0.1, w_line: float = 100.0,
                    delta_deg: float = 10.0, fair_damp: float = 1.0,
                    fair_damp_iters: int = 10 ** 9, adaptive_mu: bool = True,
                    step_scale: float = 1.0) -> Optimizer:
    """Optimiser from the current radii st.lam.

    step_scale < 1 moves X by step_scale * dx per iteration (the LM step is
    still computed and accepted as usual), so the spheres grow slowly, e.g.
    for an animation: on the catenoid 0.03 takes ~200 iterations to grow.

    E_ortho: <n_c, n_v> - cos(delta) - mu^2 per triangle (Ortho).
    E_fair : hanan's LaplacianFairness on the centres, interior vertices;
             its weight is multiplied by fair_damp every iteration and set
             to 0 after fair_damp_iters (hanan's set_fairness uses 0.9, 10;
             1.0 keeps it constant).
    The normal-line term ties the centres to c = v + lam n.
    """
    c = centres(st)
    opt = Optimizer()
    opt.add_variable("c", c.ravel().copy())
    opt.add_variable("lam", st.lam.copy())
    ci, cj, ck = c[st.F[:, 0]], c[st.F[:, 1]], c[st.F[:, 2]]
    n_c = np.cross(cj - ci, ck - ci)
    n_c /= np.maximum(np.linalg.norm(n_c, axis=1, keepdims=True), 1e-300)
    slack = np.einsum("ij,ij->i", n_c, st.n_v) - np.cos(np.radians(delta_deg))
    opt.add_variable("mu", np.sqrt(np.maximum(slack, 0.0)))

    opt.add_objective_term(NormalLine(), (st.V, st.N), w=w_line, ce=True)
    opt.add_objective_term(CurvatureSphere(), (st.rho,), w=w_cs, ce=True)
    st.ortho = Ortho()
    opt.add_objective_term(st.ortho, (st.F, st.n_v, np.radians(delta_deg)), w=w_ortho, ce=True)
    if w_fair:
        inner = np.flatnonzero(~st.boundary)
        opt.set_lap_smooth("c", inner, [list(st.adj[i]) for i in inner], 3,
                           damp_factor=fair_damp, damp_iteration=int(fair_damp_iters),
                           w=w_fair, ce=True)
    opt.initialize_optimizer(verbose=False, adaptive_mu=adaptive_mu)
    if step_scale != 1.0:
        take_step = opt._take_step
        opt._take_step = lambda dx: take_step(step_scale * dx)
    st.opt = opt
    return opt


def run_optimizer(st: HSState, max_iter: int = 100, tol: float = 1e-14) -> None:
    """hanan stops when the energy changes by less than tol (absolute); E_cs
    has a tiny weight, so the default 1e-8 would stop it early."""
    st.opt.optimize(max_iter=st.opt.it + max_iter, tol=tol)
    st.lam = np.asarray(st.opt.unpack("lam"), float).ravel().copy()


def node_axis_angles(st: HSState, lam=None):
    """Angle (deg) between the normal of c_i c_j c_k (the node axis) and n_v."""
    c = centres(st, lam)
    ci, cj, ck = c[st.F[:, 0]], c[st.F[:, 1]], c[st.F[:, 2]]
    n_c = np.cross(cj - ci, ck - ci)
    n_c /= np.maximum(np.linalg.norm(n_c, axis=1, keepdims=True), 1e-300)
    return np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", n_c, st.n_v), -1, 1))), n_c


def report(st: HSState, delta_deg: float = 10.0, label: str = "") -> str:
    a, _ = node_axis_angles(st)
    q = st.lam / st.rho
    s = (f"{label}node axis vs normal: median {np.median(a):.2f}°, max {a.max():.2f}°, "
         f"{(a <= delta_deg + 1e-9).mean() * 100:.1f}% within {delta_deg:g}°; "
         f"lam/rho median {np.median(q):.3f} (range {q.min():.3f} - {q.max():.3f}); "
         f"centres on the other side: {(st.side * st.lam < 0).sum()}")
    print(s)
    return s


# ── Stage 3: hexagonal panels ────────────────────────────────────────────────

def _radical_plane(ca, ra, cb, rb):
    """Unit normal m and offset h of the plane of s_a ∩ s_b (vectorised)."""
    m = cb - ca
    L = np.maximum(np.linalg.norm(m, axis=-1), 1e-300)
    h = 0.5 * (np.einsum("...j,...j->...", cb, cb) - np.einsum("...j,...j->...", ca, ca)
               - rb * rb + ra * ra) / L
    return m / L[..., None], h


def _line_sphere(m1, h1, m2, h2, c, r, near):
    """Point of the sphere (c, r) on both planes nearest `near` (vectorised);
    nan where the line of the planes misses the sphere."""
    d = np.cross(m1, m2)
    dd = np.einsum("ij,ij->i", d, d)
    p0 = (h1[:, None] * np.cross(m2, d) + h2[:, None] * np.cross(d, m1)) / np.maximum(dd, 1e-300)[:, None]
    dn = d / np.sqrt(np.maximum(dd, 1e-300))[:, None]
    w = p0 - c
    b = np.einsum("ij,ij->i", w, dn)
    disc = b * b - (np.einsum("ij,ij->i", w, w) - r * r)
    s = np.sqrt(np.maximum(disc, 0.0))
    pa = p0 + (-b - s)[:, None] * dn
    pb = p0 + (-b + s)[:, None] * dn
    da = np.linalg.norm(pa - near, axis=1)
    db = np.linalg.norm(pb - near, axis=1)
    p = np.where((da <= db)[:, None], pa, pb)
    p[(disc < 0) | (dd < 1e-20)] = np.nan
    return p


def _arc(m, h, c, a, b, n):
    """n interior points of the shorter arc from a to b of the circle where the
    plane <m, x> = h cuts the sphere centred at c."""
    cc = c - (m @ c - h) * m
    wa, wb = a - cc, b - cc
    rho = np.linalg.norm(wa)
    if rho < 1e-14:
        return np.zeros((0, 3))
    e1 = wa / rho
    e2 = np.cross(m, e1)
    phi = np.arctan2(wb @ e2, wb @ e1)
    t = np.linspace(0.0, phi, n + 2)[1:-1]
    return cc + rho * (np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2)


def triple_points(st: HSState, lam=None):
    """The hex vertex of every triangle: the common point of its three spheres
    nearest the triangle (nan where they share no point)."""
    c = centres(st, lam)
    r = np.abs(st.lam if lam is None else lam)
    i, j, k = st.F[:, 0], st.F[:, 1], st.F[:, 2]
    m1, h1 = _radical_plane(c[i], r[i], c[j], r[j])
    m2, h2 = _radical_plane(c[i], r[i], c[k], r[k])
    return _line_sphere(m1, h1, m2, h2, c[i], r[i], st.V[st.F].mean(axis=1))


def node_axes(st: HSState, length: float = None):
    """The node axes as segments (V, E): through the hex vertex of every
    triangle (triple_points) along the normal of c_i c_j c_k, 2 * length long
    (default: half the mean edge length of M). Triangles whose spheres share
    no point have no segment."""
    P = triple_points(st)
    _, n_c = node_axis_angles(st)
    ok = np.isfinite(P).all(axis=1)
    if length is None:
        length = 0.5 * np.mean(np.linalg.norm(st.V[st.F[:, 0]] - st.V[st.F[:, 1]], axis=1))
    m = int(ok.sum())
    V = np.vstack([P[ok] - length * n_c[ok], P[ok] + length * n_c[ok]])
    E = np.column_stack([np.arange(m), np.arange(m) + m])
    return V, E


def hex_panels(st: HSState, lam=None, cut_boundary: bool = True, arc_samples: int = 5,
               target_triangles: int = 30, min_angle: float = 28.0):
    """One spherical panel per vertex of M.

    Interior vertex i: the hex vertices of its triangles in rotation order,
    joined by the arcs of s_i ∩ s_j. Boundary vertex (cut_boundary): its open
    fan is closed by the planes through its two boundary edges orthogonal to
    the surface (normal n_i + n_j): from v_i along s_i ∩ P to the point where
    P meets s_i ∩ s_j, then along that circle to the first hex vertex, ... .
    Returns (V, F, curves, n_built, n_failed).
    """
    lam = st.lam if lam is None else lam
    c = centres(st, lam)
    r = np.abs(lam)
    P = triple_points(st, lam)
    tri_ok = np.isfinite(P).all(axis=1)

    def plane(a, b):
        return _radical_plane(c[a], r[a], c[b], r[b])

    def cut_point(a, b):
        """Point on s_a ∩ s_b ∩ (plane through edge ab orthogonal to the surface)."""
        m1, h1 = plane(a, b)
        mc = np.cross(st.V[b] - st.V[a], st.N[a] + st.N[b])
        mc /= np.linalg.norm(mc)
        hc = mc @ st.V[a]
        p = _line_sphere(m1[None], np.array([h1]), mc[None], np.array([hc]),
                         c[a][None], np.array([r[a]]), (0.5 * (st.V[a] + st.V[b]))[None])[0]
        return p, (mc, hc)

    all_V, all_F, curves = [], [], []
    offset, n_built, n_failed = 0, 0, 0
    for i, (order, closed, ok) in enumerate(st.rings):
        if not ok or not order or r[i] < 1e-12:
            n_failed += 1
            continue
        if not closed and not cut_boundary:
            continue
        ts = [t for t, _, _ in order]
        if not tri_ok[ts].all():
            n_failed += 1
            continue
        loop = []
        if not closed:
            a = order[0][1]                       # boundary edge (i, a) at the start
            q_a, (mc, hc) = cut_point(i, a)
            if not np.isfinite(q_a).all():
                n_failed += 1
                continue
            loop += [st.V[i][None], _arc(mc, hc, c[i], st.V[i], q_a, arc_samples), q_a[None]]
            m, h = plane(i, a)
            loop.append(_arc(m, h, c[i], q_a, P[ts[0]], arc_samples))
        for k, (t, _, b) in enumerate(order):
            loop.append(P[t][None])
            if k + 1 < len(order) or closed:
                t_next = order[(k + 1) % len(order)][0]
                m, h = plane(i, b)
                loop.append(_arc(m, h, c[i], P[t], P[t_next], arc_samples))
        if not closed:
            b = order[-1][2]                      # boundary edge (i, b) at the end
            q_b, (mc, hc) = cut_point(i, b)
            if not np.isfinite(q_b).all():
                n_failed += 1
                continue
            m, h = plane(i, b)
            loop += [_arc(m, h, c[i], P[ts[-1]], q_b, arc_samples), q_b[None],
                     _arc(mc, hc, c[i], q_b, st.V[i], arc_samples)]
        L = np.concatenate(loop, axis=0)
        Vi, Fi = spherical_panel_from_loop(L, c[i], r[i], min_angle=min_angle,
                                           target_triangles=target_triangles,
                                           keep_boundary=True)
        if Fi is None:
            n_failed += 1
            continue
        all_V.append(Vi)
        all_F.append(Fi + offset)
        offset += len(Vi)
        curves.append(np.vstack([L, L[:1]]))
        n_built += 1
    if not all_V:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32), [], 0, n_failed
    return (np.concatenate(all_V), np.concatenate(all_F), curves, n_built, n_failed)


# ── Stage 4: export ──────────────────────────────────────────────────────────

def to_input_units(st: HSState, X):
    return np.asarray(X, float) / st.scale + st.offset


def export_hsmesh(st: HSState, path, panels=None, params: dict = None) -> None:
    """Write to path, in the input units:

    mesh.obj               the triangle mesh M
    centres.obj            the mesh of sphere centres (combinatorics of M)
    hex_panels.obj         the spherical hexagons (one triangle mesh)
    panel_boundaries.obj   their boundary curves, merged with merge_curves
    node_axes.obj          the node axes (OBJ lines, see node_axes)
    spheres.dat            rows "s cx cy cz r" (one per vertex of M), then rows
                           "s_adj j ..." (0-based neighbouring spheres)
    hsmesh.txt             side and the parameters
    """
    from moebius.striangle import write_curves_obj
    os.makedirs(path, exist_ok=True)
    out = lambda f: os.path.join(path, f)
    c = to_input_units(st, centres(st))
    r = np.abs(st.lam) / st.scale
    write_obj(out("mesh.obj"), to_input_units(st, st.V), st.F)
    write_obj(out("centres.obj"), c, st.F)
    if panels is None:
        panels = hex_panels(st)
    pV, pF, curves = panels[:3]
    if len(pF):
        write_obj(out("hex_panels.obj"), to_input_units(st, pV), pF)
        bV, bE = merge_curves([to_input_units(st, x) for x in curves])
        write_curves_obj(out("panel_boundaries.obj"), bV, bE)
    aV, aE = node_axes(st)
    write_curves_obj(out("node_axes.obj"), to_input_units(st, aV), aE)
    with open(out("spheres.dat"), "w") as fh:
        for ci, ri in zip(c, r):
            fh.write(f"s {ci[0]:.12g} {ci[1]:.12g} {ci[2]:.12g} {ri:.12g}\n")
        for nb in st.adj:
            fh.write("s_adj " + " ".join(str(int(j)) for j in nb) + "\n")
    with open(out("hsmesh.txt"), "w") as fh:
        fh.write(f"mesh {st.name}\nside {st.side:+d}\n")
        for k, v in (params or {}).items():
            fh.write(f"{k} {v}\n")
    print(f"{st.name}: {len(st.V)} spheres, {len(curves)} panels -> {path}")


# ── animation ────────────────────────────────────────────────────────────────

def _write_spheres_dat(path, st: HSState):
    c = to_input_units(st, centres(st))
    r = np.abs(st.lam) / st.scale
    with open(path, "w") as fh:
        for ci, ri in zip(c, r):
            fh.write(f"s {ci[0]:.12g} {ci[1]:.12g} {ci[2]:.12g} {ri:.12g}\n")
        for nb in st.adj:
            fh.write("s_adj " + " ".join(str(int(j)) for j in nb) + "\n")


def export_frame(st: HSState, root, k: int, cut_boundary: bool = True) -> int:
    """Frame k of the growth animation under root, in the input units:

    panels/panels_kkkk.obj           the hex panels (empty while the spheres
                                     do not meet their neighbours yet)
    boundaries/boundaries_kkkk.obj   their boundary curves (OBJ lines)
    centres/centres_kkkk.obj         the mesh of sphere centres
    axes/axes_kkkk.obj               the node axes (OBJ lines, see node_axes;
                                     empty while there are no hex vertices)
    spheres/spheres_kkkk.dat         "s cx cy cz r" rows, then "s_adj" rows

    Returns the number of panels.
    """
    from moebius.striangle import write_curves_obj
    for sub in ("panels", "boundaries", "centres", "axes", "spheres"):
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    tag = f"{k:04d}"
    pV, pF, curves, n_built, _ = hex_panels(st, cut_boundary=cut_boundary)
    write_obj(os.path.join(root, "panels", f"panels_{tag}.obj"),
              to_input_units(st, pV), pF)
    if curves:
        bV, bE = merge_curves([to_input_units(st, x) for x in curves])
    else:
        bV, bE = np.zeros((0, 3)), np.zeros((0, 2), dtype=int)
    write_curves_obj(os.path.join(root, "boundaries", f"boundaries_{tag}.obj"), bV, bE)
    write_obj(os.path.join(root, "centres", f"centres_{tag}.obj"),
              to_input_units(st, centres(st)), st.F)
    aV, aE = node_axes(st)
    write_curves_obj(os.path.join(root, "axes", f"axes_{tag}.obj"), to_input_units(st, aV), aE)
    _write_spheres_dat(os.path.join(root, "spheres", f"spheres_{tag}.dat"), st)
    return n_built


def record_animation(st: HSState, root, n_frames: int = 200, iters_per_frame: int = 1,
                     cut_boundary: bool = True, delta_deg: float = 10.0,
                     step_scale: float = 0.03, **weights) -> None:
    """Optimise from the initial spheres st.lam0 and write a frame every
    iters_per_frame iterations (frame 0 = the initial spheres) to root, plus
    mesh.obj (the input mesh) and frames.txt (iteration and state per frame).
    step_scale < 1 slows the optimisation down (see setup_optimizer), so the
    growth spreads over many frames. Stops early when the spheres no longer
    change."""
    os.makedirs(root, exist_ok=True)
    write_obj(os.path.join(root, "mesh.obj"), to_input_units(st, st.V), st.F)
    st.lam = st.lam0.copy()
    setup_optimizer(st, delta_deg=delta_deg, step_scale=step_scale, **weights)
    log = open(os.path.join(root, "frames.txt"), "w")
    log.write(f"mesh {st.name}, side {st.side:+d}, {iters_per_frame} iterations per frame, "
              f"step scale {step_scale:g}, delta {delta_deg:g}, weights {weights}\n")
    for k in range(n_frames + 1):
        if k:
            prev = st.lam.copy()
            with contextlib.redirect_stdout(io.StringIO()):
                run_optimizer(st, iters_per_frame)
            if np.max(np.abs(st.lam - prev)) < 1e-12:
                log.write(f"converged after frame {k - 1}\n")
                break
        n = export_frame(st, root, k, cut_boundary)
        a, _ = node_axis_angles(st)
        line = (f"frame {k:04d}  iteration {st.opt.it:4d}  panels {n:5d}  "
                f"lam/rho median {np.median(st.lam / st.rho):.3f}  "
                f"node axis max {a.max():.2f} deg")
        log.write(line + "\n")
        print(line, flush=True)
    log.close()
    print(f"animation -> {root}")
