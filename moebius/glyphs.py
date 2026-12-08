"""
Spherical-panel geometry utilities.

A spherical panel is the piece of a face's sphere bounded by a closed curve of
circular arcs. Four ways of choosing that boundary are provided:

    "corners"  the face's corners are projected onto its sphere and joined by
               the arcs the inversion below produces. Each panel is built on
               its own, so neighbouring panels meet at the corners but not
               along the edges.
    "circles"  the boundary arc across each edge lies on the circle
               k_i = s ∩ s_i of the face sphere s and the neighbour's sphere
               s_i, and the panel corner q_i is where k_i meets k_{i+1}. An
               edge's arc lies on the same circle in both panels, so the panels
               close up along the edges. Boundary faces use "corners".
    "bisector" the arc across each edge is the circle of the face sphere in
               the bisector plane of the two faces (paper Fig. 26 d); on a
               boundary edge, the plane through the edge orthogonal to the
               face. Panels meet at the vertices (when they lie on the
               spheres) and leave lens-shaped gaps along the edges unless
               neighbouring spheres are tangent. Needs planar (or near-planar)
               faces: triangle meshes, circular meshes.
    "centres"  for quad meshes with non-planar faces (S-conjugacy): the arc
               across an interior edge lies in the plane through the edge
               with normal closest to c_j - c_i, the same plane for both
               panels — the radical plane when the edge's vertices lie on both
               spheres. Arcs along the mesh boundary are the "corners" arcs.

The main entry point is:

    V, F = panels_from_spheres(v_mesh, f_mesh, A, B, C, method="circles")

which returns a single (V, F) triangle mesh with one panel per face.
"""

from __future__ import annotations
import numpy as np
import triangle as tr

from hanan.geometry.primitives import project_to_sphere, sphere_inversion
from moebius.utils.spheres import center_radius_from_implicit


# ── spherical panels ─────────────────────────────────────────────────────────
#
# A panel is the piece of a sphere bounded by a closed curve. Triangulating it
# directly on the sphere (fanning geodesic arcs from a corner) gives badly
# shaped triangles and cannot refine the interior.
#
# The L-mesh construction instead flattens the problem exactly. Inversion in a
# sphere centred on the far side of the panel maps the face sphere to a PLANE,
# so the boundary curve becomes a plane curve; that is triangulated in 2D with
# a quality-constrained constrained-Delaunay mesh, and the result is mapped
# back through the same inversion and re-projected onto the sphere. Inversion
# is conformal, so angles — and therefore triangle quality — survive the round
# trip. Ported from Laguerre_project hananLab geo_processing.spherical_panel_no_remesh.

AREA_TOL      = 1e-12   # bounding-box area below which the panel is a point
POLY_AREA_TOL = 1e-12   # true (shoelace) polygon area
ASPECT_TOL    = 1e4     # bbox long side / short side


def _project_to_2d(points_3d):
    """Best-fitting plane of a planar point set, as 2D coordinates in it."""
    centroid = points_3d.mean(axis=0)
    centered = points_3d - centroid
    _, _, Vt = np.linalg.svd(centered)
    u, v = Vt[0], Vt[1]
    return np.column_stack([centered @ u, centered @ v]), centroid, u, v


def _reconstruct_3d(pts_2d, centroid, u, v):
    return centroid + pts_2d[:, 0:1] * u + pts_2d[:, 1:2] * v


def spherical_panel_from_loop(boundary: np.ndarray,
                              center: np.ndarray,
                              radius: float,
                              min_angle: float = 28.0,
                              target_triangles: int = 200,
                              keep_boundary: bool = False):
    """Triangulate the spherical patch bounded by `boundary` on sphere (c, r).

    Returns (V, F); F is None when the panel degenerates to a point.

    The boundary need not lie exactly on the sphere — it is projected first —
    and may have any number of corners, so this works for hex faces as well as
    quads.

    keep_boundary  no points are added on the boundary, so its vertices are
                   exactly the given ones. A point added there would land on
                   this sphere, off a boundary curve shared with a neighbour.
    """
    center   = np.asarray(center, dtype=float)
    boundary = project_to_sphere(np.asarray(boundary, dtype=float), center, radius)

    # Invert in a sphere centred beyond the panel's far side: the face sphere
    # passes through that centre, so its image is a plane.
    barycenter = project_to_sphere(
        boundary.mean(axis=0, keepdims=True), center, radius)[0]
    inv_center = barycenter - 2.0 * (barycenter - center)
    inv_radius = 0.8 * radius

    plane_boundary = sphere_inversion(boundary, inv_center, inv_radius)
    pts_2d, centroid, u, v = _project_to_2d(plane_boundary)

    def back(p2d):
        return project_to_sphere(
            sphere_inversion(_reconstruct_3d(p2d, centroid, u, v),
                             inv_center, inv_radius),
            center, radius)

    # Near-duplicate corners make the boundary segments degenerate
    keep = np.ones(len(pts_2d), dtype=bool)
    for i in range(1, len(pts_2d)):
        if np.linalg.norm(pts_2d[i] - pts_2d[i - 1]) < 1e-10:
            keep[i] = False
    pts_2d = pts_2d[keep]

    n = len(pts_2d)
    if n < 3:
        return back(np.zeros((1, 2))), None

    bbox = pts_2d.max(axis=0) - pts_2d.min(axis=0)
    area = bbox[0] * bbox[1]
    if area < AREA_TOL:
        # Triangle reads an underflowed max_area as "no bound" and refines
        # forever, so a degenerate panel must be caught before it is called.
        return back(pts_2d[:1]), None

    # A sliver passes the bbox test but cannot be filled with well-shaped
    # triangles, so quality refinement never terminates. Fan it instead: no
    # Steiner points, always terminates, and at this thinness a fan and a
    # "proper" mesh look the same.
    x, y = pts_2d[:, 0], pts_2d[:, 1]
    poly_area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    short, long_ = min(bbox), max(bbox)
    aspect = (long_ / short) if short > 0 else np.inf
    if poly_area < POLY_AREA_TOL or aspect > ASPECT_TOL:
        fan = np.array([[0, i, i + 1] for i in range(1, n - 1)], dtype=np.int32)
        return back(pts_2d), fan

    out = _cdt(pts_2d, area / target_triangles, min_angle, keep_boundary)
    if out is None:
        return back(pts_2d), None
    return back(out["vertices"]), out["triangles"].astype(np.int32)


def _cdt(pts_2d, max_area, min_angle, keep_boundary=False):
    """Quality-constrained constrained-Delaunay mesh of a closed 2D loop.

    The loop is normalised to unit size before Triangle sees it, and the area
    bound scaled with it. Triangle parses its options out of a command string
    and does NOT understand exponent notation: an option built with %g on a
    small panel becomes e.g. "a1.16e-06", which it reads as a maximum area of
    1.16 — thousands of times the whole panel — so the constraint is silently
    ignored and the "refined" mesh comes back as the 2 triangles of a bare
    quad, with no error raised. Normalising keeps the bound O(1); the fixed
    format is a second guard for very fine targets.

    keep_boundary adds Triangle's "Y": no Steiner points on the boundary.
    """
    n = len(pts_2d)
    org = pts_2d.min(axis=0)
    scale = float((pts_2d.max(axis=0) - org).max())
    if not np.isfinite(scale) or scale <= 0.0:
        return None
    pts = (pts_2d - org) / scale
    area = max_area / (scale * scale)

    segments = np.array([[i, (i + 1) % n] for i in range(n)])
    spec = {"vertices": pts, "segments": segments}

    def unscale(out):
        out["vertices"] = out["vertices"] * scale + org
        return out

    y = "Y" if keep_boundary else ""
    try:
        return unscale(tr.triangulate(spec, f"q{min_angle:g}a{area:.12f}Dp{y}"))
    except RuntimeError:
        try:
            return unscale(tr.triangulate(spec, "pD" + y))  # plain constrained Delaunay
        except RuntimeError:
            return None


def planar_panel_from_loop(boundary: np.ndarray,
                           normal: np.ndarray,
                           offset: float,
                           min_angle: float = 28.0,
                           target_triangles: int = 200):
    """Flat panel for a face whose sphere has degenerated to a plane.

    With A = 0 the normalisation <B,B> - 4AC = 1 gives <B,B> = 1, so B is the
    exact unit normal and C the offset: the plane is <B, x> = C. The boundary
    is projected onto it and triangulated with the same quality CDT used for
    the spherical panels, so a flat panel is meshed as finely as a curved one
    rather than being fanned or dropped.
    """
    n_hat = np.asarray(normal, dtype=float)
    n_hat = n_hat / (np.linalg.norm(n_hat) + 1e-12)
    b = np.asarray(boundary, dtype=float)
    b = b - (b @ n_hat - offset)[:, None] * n_hat        # exact projection

    pts_2d, centroid, u, v = _project_to_2d(b)
    keep = np.ones(len(pts_2d), dtype=bool)
    for i in range(1, len(pts_2d)):
        if np.linalg.norm(pts_2d[i] - pts_2d[i - 1]) < 1e-10:
            keep[i] = False
    pts_2d = pts_2d[keep]
    if len(pts_2d) < 3:
        return _reconstruct_3d(pts_2d[:1], centroid, u, v), None

    bbox = pts_2d.max(axis=0) - pts_2d.min(axis=0)
    area = bbox[0] * bbox[1]
    if area < AREA_TOL:
        return _reconstruct_3d(pts_2d[:1], centroid, u, v), None

    out = _cdt(pts_2d, area / target_triangles, min_angle)
    if out is None:
        fan = np.array([[0, i, i + 1] for i in range(1, len(pts_2d) - 1)],
                       dtype=np.int32)
        return _reconstruct_3d(pts_2d, centroid, u, v), fan
    return (_reconstruct_3d(out["vertices"], centroid, u, v),
            out["triangles"].astype(np.int32))


# ── boundary from the neighbours' spheres ("circles") ────────────────────────
#
# For spheres psi(x) = A<x,x> - <B,x> + C and psi_i, the combination
# A_i psi - A psi_i is linear in x, so
#
#     <A_i B - A B_i, x> = A_i C - A C_i
#
# is the plane of the circle k_i = s ∩ s_i (the radical plane; it is also right
# when s_i is a plane, A_i = 0). A panel corner q_i, on k_i and k_{i+1}, is
# where the line of two such planes meets s; of the two points, the one nearest
# the mesh vertex is taken. When every vertex lies on the spheres of its faces,
# that point IS the vertex.

def _neighbours(f_mesh):
    """nb[f][j] = face across edge (f[j], f[j+1]), or -1 on the boundary."""
    owner = {}
    for fi, face in enumerate(f_mesh):
        k = len(face)
        for j in range(k):
            key = tuple(sorted((int(face[j]), int(face[(j + 1) % k]))))
            owner.setdefault(key, []).append(fi)
    nb = []
    for fi, face in enumerate(f_mesh):
        k = len(face)
        row = []
        for j in range(k):
            key = tuple(sorted((int(face[j]), int(face[(j + 1) % k]))))
            others = [g for g in owner[key] if g != fi]
            row.append(others[0] if len(others) == 1 else -1)   # non-manifold: boundary
        nb.append(row)
    return nb


def _circle_plane(A, B, C, f, g):
    """Unit normal m and offset h of the plane <m, x> = h of s_f ∩ s_g."""
    m = A[g] * B[f] - A[f] * B[g]
    h = A[g] * C[f] - A[f] * C[g]
    n = np.linalg.norm(m)
    if n < 1e-14:
        return None                            # concentric or identical spheres
    return m / n, h / n


def _panel_corner(p1, p2, c, r, near):
    """Point of s(c, r) on both planes, nearest `near`; None if they miss s."""
    (m1, h1), (m2, h2) = p1, p2
    d = np.cross(m1, m2)
    nd = np.linalg.norm(d)
    if nd < 1e-10:
        return None                            # the two circles' planes are parallel
    d = d / nd
    p = np.linalg.lstsq(np.vstack([m1, m2]), np.array([h1, h2]), rcond=None)[0]
    w = p - c
    b = w @ d
    disc = b * b - (w @ w - r * r)
    if disc < 0.0:
        return None                            # k_i and k_{i+1} do not meet
    roots = (-b - np.sqrt(disc), -b + np.sqrt(disc))
    pts = [p + t * d for t in roots]
    return min(pts, key=lambda q: np.linalg.norm(q - near))


def _circle_arc(plane, c, qa, qb, va, vb, n_samples):
    """Arc of the circle s(c, ·) ∩ plane from corner qa to corner qb (both
    excluded); qa, qb are the panel corners at the mesh vertices va, vb.

    Both panels on an edge must take the SAME side of the circle and the same
    points on it, so everything is fixed by the edge alone — the plane in one
    orientation, angles measured from va — and the corners only clip it:

    side    the edge arc runs from va (angle 0) the shorter way to vb (angle
            phi), and each panel's arc runs from qa near 0 to qb near phi. For a
            short edge arc this is the shorter arc between the corners, as for
            the L-mesh contact circles (Laguerre_project L_mesh). "Shorter arc"
            alone is not used: when va and vb are near opposite on the circle,
            slightly different corners would send the two panels round
            opposite halves.
    points  one angular grid, step phi/(n_samples + 1), so where the two arcs
            overlap their polylines — and the panels' boundary edges —
            coincide.
    """
    m, h = plane
    cc = c - (m @ c - h) * m                    # centre of the circle
    rho = np.linalg.norm(qa - cc)
    if rho < 1e-14:
        return None

    e1 = va - cc
    e1 = e1 - (e1 @ m) * m
    n1 = np.linalg.norm(e1)
    if n1 < 1e-14:
        return None
    e1 = e1 / n1
    e2 = np.cross(m, e1)

    def angle(x):
        w = x - cc
        return np.arctan2(w @ e2, w @ e1)

    def wrap(t):
        return (t + np.pi) % (2.0 * np.pi) - np.pi

    phi = angle(vb)                             # va at 0, vb at phi, |phi| <= pi
    if abs(phi) < 1e-9:
        return None
    ta = wrap(angle(qa))                        # near 0
    tb = phi + wrap(angle(qb) - phi)            # near phi
    step = abs(phi) / (n_samples + 1)
    lo, hi = sorted((ta, tb))
    ks = np.arange(np.ceil((lo + 0.25 * step) / step),
                   np.floor((hi - 0.25 * step) / step) + 1)
    t = ks * step
    if tb < ta:
        t = t[::-1]
    return cc + rho * (np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2)


def _circles_loop(fi, face, v_mesh, nb, A, B, C, c, r, arc_samples):
    """Boundary loop of face fi from its neighbours' spheres, or None."""
    k = len(face)
    if any(g < 0 for g in nb[fi]):
        return None                            # boundary face
    planes = [_circle_plane(A, B, C, fi, g) for g in nb[fi]]
    if any(p is None for p in planes):
        return None
    # corner at vertex j: circles of edge j-1 and edge j
    q = [_panel_corner(planes[j - 1], planes[j], c, r, v_mesh[face[j]])
         for j in range(k)]
    if any(x is None for x in q):
        return None
    loop = []
    for j in range(k):
        jn = (j + 1) % k
        g = nb[fi][j]
        plane = _circle_plane(A, B, C, min(fi, g), max(fi, g))   # same for both faces
        # angles from the lower-index vertex, so both faces build the same grid
        if face[j] < face[jn]:
            arc = _circle_arc(plane, c, q[j], q[jn], v_mesh[face[j]], v_mesh[face[jn]],
                              arc_samples)
        else:
            arc = _circle_arc(plane, c, q[jn], q[j], v_mesh[face[jn]], v_mesh[face[j]],
                              arc_samples)
            arc = None if arc is None else arc[::-1]
        if arc is None:
            return None
        loop.append(q[j][None])
        loop.append(arc)
    return np.concatenate(loop, axis=0)


# ── boundary from the bisector planes ("bisector") ───────────────────────────
#
# Paper Fig. 26 (d): the edge of panel f across an edge e = (u, w) is the arc
# of s_f in the bisector plane of f and its neighbour f' — the plane through
# the edge containing n_e = n_f + n_f'. On a boundary edge (no f') it is the
# plane through the edge orthogonal to the face (n_e = 2 n_f). The corner at a
# vertex v is where s_f meets the line of the planes of its two edges; that
# line passes through v, so the corner is v whenever v lies on s_f. Both
# panels of an edge cut the same plane, but on their own spheres: their arcs
# share the end points and leave a lens-shaped gap unless the spheres are
# tangent (Fig. 26 (f)).

def _face_normals(v_mesh, f_mesh):
    """Unit normals of (possibly non-planar) polygons, by Newell's formula."""
    N = np.zeros((len(f_mesh), 3))
    for fi, face in enumerate(f_mesh):
        P = v_mesh[np.asarray(face)]
        N[fi] = np.cross(P, np.roll(P, -1, axis=0)).sum(axis=0)
    return N / np.linalg.norm(N, axis=1, keepdims=True)


def _bisector_plane(u, w, n_e):
    """Unit normal m and offset h of the plane through u, w containing n_e."""
    m = np.cross(w - u, n_e)
    nm = np.linalg.norm(m)
    if nm < 1e-14:
        return None                            # n_e along the edge, or n_e = 0
    m = m / nm
    return m, m @ u


def _bisector_loop(fi, face, v_mesh, nb, normals, c, r, arc_samples):
    """Boundary loop of face fi from the bisector planes of its edges, or None."""
    k = len(face)
    planes = []
    for j in range(k):
        g = nb[fi][j]
        n_e = normals[fi] + (normals[g] if g >= 0 else normals[fi])
        planes.append(_bisector_plane(v_mesh[face[j]], v_mesh[face[(j + 1) % k]], n_e))
    if any(p is None for p in planes):
        return None
    q = [_panel_corner(planes[j - 1], planes[j], c, r, v_mesh[face[j]])
         for j in range(k)]
    if any(x is None for x in q):
        return None
    loop = []
    for j in range(k):
        jn = (j + 1) % k
        arc = _circle_arc(planes[j], c, q[j], q[jn], v_mesh[face[j]], v_mesh[face[jn]],
                          arc_samples)
        if arc is None:
            return None
        loop.append(q[j][None])
        loop.append(arc)
    return np.concatenate(loop, axis=0)


# ── boundary from planes normal to the centre difference ("centres") ─────────
#
# For quad meshes with non-planar faces (S-conjugacy), where the bisector
# plane is not defined by planar faces. The arc of panel f across an interior
# edge e = (u, w) with neighbour g lies in the plane through u and w whose
# normal is closest to d = c_g - c_f: d with its component along the edge
# removed. Both panels of e cut the SAME plane. The circle s_f ∩ s_g lies in
# the radical plane, whose normal is exactly c_g - c_f, so when u and w lie on
# both spheres this plane is the radical plane and the cut is the "circles"
# cut; otherwise the two arcs leave a thin gap of the order of the fit error.
#
# A boundary edge of the mesh (no g) is cut as in "corners": by the plane
# through its two corners and the point of s_f antipodal to the panel, i.e.
# the arc the inversion of spherical_panel_from_loop maps the straight side
# to. Corners: between two interior edges, where their planes meet s_f;
# between two boundary edges, the vertex projected onto s_f; between an
# interior and a boundary edge, the point of the interior circle nearest the
# vertex, so the panel meets its neighbour there. Where the two planes of a
# corner miss s_f (poorly fitted vertex), the corner is the point of s_f
# nearest their line and each arc ends at its circle's point nearest it.

def _centres_plane(u, w, d):
    """Plane through u, w with unit normal closest to d, or None."""
    e = w - u
    ne = np.linalg.norm(e)
    if ne < 1e-14:
        return None
    e = e / ne
    m = d - (d @ e) * e
    nm = np.linalg.norm(m)
    if nm < 1e-10 * max(np.linalg.norm(d), 1e-300):
        return None                            # centres along the edge
    m = m / nm
    return m, m @ u


def _corner_edge_plane(qa, qb, p):
    """Plane through qa, qb and p (p on the sphere, opposite the panel)."""
    m = np.cross(qb - qa, p - qa)
    nm = np.linalg.norm(m)
    if nm < 1e-14:
        return None
    m = m / nm
    return m, m @ qa


def _nearest_on_circle(plane, c, r, x):
    """Point of the circle s(c, r) ∩ plane nearest x, or None if they miss."""
    m, h = plane
    cc = c - (m @ c - h) * m
    rho2 = r * r - (m @ c - h) ** 2
    if rho2 <= 0.0:
        return None
    w = x - (m @ x - h) * m - cc
    nw = np.linalg.norm(w)
    if nw < 1e-14:
        return None
    return cc + np.sqrt(rho2) * w / nw


def _nearest_to_line(p1, p2, c, r):
    """Point of s(c, r) nearest the line of two planes that misses it."""
    (m1, h1), (m2, h2) = p1, p2
    d = np.cross(m1, m2)
    nd = np.linalg.norm(d)
    if nd < 1e-10:
        return None
    d = d / nd
    p = np.linalg.lstsq(np.vstack([m1, m2]), np.array([h1, h2]), rcond=None)[0]
    x = p + ((c - p) @ d) * d                  # point of the line nearest c
    return project_to_sphere(x[None], c, r)[0]


def _centres_loop(fi, face, v_mesh, nb, A, B, c, r, arc_samples):
    """Boundary loop of face fi from the centre-difference planes, or None."""
    k = len(face)
    P = v_mesh[face]
    inner = [nb[fi][j] >= 0 for j in range(k)]
    planes = [None] * k
    for j in range(k):
        if inner[j]:
            # c_g - c_f = (A_f B_g - A_g B_f) / (2 A_f A_g): the direction from
            # the coefficients, defined also when s_g is a plane (A_g = 0); the
            # sign does not change the plane, so both faces get the same one
            g = nb[fi][j]
            lo, hi = min(fi, g), max(fi, g)
            planes[j] = _centres_plane(P[j], P[(j + 1) % k], A[lo] * B[hi] - A[hi] * B[lo])
            if planes[j] is None:
                return None
    # corner at vertex j, between edges j-1 and j
    q = [None] * k
    for j in range(k):
        a, b = inner[j - 1], inner[j]
        if a and b:
            q[j] = _panel_corner(planes[j - 1], planes[j], c, r, P[j])
            if q[j] is None:
                q[j] = _nearest_to_line(planes[j - 1], planes[j], c, r)
        elif a or b:
            # interior edge meets the mesh boundary: on the interior circle, so
            # the panel still meets its neighbour there
            q[j] = _nearest_on_circle(planes[j - 1] if a else planes[j], c, r, P[j])
        else:
            q[j] = project_to_sphere(P[j][None], c, r)[0]
        if q[j] is None:
            return None
    # boundary edges: the "corners" arc through their two corners, in the
    # plane containing the point of s_f antipodal to the panel
    b = project_to_sphere(P.mean(axis=0, keepdims=True), c, r)[0]
    for j in range(k):
        if not inner[j]:
            planes[j] = _corner_edge_plane(q[j], q[(j + 1) % k], 2.0 * c - b)
            if planes[j] is None:
                return None
    loop = []
    for j in range(k):
        jn = (j + 1) % k
        # the arc's ends on its own circle (the corner itself unless the
        # planes missed s there)
        qa = _nearest_on_circle(planes[j], c, r, q[j])
        qb = _nearest_on_circle(planes[j], c, r, q[jn])
        if qa is None or qb is None:
            return None
        # angles from the lower-index vertex, so both faces use the same grid
        if face[j] < face[jn]:
            arc = _circle_arc(planes[j], c, qa, qb, P[j], P[jn], arc_samples)
        else:
            arc = _circle_arc(planes[j], c, qb, qa, P[jn], P[j], arc_samples)
            arc = None if arc is None else arc[::-1]
        if arc is None:
            return None
        loop.append(q[j][None])
        loop.append(arc)
    return np.concatenate(loop, axis=0)


def panels_from_spheres(
    v_mesh: np.ndarray,
    f_mesh,
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    min_angle: float = 28.0,
    target_triangles: int = 200,
    method: str = "corners",
    arc_samples: int = 8,
    return_boundaries: bool = False,
):
    """One panel per face from the implicit sphere coefficients (A, B, C).

    Curved faces get a spherical panel; faces whose sphere has degenerated to a
    plane (|A| ~ 0) get a FLAT panel in that exact plane rather than being
    skipped — a plane is a legitimate panel, and the cheapest one to fabricate.

    method      "corners": boundary through the face corners projected onto the
                sphere. "circles": boundary arcs on the circles s ∩ s_i of the
                neighbouring spheres, corners where consecutive circles meet
                (see the module docstring). Under "circles", boundary faces,
                plane faces, and faces whose circles do not meet fall back to
                "corners". "bisector": the arc across each edge lies in the
                bisector plane of the two faces (paper Fig. 26 d), on a
                boundary edge in the plane through the edge orthogonal to the
                face; corners where consecutive planes meet the sphere. Plane
                faces and faces whose planes miss the sphere use "corners".
                Needs consistently oriented faces. "centres" (quad meshes
                with non-planar faces, S-conjugacy): the arc across an
                interior edge lies in the plane through the edge whose normal
                is closest to c_g - c_f, shared by both panels; across a
                boundary edge it is the "corners" arc. Plane faces and faces
                whose planes miss the sphere use "corners".
    arc_samples interior points per boundary arc under "circles",
                "bisector" and "centres" (about: the grid is fixed by the edge, see
                _circle_arc).
    return_boundaries
                also return the boundary of every panel as polylines (a list
                of (n_i, 3) arrays, closed ones repeat the first point; one
                closed loop per panel unless its boundary is pinched), e.g.
                for hanan's merge_curves. Neighbouring panels each keep their own
                curve, so shared and non-shared edges both show.

    Takes (A, B, C) rather than centres and radii so the plane case is visible
    at all: converting first collapses it, since c = B/(2A) and r = 1/(2A) both
    run off to infinity and come back as very large finite numbers.

    `f_mesh` may be an (nf, k) array or a ragged list, so hex and mixed meshes
    work as well as quads. Returns (V, F) with global offsets applied, and
    the boundary curves when return_boundaries is set.
    """
    if method not in ("corners", "circles", "bisector", "centres"):
        raise ValueError(f"method must be 'corners', 'circles', 'bisector' or "
                         f"'centres', not {method!r}")
    A = np.atleast_1d(np.asarray(A, dtype=float))
    B = np.asarray(B, dtype=float).reshape(len(A), 3)
    C = np.atleast_1d(np.asarray(C, dtype=float))
    centres, radii, is_plane = center_radius_from_implicit(A, B, C)
    nb = _neighbours(f_mesh) if method in ("circles", "bisector", "centres") else None
    normals = _face_normals(v_mesh, f_mesh) if method == "bisector" else None

    all_V, all_F, curves = [], [], []
    offset = 0
    n_plane = n_skipped = n_circles = n_nonsimple = 0
    for fi, face in enumerate(f_mesh):
        face = np.asarray(face, dtype=np.int32)
        loop = v_mesh[face]

        from_circles = False
        if nb is not None and not is_plane[fi]:
            if method == "circles":
                circ = _circles_loop(fi, face, v_mesh, nb, A, B, C,
                                     centres[fi], abs(float(radii[fi])), arc_samples)
            elif method == "bisector":
                circ = _bisector_loop(fi, face, v_mesh, nb, normals,
                                      centres[fi], abs(float(radii[fi])), arc_samples)
            else:
                circ = _centres_loop(fi, face, v_mesh, nb, A, B,
                                     centres[fi], abs(float(radii[fi])), arc_samples)
            if circ is not None:
                loop = circ
                from_circles = True
                n_circles += 1

        if is_plane[fi]:
            # <B, x> = C, with B already unit because <B,B> - 4AC = 1 and A = 0
            Vi, Fi = planar_panel_from_loop(loop, B[fi], C[fi],
                                            min_angle=min_angle,
                                            target_triangles=target_triangles)
            n_plane += 1
        else:
            # |r|: the sphere is the same set for either sign, and
            # project_to_sphere would send the loop to the antipode for r < 0.
            r = abs(float(radii[fi]))
            if not np.isfinite(r) or r <= 1e-12:
                n_skipped += 1
                continue
            Vi, Fi = spherical_panel_from_loop(loop, centres[fi], r,
                                                min_angle=min_angle,
                                                target_triangles=target_triangles,
                                                keep_boundary=from_circles)
        if Fi is None:
            n_skipped += 1
            continue
        all_V.append(Vi)
        all_F.append(Fi + offset)
        offset += len(Vi)
        if return_boundaries:
            loops = _boundary_loops(Vi, Fi)
            n_nonsimple += len(loops) != 1
            curves.extend(loops)

    if not all_V:
        raise RuntimeError("no panel could be built: every face degenerated")
    if nb is not None:
        what = {"circles": "the neighbours' circles", "bisector": "the bisector planes",
                "centres": "the centre-difference planes"}[method]
        print(f"  panels: {n_circles} of {len(f_mesh)} from {what}, "
              f"the rest from the corners")
    if n_plane or n_skipped:
        print(f"  panels: {n_plane} flat, {n_skipped} degenerate face(s) skipped")
    if n_nonsimple:
        print(f"  panels: {n_nonsimple} with a boundary that is not one simple loop")
    V, F = np.concatenate(all_V, axis=0), np.concatenate(all_F, axis=0)
    return (V, F, curves) if return_boundaries else (V, F)


# ── panel boundary curves ────────────────────────────────────────────────────

def _boundary_loops(Vi, Fi):
    """The boundary of one panel as polylines (a closed one repeats its first
    point).

    The boundary edges are the triangle edges used by one triangle only. Each
    is walked exactly once, so the walk always ends. A panel bounded by a
    simple curve gives one closed loop; a pinched or self-touching boundary
    (several boundary edges at a point) gives several pieces.
    """
    E = np.sort(np.vstack([Fi[:, [0, 1]], Fi[:, [1, 2]], Fi[:, [2, 0]]]), axis=1)
    e, cnt = np.unique(E, axis=0, return_counts=True)
    e = e[cnt == 1]
    inc = {}
    for k, (a, b) in enumerate(e):
        inc.setdefault(int(a), []).append(k)
        inc.setdefault(int(b), []).append(k)
    used = np.zeros(len(e), dtype=bool)
    loops = []
    for k0 in range(len(e)):
        if used[k0]:
            continue
        used[k0] = True
        start, cur = int(e[k0, 0]), int(e[k0, 1])
        path = [start, cur]
        while cur != start:
            nxt = [k for k in inc[cur] if not used[k]]
            if not nxt:
                break                                  # open piece
            k = nxt[0]
            used[k] = True
            cur = int(e[k, 0]) if int(e[k, 1]) == cur else int(e[k, 1])
            path.append(cur)
        loops.append(Vi[path])
    return loops


def spherical_panels_from_mesh(
    v_mesh: np.ndarray,
    f_mesh,
    centers: np.ndarray,
    radii: np.ndarray,
    min_angle: float = 28.0,
    target_triangles: int = 200,
):
    """One spherical panel per face, from centres and radii.

    Kept for callers that only have (centre, radius). Prefer
    `panels_from_spheres`, which takes (A, B, C) and can therefore tell a plane
    from a very large sphere.
    """
    all_V, all_F = [], []
    offset = 0
    skipped = 0
    for fi, face in enumerate(f_mesh):
        face = np.asarray(face, dtype=np.int32)
        r = abs(float(radii[fi]))
        if not np.isfinite(r) or r <= 1e-12:
            skipped += 1
            continue
        Vi, Fi = spherical_panel_from_loop(v_mesh[face], centers[fi], r,
                                            min_angle=min_angle,
                                            target_triangles=target_triangles)
        if Fi is None:
            skipped += 1
            continue
        all_V.append(Vi)
        all_F.append(Fi + offset)
        offset += len(Vi)
    if not all_V:
        raise RuntimeError("no panel could be built: every face degenerated")
    if skipped:
        print(f"  spherical panels: skipped {skipped} degenerate face(s)")
    return np.concatenate(all_V, axis=0), np.concatenate(all_F, axis=0)


def sphere_centers_radii_from_params(A: np.ndarray, B: np.ndarray, C: np.ndarray):
    """Convert algebraic sphere params (A, B, C) to (centers, radii).

    The sphere equation is  A‖v‖² - B·v + C = 0  (A ≠ 0).
    center = B / (2A),   radius = √(‖B‖²/(4A²) - C/A).
    """
    centers = B.reshape(-1, 3) / (2 * A[:, None])
    r2 = np.einsum("ij,ij->i", centers, centers) - C / A
    radii = np.sqrt(np.maximum(r2, 0))
    return centers, radii
