"""
Energies of the hexagonal sphere meshes (SHex-meshes), Kilian et al. 2023,
"Meshes with Spherical Faces", Sec. 7 (p. 184:17).

A fixed triangle mesh M = (V, E, F) with unit vertex normals n_i carries one
sphere per vertex, tangent to the surface there: centre c_i = v_i + lam_i n_i,
radius |lam_i|. The variables are

    c    (3 per vertex)   the sphere centres (the mesh of centres)
    lam  (1 per vertex)   the signed radii
    mu   (1 per triangle) slack variables of E_ortho

NormalLine   c_i - v_i - lam_i n_i = 0: the centres on the normal lines, the
             definition c_i = v_i + lam_i n_i of the paper written as an
             energy, so that the centres can be a variable of their own (the
             Laplacian fairness of hanan acts on a variable).
CurvatureSphere
             E_cs = sum_i (lam_i - rho_i)^2, rho_i the signed radius of the
             target curvature sphere.
Ortho        E_ortho: for each triangle t = ijk the unit normal n_c of
             c_i c_j c_k within delta of n_v = (n_i + n_j + n_k) normalised.
             The paper writes <n_c, n_v>^2 - delta^2 - mu_t^2; here, as the
             inequality <n_c, n_v> >= cos(delta),

                 phi_t = <n_c, n_v> - cos(delta) - mu_t^2.

E_fair (Laplacian smoothing of the mesh of centres) is hanan's
LaplacianFairness on the variable c.

Jacobians: analytical.
"""

import numpy as np
from hanan.optimization.objective_term import ObjectiveTerm


class NormalLine(ObjectiveTerm):
    """c_i - v_i - lam_i n_i = 0 (3 residuals per vertex), linear."""

    def __init__(self):
        super().__init__()
        self.name = "NormalLine"

    def initialize_objective(self, X, var_idx, V, N):
        self._V = np.asarray(V, float)
        self._N = np.asarray(N, float)
        self._vc = np.asarray(var_idx["c"], dtype=np.int32)
        self._vl = np.asarray(var_idx["lam"], dtype=np.int32)
        n = len(self._V)
        self.num_residuals = 3 * n
        r = np.arange(3 * n)
        self._rows_const = np.concatenate([r, r]).astype(np.int32)
        self._cols_const = np.concatenate([self._vc, np.repeat(self._vl, 3)]).astype(np.int32)
        self._values_const = np.concatenate([np.ones(3 * n), -self._N.ravel()])

    def grad(self, X):
        return None

    def res(self, X):
        c = X[self._vc].reshape(-1, 3)
        lam = X[self._vl]
        return (c - self._V - lam[:, None] * self._N).ravel()


class CurvatureSphere(ObjectiveTerm):
    """E_cs: lam_i - rho_i (1 residual per vertex), linear."""

    def __init__(self):
        super().__init__()
        self.name = "CurvatureSphere"

    def initialize_objective(self, X, var_idx, rho):
        self._rho = np.asarray(rho, float)
        self._vl = np.asarray(var_idx["lam"], dtype=np.int32)
        n = len(self._rho)
        self.num_residuals = n
        self._rows_const = np.arange(n, dtype=np.int32)
        self._cols_const = self._vl.copy()
        self._values_const = np.ones(n)

    def grad(self, X):
        return None

    def res(self, X):
        return X[self._vl] - self._rho


class Ortho(ObjectiveTerm):
    """E_ortho: <n_c, n_v> - cos(delta) - mu_t^2 (1 residual per triangle)."""

    def __init__(self):
        super().__init__()
        self.name = "Ortho"

    def initialize_objective(self, X, var_idx, F, n_v, delta):
        """
        F     : (nt, 3) triangles of M.
        n_v   : (nt, 3) unit normals (n_i + n_j + n_k) / |...|.
        delta : angle threshold, radians.
        """
        self._F = np.asarray(F, dtype=np.int32)
        self._nv = np.asarray(n_v, float)
        self._cos = np.cos(delta)
        vc = np.asarray(var_idx["c"], dtype=np.int32).reshape(-1, 3)
        self._vm = np.asarray(var_idx["mu"], dtype=np.int32)
        self._vc = vc
        nt = len(self._F)
        self.num_residuals = nt
        r3 = np.repeat(np.arange(nt), 3)
        self._rows = np.concatenate([r3, r3, r3, np.arange(nt)]).astype(np.int32)
        self._cols = np.concatenate([vc[self._F[:, 0]].ravel(), vc[self._F[:, 1]].ravel(),
                                     vc[self._F[:, 2]].ravel(), self._vm]).astype(np.int32)

    def _geometry(self, X):
        c = X[self._vc.ravel()].reshape(-1, 3)
        ci, cj, ck = c[self._F[:, 0]], c[self._F[:, 1]], c[self._F[:, 2]]
        e1, e2 = cj - ci, ck - ci
        N = np.cross(e1, e2)
        L = np.maximum(np.linalg.norm(N, axis=1), 1e-300)
        return e1, e2, N / L[:, None], L

    def res(self, X):
        _, _, n_c, _ = self._geometry(X)
        mu = X[self._vm]
        return np.einsum("ij,ij->i", n_c, self._nv) - self._cos - mu * mu

    def grad(self, X):
        e1, e2, n_c, L = self._geometry(X)
        a = self._nv
        # d<n_c, a>/dN = (a - n_c <n_c, a>) / |N|, N = e1 x e2
        g = (a - n_c * np.einsum("ij,ij->i", n_c, a)[:, None]) / L[:, None]
        d_j = np.cross(e2, g)                  # <g, de1 x e2> = <e2 x g, de1>
        d_k = np.cross(g, e1)                  # <g, e1 x de2> = <g x e1, de2>
        d_i = -d_j - d_k
        mu = X[self._vm]
        return np.concatenate([d_i.ravel(), d_j.ravel(), d_k.ravel(), -2.0 * mu])

    def angles(self, X):
        """Angle (deg) between n_c and n_v per triangle."""
        _, _, n_c, _ = self._geometry(X)
        c = np.clip(np.einsum("ij,ij->i", n_c, self._nv), -1.0, 1.0)
        return np.degrees(np.arccos(c))
