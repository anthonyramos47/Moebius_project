"""
Regularisation of the intersection planes, Kilian et al. 2023, "Meshes with
Spherical Faces", Sec. 4.1 (p. 184:8).

The circle in which the spheres (c, r), (c', r') of the faces f, f' across an
edge e = (u, w) meet lies in a plane orthogonal to c - c'. That plane should be
close to the bisector plane of f and f', which contains the edge and
n_e = n + n' (n, n' the consistently oriented face normals). So c - c' should
be orthogonal to both u - w and n_e. In sphere coefficients,
c = B / (2A) gives A_f B_f' - A_f' B_f = 2 A_f A_f' (c' - c), hence

    phi_reg(e) := ( n_e^T ; (u - w)^T ) (A_f B_f' - A_f' B_f),
    E_reg = sum_e |phi_reg(e)|^2              (two residuals per edge)

This is the paper's form: the factor A_f A_f' = 1/(4 r r') weighs an edge by the
inverse product of the radii, and n_e, u - w are left unnormalised.

Jacobian: analytical. n_e and u - w are constants (the vertices are fixed).
Variables: A, B (one sphere per face).
"""

import numpy as np
from hanan.optimization.objective_term import ObjectiveTerm


class SphereReg(ObjectiveTerm):

    def __init__(self):
        super().__init__()
        self.name = "SphereReg"

    def initialize_objective(self, X, var_idx, f1, f2, n_e, d_e):
        """
        Parameters
        ----------
        f1, f2 : (E,) int arrays — the two faces of each interior edge.
        n_e    : (E, 3) n_f1 + n_f2, sum of the face normals.
        d_e    : (E, 3) edge vector u - w.
        """
        self._f1 = np.asarray(f1, dtype=np.int32)
        self._f2 = np.asarray(f2, dtype=np.int32)
        # residual rows: first all n_e rows, then all edge rows
        self._D = np.concatenate([np.asarray(n_e, float), np.asarray(d_e, float)])
        self._vA = np.asarray(var_idx["A"], dtype=np.int32)
        self._vB = np.asarray(var_idx["B"], dtype=np.int32)

        E = len(self._f1)
        self.num_residuals = 2 * E
        f = np.concatenate([self._f1, self._f1])
        g = np.concatenate([self._f2, self._f2])
        self._ff, self._gg = f, g
        r = np.arange(2 * E)
        r3 = np.repeat(r, 3)

        def B_cols(h):
            return self._vB[(3 * h[:, None] + np.arange(3)).ravel()]

        self._rows = np.concatenate([r, r, r3, r3]).astype(np.int32)
        self._cols = np.concatenate([
            self._vA[f], self._vA[g], B_cols(f), B_cols(g),
        ]).astype(np.int32)

    def res(self, X) -> np.ndarray:
        A = X[self._vA]
        B = X[self._vB].reshape(-1, 3)
        f, g = self._ff, self._gg
        w = A[f][:, None] * B[g] - A[g][:, None] * B[f]
        return np.einsum("ij,ij->i", self._D, w)

    def grad(self, X) -> np.ndarray:
        A = X[self._vA]
        B = X[self._vB].reshape(-1, 3)
        f, g = self._ff, self._gg
        D = self._D
        return np.concatenate([
            np.einsum("ij,ij->i", D, B[g]),          # d/dA_f
            -np.einsum("ij,ij->i", D, B[f]),         # d/dA_f'
            (-A[g][:, None] * D).ravel(),            # d/dB_f
            (A[f][:, None] * D).ravel(),             # d/dB_f'
        ])
