"""
Intersection angle of edge-neighbouring face spheres, Kilian et al. 2023,
"Meshes with Spherical Faces", Eq. (9).

For normalised spheres (<B,B> - 4AC = 1) the faces f, f' across an edge e meet
at the angle phi with

    sign(A_f A_f') cos(phi) = <B_f, B_f'> - 2 (A_f' C_f + A_f C_f')   =: p(e)

(their Eq. 5), so

    phi_angle(e, alpha) := p(e)^2 - cos^2(alpha),     E_angle = sum_e phi_angle^2

asks every pair to meet at the angle alpha; alpha = 0 is tangency, the
angle-minimising case. Squaring p accepts either sign, i.e. tangency from
inside or from outside — and, for alpha != 0, the angle pi - alpha as well
as alpha.

oriented=True (not in the paper) drops the square:

    phi_angle(e, alpha) := p(e) - cos(alpha)

so with consistently oriented spheres (as the initial spheres are, A > 0)
only alpha is accepted, not pi - alpha.

Jacobian: analytical.
Variables: A, B, C (one sphere per face).
"""

import numpy as np
from hanan.optimization.objective_term import ObjectiveTerm


class SphereAngle(ObjectiveTerm):

    def __init__(self):
        super().__init__()
        self.name = "SphereAngle"

    def initialize_objective(self, X, var_idx, f1, f2, alpha=0.0, oriented=False):
        """
        Parameters
        ----------
        f1, f2   : (E,) int arrays — the two faces of each interior edge.
        alpha    : target intersection angle, radians (0 = tangent spheres).
        oriented : p - cos(alpha) instead of Eq. (9)'s p^2 - cos^2(alpha).
        """
        self._oriented = bool(oriented)
        self._cos = np.cos(alpha)
        self._f1 = np.asarray(f1, dtype=np.int32)
        self._f2 = np.asarray(f2, dtype=np.int32)
        self._cos2 = np.cos(alpha) ** 2
        self._vA = np.asarray(var_idx["A"], dtype=np.int32)
        self._vB = np.asarray(var_idx["B"], dtype=np.int32)
        self._vC = np.asarray(var_idx["C"], dtype=np.int32)

        E = len(self._f1)
        self.num_residuals = E
        r = np.arange(E)
        r3 = np.repeat(r, 3)

        def B_cols(f):
            return self._vB[(3 * f[:, None] + np.arange(3)).ravel()]

        self._rows = np.concatenate([r, r, r3, r3, r, r]).astype(np.int32)
        self._cols = np.concatenate([
            self._vA[self._f1], self._vA[self._f2],
            B_cols(self._f1), B_cols(self._f2),
            self._vC[self._f1], self._vC[self._f2],
        ]).astype(np.int32)

    def _abc(self, X):
        A = X[self._vA]
        B = X[self._vB].reshape(-1, 3)
        C = X[self._vC]
        f, g = self._f1, self._f2
        return A[f], A[g], B[f], B[g], C[f], C[g]

    @staticmethod
    def _p(Af, Ag, Bf, Bg, Cf, Cg):
        return np.einsum("ij,ij->i", Bf, Bg) - 2.0 * (Ag * Cf + Af * Cg)

    def res(self, X) -> np.ndarray:
        p = self._p(*self._abc(X))
        if self._oriented:
            return p - self._cos
        return p * p - self._cos2

    def grad(self, X) -> np.ndarray:
        Af, Ag, Bf, Bg, Cf, Cg = self._abc(X)
        # d(res)/dp: 2p for Eq. (9), 1 for the oriented form
        p2 = (np.ones_like(Af) if self._oriented
              else 2.0 * self._p(Af, Ag, Bf, Bg, Cf, Cg))
        return np.concatenate([
            p2 * (-2.0 * Cg),                    # d/dA_f
            p2 * (-2.0 * Cf),                    # d/dA_f'
            (p2[:, None] * Bg).ravel(),          # d/dB_f
            (p2[:, None] * Bf).ravel(),          # d/dB_f'
            p2 * (-2.0 * Ag),                    # d/dC_f
            p2 * (-2.0 * Af),                    # d/dC_f'
        ])
