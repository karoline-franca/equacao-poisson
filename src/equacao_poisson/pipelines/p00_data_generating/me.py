"""
Solver pseudo-espectral Galerkin-Colocação (Chebyshev) para
∇²φ̃ = -ρ̃ em Ω, φ̃ = g̃ em ∂Ω, adimensional.
"""

import numpy as np


class PoissonSpectral2D:

    def __init__(self, device='cpu'):
        self.device = device

    def _D2(self, N, a, b):
        """Matriz de 2ª derivada espectral em [a,b]."""
        j = np.arange(N + 1)
        xi = np.cos(np.pi * j / N)

        c = np.ones(N + 1)
        c[0] = c[-1] = 2.0
        c *= (-1.0) ** j

        X = np.tile(xi, (N + 1, 1)).T
        dX = X - X.T
        D = np.outer(c, 1.0 / c) / (dX + np.eye(N + 1))
        D -= np.diag(D.sum(axis=1))
        D *= 2.0 / (b - a)

        return xi, D @ D

    def solve(self, densidade_carga, condicao_contorno, params):
        N = int(params['N'])
        d = params['dominio']

        xi_x, D2x = self._D2(N, d['xmin'], d['xmax'])
        xi_y, D2y = self._D2(N, d['ymin'], d['ymax'])

        x = 0.5 * (d['xmin'] + d['xmax']) + 0.5 * (d['xmax'] - d['xmin']) * xi_x
        y = 0.5 * (d['ymin'] + d['ymax']) + 0.5 * (d['ymax'] - d['ymin']) * xi_y

        Xg, Yg = np.meshgrid(x, y, indexing="ij")

        rho = densidade_carga(Xg, Yg)
        g   = condicao_contorno(Xg, Yg)

        f = -rho
        f_flat = f.ravel(order="F")
        g_flat = g.ravel(order="F")

        I   = np.eye(N + 1)
        Lap = np.kron(D2x, I) + np.kron(I, D2y)

        mask_bc = np.zeros((N + 1, N + 1), dtype=bool)
        mask_bc[[0, -1], :] = True
        mask_bc[:, [0, -1]] = True
        idx_bc = mask_bc.ravel(order="F")

        A   = Lap.copy()
        rhs = f_flat.copy()
        A[idx_bc, :]      = 0.0
        A[idx_bc, idx_bc] = 1.0
        rhs[idx_bc]       = g_flat[idx_bc]

        phi_flat = np.linalg.solve(A, rhs)
        phi      = phi_flat.reshape((N + 1, N + 1), order="F")

        residuo = np.linalg.norm((Lap @ phi_flat - f_flat)[~idx_bc], ord=np.inf)

        return dict(x=x, y=y, Xg=Xg, Yg=Yg, phi=phi, rho=rho,
                    residuo=residuo, N=N, dominio=d)