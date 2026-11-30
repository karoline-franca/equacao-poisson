"""
Solver pseudo-espectral Galerkin-Colocação (Chebyshev) para
∇²φ̃ = -ρ̃ em Ω, φ̃ = g̃ em ∂Ω, adimensional.
"""

import numpy as np
from scipy.linalg import lu_factor, lu_solve


class PoissonSpectral2D:

    def __init__(self, device='cpu'):
        self.device = device
        self.cache = None

    def _D2(self, N, a, b):
        """Matrizes de 1ª e 2ª derivadas espectrais em [a,b]."""

        j = np.arange(N + 1)
        xi = np.cos(np.pi * j / N)

        c = np.ones(N + 1)
        c[0] = c[-1] = 2.0
        c *= (-1.0) ** j

        X = np.tile(xi, (N + 1, 1)).T
        dX = X - X.T

        D = np.outer(c, 1.0 / c) / (
            dX + np.eye(N + 1)
        )

        D -= np.diag(D.sum(axis=1))
        D *= 2.0 / (b - a)

        return xi, D, D @ D

    def solve(self, densidade_carga, condicao_contorno, params):

        N = int(params['N'])
        d = params['dominio']

        if N < 2:
            raise ValueError("O grau espectral N deve ser >= 2.")

        if d['xmin'] >= d['xmax']:
            raise ValueError("Domínio inválido no eixo x.")

        if d['ymin'] >= d['ymax']:
            raise ValueError("Domínio inválido no eixo y.")

        chave = (
            N,
            d['xmin'],
            d['xmax'],
            d['ymin'],
            d['ymax']
        )

        if self.cache is None or self.cache['chave'] != chave:

            self.cache = None

            xi_x, Dx, D2x = self._D2(
                N, d['xmin'], d['xmax']
            )

            xi_y, Dy, D2y = self._D2(
                N, d['ymin'], d['ymax']
            )

            x = (
                0.5 * (d['xmin'] + d['xmax'])
                + 0.5 * (d['xmax'] - d['xmin']) * xi_x
            )

            y = (
                0.5 * (d['ymin'] + d['ymax'])
                + 0.5 * (d['ymax'] - d['ymin']) * xi_y
            )

            Xg, Yg = np.meshgrid(x, y, indexing="ij")

            I = np.eye(N + 1)

            Lap = (
                np.kron(I, D2x)
                + np.kron(D2y, I)
            )

            mask_bc = np.zeros(
                (N + 1, N + 1),
                dtype=bool
            )

            mask_bc[[0, -1], :] = True
            mask_bc[:, [0, -1]] = True

            idx_bc = mask_bc.ravel(order="F")

            A = Lap

            A[idx_bc, :] = 0.0
            A[idx_bc, idx_bc] = 1.0

            lu, piv = lu_factor(
                A,
                overwrite_a=True
            )

            self.cache = {
                'chave': chave,
                'x': x,
                'y': y,
                'Xg': Xg,
                'Yg': Yg,
                'Dx': Dx,
                'Dy': Dy,
                'D2x': D2x,
                'D2y': D2y,
                'mask_bc': mask_bc,
                'idx_bc': idx_bc,
                'lu': lu,
                'piv': piv,
            }

            print(
                f"Matrizes espectrais construídas | "
                f"N = {N} | "
                f"Pontos = {(N + 1)**2}"
            )

        x = self.cache['x']
        y = self.cache['y']

        Xg = self.cache['Xg']
        Yg = self.cache['Yg']

        Dx = self.cache['Dx']
        Dy = self.cache['Dy']

        D2x = self.cache['D2x']
        D2y = self.cache['D2y']

        mask_bc = self.cache['mask_bc']
        idx_bc = self.cache['idx_bc']

        lu = self.cache['lu']
        piv = self.cache['piv']

        rho = np.asarray(
            densidade_carga(Xg, Yg),
            dtype=np.float64
        )

        g = np.broadcast_to(
            np.asarray(
                condicao_contorno(Xg, Yg),
                dtype=np.float64
            ),
            rho.shape
        )

        if rho.shape != Xg.shape:
            raise ValueError(
                "Dimensão inválida da densidade de carga."
            )

        if not np.isfinite(rho).all():
            raise ValueError(
                "Densidade de carga contém NaN ou infinito."
            )

        if not np.isfinite(g).all():
            raise ValueError(
                "Condição de contorno contém NaN ou infinito."
            )

        f = -rho

        rhs = f.ravel(order="F").copy()
        g_flat = g.ravel(order="F")

        rhs[idx_bc] = g_flat[idx_bc]

        phi_flat = lu_solve(
            (lu, piv),
            rhs
        )

        phi = phi_flat.reshape(
            (N + 1, N + 1),
            order="F"
        )

        if not np.isfinite(phi).all():
            raise ValueError(
                "Potencial contém NaN ou infinito."
            )

        laplaciano_phi = (
            D2x @ phi
            + phi @ D2y.T
        )

        residuo_grid = laplaciano_phi + rho

        residuo = np.max(
            np.abs(residuo_grid[~mask_bc])
        )

        Ex = -(Dx @ phi)
        Ey = -(phi @ Dy.T)

        erro_contorno = np.max(
            np.abs(phi[mask_bc] - g[mask_bc])
        )

        return dict(
            x=x,
            y=y,
            Xg=Xg,
            Yg=Yg,

            phi=phi,
            rho=rho,

            residuo=residuo,

            N=N,
            dominio=d,

            campo_x=Ex,
            campo_y=Ey,

            erro_contorno=erro_contorno,
        )