"""
Solver pseudo-espectral Galerkin-Colocação (Chebyshev) para
∇²φ̃ - λφ̃³ = -ρ̃ em Ω, φ̃ = g̃ em ∂Ω, adimensional.
"""

import numpy as np
from scipy.linalg import lu_factor, lu_solve, solve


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

        # Parâmetros da não linearidade
        cfg = params.get('nao_linearidade', {})

        lam = float(cfg.get('lambda', 0.0))
        max_iteracoes = int(cfg.get('max_iteracoes', 50))
        tolerancia = float(cfg.get('tolerancia', 1e-8))

        if N < 2:
            raise ValueError("O grau espectral N deve ser >= 2.")

        if d['xmin'] >= d['xmax']:
            raise ValueError("Domínio inválido no eixo x.")

        if d['ymin'] >= d['ymax']:
            raise ValueError("Domínio inválido no eixo y.")

        if not np.isfinite(lam) or lam < 0:
            raise ValueError("Lambda deve ser finito e >= 0.")

        if max_iteracoes < 1 or tolerancia <= 0:
            raise ValueError("Parâmetros de convergência inválidos.")

        chave = (
            N,
            d['xmin'],
            d['xmax'],
            d['ymin'],
            d['ymax']
        )

        # Construção e armazenamento das matrizes espectrais
        if self.cache is None or self.cache['chave'] != chave:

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

            A = (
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
            idx_interior = np.flatnonzero(~idx_bc)

            # Condições de contorno de Dirichlet
            A[idx_bc, :] = 0.0
            A[idx_bc, idx_bc] = 1.0

            lu, piv = lu_factor(A)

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
                'idx_interior': idx_interior,
                'A': A,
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
        idx_interior = self.cache['idx_interior']

        A = self.cache['A']
        lu = self.cache['lu']
        piv = self.cache['piv']

        # Densidade de carga
        rho = np.asarray(
            densidade_carga(Xg, Yg),
            dtype=np.float64
        )

        if rho.shape != Xg.shape:
            raise ValueError(
                "Dimensão inválida da densidade de carga."
            )

        g = np.broadcast_to(
            np.asarray(
                condicao_contorno(Xg, Yg),
                dtype=np.float64
            ),
            rho.shape
        )

        if not np.isfinite(rho).all():
            raise ValueError(
                "Densidade de carga contém NaN ou infinito."
            )

        if not np.isfinite(g).all():
            raise ValueError(
                "Condição de contorno contém NaN ou infinito."
            )

        rhs = -rho.ravel(order="F").copy()
        g_flat = g.ravel(order="F")

        rhs[idx_bc] = g_flat[idx_bc]

        # Solução espectral linear: estimativa inicial
        phi_flat = lu_solve((lu, piv), rhs)

        iteracoes = 0
        convergiu = True

        # Resolução não linear por Newton-Raphson
        if lam > 0:

            convergiu = False

            for k in range(max_iteracoes + 1):

                # Resíduo: F(phi) = A*phi - lambda*phi³ - rhs
                F = A @ phi_flat - rhs

                F[idx_interior] -= (
                    lam * phi_flat[idx_interior]**3
                )

                if not np.isfinite(F).all():
                    raise RuntimeError(
                        "Resíduo não linear contém NaN ou infinito."
                    )

                # Critério de convergência
                if np.max(np.abs(F)) <= tolerancia:
                    convergiu = True
                    break

                if k == max_iteracoes:
                    break

                # Jacobiana: J = A - 3*lambda*diag(phi²)
                J = A.copy()

                J[idx_interior, idx_interior] -= (
                    3.0 * lam * phi_flat[idx_interior]**2
                )

                # Correção de Newton-Raphson
                delta = solve(J, -F)

                phi_flat += delta
                iteracoes += 1

                # Preservação das condições de contorno
                phi_flat[idx_bc] = g_flat[idx_bc]

            if not convergiu:
                raise RuntimeError(
                    f"Newton-Raphson não convergiu após "
                    f"{max_iteracoes} iterações. "
                    f"Lambda = {lam:.2e} | "
                    f"Resíduo = {np.max(np.abs(F)):.2e}"
                )

        phi = phi_flat.reshape(
            (N + 1, N + 1),
            order="F"
        )

        if not np.isfinite(phi).all():
            raise ValueError(
                "Potencial contém NaN ou infinito."
            )

        # Laplaciano espectral
        laplaciano_phi = (
            D2x @ phi
            + phi @ D2y.T
        )

        # Resíduo da equação de Poisson semilinear
        residuo_grid = (
            laplaciano_phi
            - lam * phi**3
            + rho
        )

        residuo = np.max(
            np.abs(residuo_grid[~mask_bc])
        )

        # Campo elétrico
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

            lambda_nao_linear=lam,
            iteracoes=iteracoes,
            convergiu=convergiu,
        )