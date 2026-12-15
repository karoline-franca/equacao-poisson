import numpy as np
from scipy.linalg import solve
from scipy.fft import dstn, idstn


class PoissonSpectral2D:

    def __init__(self, device='cpu'):
        self.device = device
        self.cache = None

    def solve(self, densidade_carga, condicao_contorno, params):

        N = int(params['N'])
        d = params['dominio']

        metodo = params.get('metodo', 'fourier_dst')
        cfg = params['nao_linearidade']

        metodo_iterativo = cfg['metodo_iterativo']

        lam = float(cfg['lambda'])
        max_iteracoes = int(cfg['max_iteracoes'])
        tolerancia = float(cfg['tolerancia'])
        relaxacao = float(cfg['relaxacao'])

        Lx = d['xmax'] - d['xmin']
        Ly = d['ymax'] - d['ymin']

        if metodo != 'fourier_dst':
            raise ValueError("Método espectral inválido.")

        if metodo_iterativo not in ('picard', 'newton_raphson'):
            raise ValueError("Método iterativo inválido.")

        if N < 2 or Lx <= 0 or Ly <= 0:
            raise ValueError("Malha ou domínio inválido.")

        if not np.isfinite(lam) or lam < 0:
            raise ValueError("Lambda deve ser finito e >= 0.")

        if (
            max_iteracoes < 1
            or not np.isfinite(tolerancia)
            or tolerancia <= 0
        ):
            raise ValueError("Parâmetros de convergência inválidos.")

        if metodo_iterativo == 'picard':
            if not np.isfinite(relaxacao) or not 0 < relaxacao <= 1:
                raise ValueError("Fator de relaxação inválido.")

        chave = (
            N,
            d['xmin'],
            d['xmax'],
            d['ymin'],
            d['ymax'],
            metodo_iterativo,
            lam > 0
        )

        if self.cache is None or self.cache['chave'] != chave:

            x = np.linspace(d['xmin'], d['xmax'], N + 1)
            y = np.linspace(d['ymin'], d['ymax'], N + 1)

            Xg, Yg = np.meshgrid(x, y, indexing="ij")

            j = np.arange(1, N)
            k = np.arange(1, N)

            S = np.sqrt(2.0 / N) * np.sin(
                np.pi * np.outer(j, k) / N
            )

            kx = np.pi * k / Lx
            ky = np.pi * k / Ly

            D2x = -(S * kx**2) @ S.T
            D2y = -(S * ky**2) @ S.T

            A = None

            if lam > 0 and metodo_iterativo == 'newton_raphson':

                I = np.eye(N - 1)

                A = (
                    np.kron(I, D2x)
                    + np.kron(D2y, I)
                )

            autovalores = (
                kx[:, None]**2
                + ky[None, :]**2
            )

            pontos = np.arange(N + 1)

            C = np.sqrt(2.0 / N) * np.cos(
                np.pi * np.outer(pontos, k) / N
            )

            Dx = (C * kx) @ S.T
            Dy = (C * ky) @ S.T

            mask_bc = np.zeros(
                (N + 1, N + 1),
                dtype=bool
            )

            mask_bc[[0, -1], :] = True
            mask_bc[:, [0, -1]] = True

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
                'A': A,
                'autovalores': autovalores,
                'mask_bc': mask_bc,
            }

            print(
                f"Método espectral Fourier DST | "
                f"Método iterativo = {metodo_iterativo if lam > 0 else 'linear'} | "
                f"Lambda = {lam:.2e} | "
                f"N = {N} | "
                f"Pontos = {(N + 1)**2} | "
                f"dx = {Lx / N:.4f} | "
                f"dy = {Ly / N:.4f}"
            )

        x = self.cache['x']
        y = self.cache['y']

        Xg = self.cache['Xg']
        Yg = self.cache['Yg']

        Dx = self.cache['Dx']
        Dy = self.cache['Dy']

        D2x = self.cache['D2x']
        D2y = self.cache['D2y']

        A = self.cache['A']
        autovalores = self.cache['autovalores']
        mask_bc = self.cache['mask_bc']

        rho = np.asarray(
            densidade_carga(Xg, Yg),
            dtype=np.float64
        )

        if rho.shape != Xg.shape:
            raise ValueError("Dimensão inválida da densidade.")

        g = np.broadcast_to(
            np.asarray(
                condicao_contorno(Xg, Yg),
                dtype=np.float64
            ),
            rho.shape
        )

        if not np.isfinite(rho).all():
            raise ValueError("Densidade contém NaN ou infinito.")

        if not np.isfinite(g).all():
            raise ValueError("Contorno contém NaN ou infinito.")

        if np.any(g[mask_bc] != 0):
            raise ValueError(
                "Fourier DST exige contorno de Dirichlet homogêneo."
            )

        rho_int = rho[1:-1, 1:-1]

        rho_hat = dstn(
            rho_int,
            type=1,
            norm='ortho'
        )

        phi_int = idstn(
            rho_hat / autovalores,
            type=1,
            norm='ortho'
        )

        iteracoes = 0
        convergiu = True

        if lam > 0:

            convergiu = False

            for k in range(max_iteracoes + 1):

                F = (
                    D2x @ phi_int
                    + phi_int @ D2y.T
                    - lam * phi_int**3
                    + rho_int
                )

                if not np.isfinite(F).all():
                    raise RuntimeError(
                        f"Resíduo não linear inválido: {metodo_iterativo} | "
                        f"Iteração: {k} | "
                        f"Lambda: {lam:.2e} | "
                        f"Relaxação: {relaxacao:.4f} | "
                        f"Potencial máximo: {np.max(np.abs(phi_int)):.2e}"
                    )

                residuo = np.max(np.abs(F))

                if residuo <= tolerancia:
                    convergiu = True
                    break

                if k == max_iteracoes:
                    break

                if metodo_iterativo == 'newton_raphson':

                    phi_flat = phi_int.ravel(order="F")
                    F_flat = F.ravel(order="F")

                    J = A.copy()

                    J[np.diag_indices_from(J)] -= (
                        3.0 * lam * phi_flat**2
                    )

                    delta = solve(
                        J,
                        -F_flat,
                        assume_a='sym'
                    )

                    phi_int = (
                        phi_flat + delta
                    ).reshape(
                        (N - 1, N - 1),
                        order="F"
                    )

                elif metodo_iterativo == 'picard':

                    rhs = rho_int - lam * phi_int**3

                    rhs_hat = dstn(
                        rhs,
                        type=1,
                        norm='ortho'
                    )

                    phi_novo = idstn(
                        rhs_hat / autovalores,
                        type=1,
                        norm='ortho'
                    )

                    phi_int = (
                        (1.0 - relaxacao) * phi_int
                        + relaxacao * phi_novo
                    )

                iteracoes += 1

            if not convergiu:
                raise RuntimeError(
                    f"{metodo_iterativo} não convergiu após "
                    f"{max_iteracoes} iterações. "
                    f"Lambda = {lam:.2e} | "
                    f"Resíduo = {residuo:.2e}"
                )

        phi = np.zeros_like(rho)
        phi[1:-1, 1:-1] = phi_int

        if not np.isfinite(phi).all():
            raise ValueError("Potencial contém NaN ou infinito.")

        laplaciano_phi = (
            D2x @ phi_int
            + phi_int @ D2y.T
        )

        residuo_grid = (
            laplaciano_phi
            - lam * phi_int**3
            + rho_int
        )

        residuo = np.max(np.abs(residuo_grid))

        Ex = np.zeros_like(phi)
        Ey = np.zeros_like(phi)

        Ex[:, 1:-1] = -(Dx @ phi_int)
        Ey[1:-1, :] = -(phi_int @ Dy.T)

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
            metodo_iterativo=metodo_iterativo,
            relaxacao=relaxacao,
            iteracoes=iteracoes,
            convergiu=convergiu,
        )