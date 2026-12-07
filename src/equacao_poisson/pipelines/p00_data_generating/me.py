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
        n_campos = int(params.get('n_campos', 2))

        cfg = params.get('nao_linearidade', {})

        lam = float(cfg.get('lambda', 0.0))
        max_iteracoes = int(cfg.get('max_iteracoes', 50))
        tolerancia = float(cfg.get('tolerancia', 1e-8))

        alpha = float(
            params.get('acoplamento', {}).get('alpha', 0.0)
        )

        Lx = d['xmax'] - d['xmin']
        Ly = d['ymax'] - d['ymin']

        if metodo != 'fourier_dst':
            raise ValueError("Método espectral inválido.")

        if n_campos != 2:
            raise ValueError("O sistema deve possuir dois campos.")

        if N < 2 or Lx <= 0 or Ly <= 0:
            raise ValueError("Malha ou domínio inválido.")

        if not np.isfinite(lam) or lam < 0:
            raise ValueError("Lambda deve ser finito e >= 0.")

        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("Alpha deve ser finito e >= 0.")

        if (
            max_iteracoes < 1
            or not np.isfinite(tolerancia)
            or tolerancia <= 0
        ):
            raise ValueError("Parâmetros de convergência inválidos.")

        chave = (
            N,
            d['xmin'],
            d['xmax'],
            d['ymin'],
            d['ymax'],
            alpha
        )

        m = (N - 1)**2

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

            I = np.eye(N - 1)

            A = (
                np.kron(I, D2x)
                + np.kron(D2y, I)
            )

            I2 = np.eye(m)

            B = A - alpha * I2

            A_acoplado = np.block([
                [B, alpha * I2],
                [alpha * I2, B]
            ])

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
                'A_acoplado': A_acoplado,
                'autovalores': autovalores,
                'mask_bc': mask_bc,
            }

            print(
                f"Método espectral Fourier DST | "
                f"Sistema acoplado | "
                f"N = {N} | "
                f"Campos = {n_campos} | "
                f"Pontos por campo = {(N + 1)**2} | "
                f"Incógnitas = {2 * m} | "
                f"dx = {Lx / N:.4f} | "
                f"dy = {Ly / N:.4f} | "
                f"Alpha = {alpha:.2e}"
            )

        x = self.cache['x']
        y = self.cache['y']

        Xg = self.cache['Xg']
        Yg = self.cache['Yg']

        Dx = self.cache['Dx']
        Dy = self.cache['Dy']

        D2x = self.cache['D2x']
        D2y = self.cache['D2y']

        A_acoplado = self.cache['A_acoplado']
        autovalores = self.cache['autovalores']
        mask_bc = self.cache['mask_bc']

        rho = np.asarray(
            densidade_carga(Xg, Yg),
            dtype=np.float64
        )

        if rho.shape != (2, N + 1, N + 1):
            raise ValueError("Dimensão inválida das densidades.")

        g = np.broadcast_to(
            np.asarray(
                condicao_contorno(Xg, Yg),
                dtype=np.float64
            ),
            rho.shape
        )

        if not np.isfinite(rho).all():
            raise ValueError("Densidades contêm NaN ou infinito.")

        if not np.isfinite(g).all():
            raise ValueError("Contorno contém NaN ou infinito.")

        if np.any(g[:, mask_bc] != 0):
            raise ValueError(
                "Fourier DST exige contorno de Dirichlet homogêneo."
            )

        rho1_int = rho[0, 1:-1, 1:-1]
        rho2_int = rho[1, 1:-1, 1:-1]

        rho1_hat = dstn(
            rho1_int,
            type=1,
            norm='ortho'
        )

        rho2_hat = dstn(
            rho2_int,
            type=1,
            norm='ortho'
        )

        phi_soma_hat = (
            rho1_hat + rho2_hat
        ) / autovalores

        phi_diferenca_hat = (
            rho1_hat - rho2_hat
        ) / (autovalores + 2.0 * alpha)

        phi1_int = idstn(
            0.5 * (phi_soma_hat + phi_diferenca_hat),
            type=1,
            norm='ortho'
        )

        phi2_int = idstn(
            0.5 * (phi_soma_hat - phi_diferenca_hat),
            type=1,
            norm='ortho'
        )

        phi_flat = np.concatenate([
            phi1_int.ravel(order="F"),
            phi2_int.ravel(order="F")
        ])

        rhs = -np.concatenate([
            rho1_int.ravel(order="F"),
            rho2_int.ravel(order="F")
        ])

        iteracoes = 0
        convergiu = True

        if lam > 0:

            convergiu = False

            for k in range(max_iteracoes + 1):

                F = (
                    A_acoplado @ phi_flat
                    - lam * phi_flat**3
                    - rhs
                )

                if not np.isfinite(F).all():
                    raise RuntimeError("Resíduo não linear inválido.")

                if np.max(np.abs(F)) <= tolerancia:
                    convergiu = True
                    break

                if k == max_iteracoes:
                    break

                J = A_acoplado.copy()

                J[np.diag_indices_from(J)] -= (
                    3.0 * lam * phi_flat**2
                )

                delta = solve(
                    J,
                    -F,
                    assume_a='sym'
                )

                phi_flat += delta
                iteracoes += 1

            if not convergiu:
                raise RuntimeError(
                    f"Newton-Raphson não convergiu após "
                    f"{max_iteracoes} iterações. "
                    f"Lambda = {lam:.2e} | "
                    f"Alpha = {alpha:.2e} | "
                    f"Resíduo = {np.max(np.abs(F)):.2e}"
                )

        phi1_int = phi_flat[:m].reshape(
            (N - 1, N - 1),
            order="F"
        )

        phi2_int = phi_flat[m:].reshape(
            (N - 1, N - 1),
            order="F"
        )

        phi = np.zeros_like(rho)

        phi[0, 1:-1, 1:-1] = phi1_int
        phi[1, 1:-1, 1:-1] = phi2_int

        if not np.isfinite(phi).all():
            raise ValueError("Potenciais contêm NaN ou infinito.")

        laplaciano_phi1 = (
            D2x @ phi1_int
            + phi1_int @ D2y.T
        )

        laplaciano_phi2 = (
            D2x @ phi2_int
            + phi2_int @ D2y.T
        )

        residuo_grid1 = (
            laplaciano_phi1
            - lam * phi1_int**3
            - alpha * (phi1_int - phi2_int)
            + rho1_int
        )

        residuo_grid2 = (
            laplaciano_phi2
            - lam * phi2_int**3
            - alpha * (phi2_int - phi1_int)
            + rho2_int
        )

        residuo1 = float(np.max(np.abs(residuo_grid1)))
        residuo2 = float(np.max(np.abs(residuo_grid2)))

        residuo = max(residuo1, residuo2)

        Ex = np.zeros_like(phi)
        Ey = np.zeros_like(phi)

        for i, phi_int in enumerate([phi1_int, phi2_int]):

            Ex[i, :, 1:-1] = -(Dx @ phi_int)
            Ey[i, 1:-1, :] = -(phi_int @ Dy.T)

        erro_contorno_campos = np.max(
            np.abs(phi[:, mask_bc] - g[:, mask_bc]),
            axis=1
        )

        erro_contorno = float(
            np.max(erro_contorno_campos)
        )

        return dict(
            x=x,
            y=y,
            Xg=Xg,
            Yg=Yg,

            phi=phi,
            rho=rho,

            residuo=residuo,
            residuos_campos=np.array([residuo1, residuo2]),

            N=N,
            dominio=d,
            n_campos=n_campos,

            campo_x=Ex,
            campo_y=Ey,

            erro_contorno=erro_contorno,
            erros_contorno_campos=erro_contorno_campos,

            lambda_nao_linear=lam,
            alpha_acoplamento=alpha,

            iteracoes=iteracoes,
            convergiu=convergiu,
        )