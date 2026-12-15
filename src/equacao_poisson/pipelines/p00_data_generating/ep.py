import numpy as np
from scipy.integrate import trapezoid
from tqdm import tqdm
from .me import PoissonSpectral2D


class PoissonEletrostatico:

    def __init__(self, device='cpu'):
        self.device = device
        self.solver = PoissonSpectral2D(device=device)

    def resolve(self, densidade_carga, condicao_contorno, params):

        N = int(params['N'])
        dominio = params['dominio']
        metodo = params.get('metodo', 'fourier_dst')

        cfg = params['nao_linearidade']

        metodo_iterativo = cfg['metodo_iterativo']
        lam = float(cfg['lambda'])
        relaxacao = float(cfg['relaxacao'])

        if metodo_iterativo not in ('picard', 'newton_raphson'):
            raise ValueError(f"Método iterativo inválido: {metodo_iterativo}")

        dx = (dominio['xmax'] - dominio['xmin']) / N
        dy = (dominio['ymax'] - dominio['ymin']) / N

        if callable(densidade_carga):
            densidade_carga = [densidade_carga]

        n_cargas = len(densidade_carga)

        if n_cargas == 0:
            raise ValueError("Nenhuma distribuição de carga fornecida.")

        if callable(condicao_contorno):
            condicao_contorno = [condicao_contorno] * n_cargas

        if len(condicao_contorno) != n_cargas:
            raise ValueError("Quantidade de condições de contorno inválida.")

        tolerancias = params.get('tolerancias', {})

        tol_residuo = tolerancias.get(
            'residuo_poisson_relativo', 1e-2
        )

        tol_contorno = tolerancias.get(
            'erro_contorno_absoluto', 1e-6
        )

        eps = 1e-12

        potenciais = []
        cargas = []
        residuos = []
        campos_x = []
        campos_y = []
        diagnosticos = []

        for i, (rho, bc) in enumerate(
            tqdm(
                zip(densidade_carga, condicao_contorno),
                total=n_cargas,
                desc=f"Simulações Fourier | {metodo_iterativo if lam > 0 else 'linear'}",
                unit="sim",
                ncols=100
            )
        ):

            solucao = self.solver.solve(rho, bc, params)

            phi = solucao['phi']
            rho_grid = solucao['rho']

            x = solucao['x']
            y = solucao['y']

            Xg = solucao['Xg']
            Yg = solucao['Yg']

            Ex = solucao['campo_x']
            Ey = solucao['campo_y']

            residuo_max = float(solucao['residuo'])
            erro_contorno = float(solucao['erro_contorno'])

            iteracoes = solucao['iteracoes']
            convergiu = solucao['convergiu']

            if any(
                v.shape != (N + 1, N + 1)
                for v in (phi, rho_grid, Ex, Ey)
            ):
                raise ValueError(f"Dimensão inválida na carga {i}.")

            if not all(
                np.isfinite(v).all()
                for v in (
                    phi, rho_grid, Ex, Ey,
                    residuo_max, erro_contorno
                )
            ):
                raise ValueError(
                    f"Solução contém NaN ou infinito na carga {i}."
                )

            carga_liquida = trapezoid(
                trapezoid(rho_grid, dx=dy, axis=1),
                dx=dx
            )

            carga_absoluta = trapezoid(
                trapezoid(np.abs(rho_grid), dx=dy, axis=1),
                dx=dx
            )

            indice_neutralidade = (
                abs(carga_liquida) / carga_absoluta
                if carga_absoluta > eps else np.nan
            )

            dipolo_x = trapezoid(
                trapezoid(Xg * rho_grid, dx=dy, axis=1),
                dx=dx
            )

            dipolo_y = trapezoid(
                trapezoid(Yg * rho_grid, dx=dy, axis=1),
                dx=dx
            )

            dipolo_modulo = np.hypot(dipolo_x, dipolo_y)

            quadrupolo_xx = trapezoid(
                trapezoid(
                    (Xg**2 - Yg**2) * rho_grid,
                    dx=dy,
                    axis=1
                ),
                dx=dx
            )

            quadrupolo_yy = -quadrupolo_xx

            quadrupolo_xy = trapezoid(
                trapezoid(
                    2 * Xg * Yg * rho_grid,
                    dx=dy,
                    axis=1
                ),
                dx=dx
            )

            E_modulo = np.hypot(Ex, Ey)

            energia = 0.5 * trapezoid(
                trapezoid(rho_grid * phi, dx=dy, axis=1),
                dx=dx
            )

            energia_nao_linear = 0.25 * lam * trapezoid(
                trapezoid(phi**4, dx=dy, axis=1),
                dx=dx
            )

            energia_campo = 0.5 * trapezoid(
                trapezoid(E_modulo**2, dx=dy, axis=1),
                dx=dx
            )

            funcional_energia = (
                energia_campo
                + energia_nao_linear
                - 2.0 * energia
            )

            rho_max = np.max(np.abs(rho_grid))
            phi_max = np.max(np.abs(phi))
            campo_max = np.max(E_modulo)

            termo_cubico_max = lam * phi_max**3

            residuo_relativo = residuo_max / max(rho_max, eps)

            solucao_valida = bool(
                convergiu
                and residuo_relativo <= tol_residuo
                and erro_contorno <= tol_contorno
            )

            diagnosticos.append({
                'carga_id': i,

                'carga_liquida': float(carga_liquida),
                'carga_absoluta': float(carga_absoluta),
                'indice_neutralidade': float(indice_neutralidade),

                'dipolo_x': float(dipolo_x),
                'dipolo_y': float(dipolo_y),
                'dipolo_modulo': float(dipolo_modulo),

                'quadrupolo_xx': float(quadrupolo_xx),
                'quadrupolo_yy': float(quadrupolo_yy),
                'quadrupolo_xy': float(quadrupolo_xy),

                'densidade_maxima': float(rho_max),
                'potencial_maximo': float(phi_max),
                'campo_maximo': float(campo_max),

                'energia_eletrostatica': float(energia),
                'energia_campo': float(energia_campo),
                'energia_nao_linear': float(energia_nao_linear),
                'funcional_energia': float(funcional_energia),

                'lambda_nao_linear': lam,
                'metodo_iterativo': metodo_iterativo,
                'relaxacao': relaxacao,
                'termo_cubico_maximo': float(termo_cubico_max),
                'iteracoes': int(iteracoes),
                'convergiu': bool(convergiu),

                'residuo_maximo': residuo_max,
                'residuo_relativo': float(residuo_relativo),
                'erro_contorno': erro_contorno,

                'solucao_valida': solucao_valida,
            })

            potenciais.append(phi)
            cargas.append(rho_grid)
            residuos.append(residuo_max)
            campos_x.append(Ex)
            campos_y.append(Ey)

            if not solucao_valida:
                tqdm.write(
                    f"[AVISO] Carga {i} | "
                    f"Método: {metodo_iterativo} | "
                    f"Iterações: {iteracoes} | "
                    f"Resíduo relativo: {residuo_relativo:.2e} | "
                    f"Erro contorno: {erro_contorno:.2e}"
                )

        n_validas = sum(
            d['solucao_valida'] for d in diagnosticos
        )

        media_iteracoes = np.mean([
            d['iteracoes'] for d in diagnosticos
        ])

        print(f"\nMétodo espectral: {metodo}")
        print(f"Método iterativo: {metodo_iterativo if lam > 0 else 'Não utilizado'}")
        print(f"Grau espectral: {N}")
        print(f"Dispositivo: {self.device}")
        print(f"Espaçamento dx: {dx:.4f}")
        print(f"Espaçamento dy: {dy:.4f}")
        print(f"Lambda: {lam:.2e}")

        if lam > 0 and metodo_iterativo == 'picard':
            print(f"Fator de relaxação: {relaxacao:.4f}")

        print(f"Total de distribuições: {n_cargas}")
        print(f"Média de iterações: {media_iteracoes:.2f}")
        print(f"Soluções válidas: {n_validas}")
        print(f"Soluções sinalizadas: {n_cargas - n_validas}")

        return {
            'potencial': np.stack(potenciais),
            'cargas': np.stack(cargas),
            'residuos': np.array(residuos),

            'campo_x': np.stack(campos_x),
            'campo_y': np.stack(campos_y),

            'diagnosticos': diagnosticos,

            'x': x,
            'y': y,
            'N': N,
            'dominio': dominio,

            'metodo': metodo,
            'dx': dx,
            'dy': dy,

            'lambda_nao_linear': lam,
            'metodo_iterativo': metodo_iterativo,
            'relaxacao': relaxacao,
            'media_iteracoes': float(media_iteracoes),

            'n_cargas': n_cargas,
            'n_validas': n_validas,
            'n_invalidas': n_cargas - n_validas,
        }