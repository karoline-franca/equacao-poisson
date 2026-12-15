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
        n_campos = int(params.get('n_campos', 2))

        dx = (dominio['xmax'] - dominio['xmin']) / N
        dy = (dominio['ymax'] - dominio['ymin']) / N

        if n_campos != 2:
            raise ValueError("O sistema deve possuir dois campos.")

        if callable(densidade_carga):
            densidade_carga = [densidade_carga]

        n_cargas = len(densidade_carga)

        if n_cargas == 0:
            raise ValueError("Nenhum sistema de cargas fornecido.")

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

        cfg = params['nao_linearidade']
        lam = float(cfg['lambda'])
        metodo_iterativo = cfg['metodo_iterativo']
        relaxacao = float(cfg['relaxacao'])

        if metodo_iterativo not in ('picard', 'newton_raphson'):
            raise ValueError("Método iterativo inválido.")

        metodo_executado = metodo_iterativo if lam > 0 else 'linear'

        alpha = float(params['acoplamento']['alpha'])

        eps = 1e-12

        potenciais = []
        cargas = []
        residuos = []
        residuos_campos = []
        campos_x = []
        campos_y = []
        diagnosticos = []

        for i, (rho, bc) in enumerate(
            tqdm(
                zip(densidade_carga, condicao_contorno),
                total=n_cargas,
                desc=f"Simulações Fourier acopladas | {metodo_executado}",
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

            residuo_individual = np.asarray(
                solucao['residuos_campos']
            )

            erro_contorno_individual = np.asarray(
                solucao['erros_contorno_campos']
            )

            iteracoes = solucao['iteracoes']
            convergiu = solucao['convergiu']

            if any(
                v.shape != (n_campos, N + 1, N + 1)
                for v in (phi, rho_grid, Ex, Ey)
            ):
                raise ValueError(f"Dimensão inválida no sistema {i}.")

            if not all(
                np.isfinite(v).all()
                for v in (
                    phi, rho_grid, Ex, Ey,
                    residuo_max, erro_contorno,
                    residuo_individual,
                    erro_contorno_individual
                )
            ):
                raise ValueError(
                    f"Solução contém NaN ou infinito no sistema {i}."
                )

            carga_liquida = trapezoid(
                trapezoid(rho_grid, dx=dy, axis=-1),
                dx=dx,
                axis=-1
            )

            carga_absoluta = trapezoid(
                trapezoid(np.abs(rho_grid), dx=dy, axis=-1),
                dx=dx,
                axis=-1
            )

            indice_neutralidade = np.divide(
                np.abs(carga_liquida),
                carga_absoluta,
                out=np.full(n_campos, np.nan),
                where=carga_absoluta > eps
            )

            dipolo_x = trapezoid(
                trapezoid(Xg * rho_grid, dx=dy, axis=-1),
                dx=dx,
                axis=-1
            )

            dipolo_y = trapezoid(
                trapezoid(Yg * rho_grid, dx=dy, axis=-1),
                dx=dx,
                axis=-1
            )

            dipolo_modulo = np.hypot(dipolo_x, dipolo_y)

            quadrupolo_xx = trapezoid(
                trapezoid(
                    (Xg**2 - Yg**2) * rho_grid,
                    dx=dy,
                    axis=-1
                ),
                dx=dx,
                axis=-1
            )

            quadrupolo_yy = -quadrupolo_xx

            quadrupolo_xy = trapezoid(
                trapezoid(
                    2 * Xg * Yg * rho_grid,
                    dx=dy,
                    axis=-1
                ),
                dx=dx,
                axis=-1
            )

            E_modulo = np.hypot(Ex, Ey)

            energia = 0.5 * trapezoid(
                trapezoid(rho_grid * phi, dx=dy, axis=-1),
                dx=dx,
                axis=-1
            )

            energia_nao_linear = 0.25 * lam * trapezoid(
                trapezoid(phi**4, dx=dy, axis=-1),
                dx=dx,
                axis=-1
            )

            energia_campo = 0.5 * trapezoid(
                trapezoid(E_modulo**2, dx=dy, axis=-1),
                dx=dx,
                axis=-1
            )

            energia_acoplamento = 0.5 * alpha * trapezoid(
                trapezoid(
                    (phi[0] - phi[1])**2,
                    dx=dy,
                    axis=-1
                ),
                dx=dx,
                axis=-1
            )

            funcional_energia = (
                np.sum(energia_campo)
                + np.sum(energia_nao_linear)
                + energia_acoplamento
                - 2.0 * np.sum(energia)
            )

            rho_max = np.max(
                np.abs(rho_grid), axis=(1, 2)
            )

            phi_max = np.max(
                np.abs(phi), axis=(1, 2)
            )

            campo_max = np.max(
                E_modulo, axis=(1, 2)
            )

            termo_cubico_max = lam * phi_max**3

            termo_acoplamento_max = alpha * np.max(
                np.abs(phi[0] - phi[1])
            )

            diferenca_potenciais_max = np.max(
                np.abs(phi[0] - phi[1])
            )

            escala_residuo = max(
                float(np.max(rho_max)), eps
            )

            residuo_relativo_campos = (
                residuo_individual / escala_residuo
            )

            residuo_relativo = float(
                np.max(residuo_relativo_campos)
            )

            campos_validos = (
                convergiu
                & (residuo_relativo_campos <= tol_residuo)
                & (erro_contorno_individual <= tol_contorno)
            )

            solucao_valida = bool(
                np.all(campos_validos)
            )

            diagnosticos.append({
                'carga_id': i,

                'carga_liquida': carga_liquida.tolist(),
                'carga_absoluta': carga_absoluta.tolist(),
                'indice_neutralidade': indice_neutralidade.tolist(),

                'dipolo_x': dipolo_x.tolist(),
                'dipolo_y': dipolo_y.tolist(),
                'dipolo_modulo': dipolo_modulo.tolist(),

                'quadrupolo_xx': quadrupolo_xx.tolist(),
                'quadrupolo_yy': quadrupolo_yy.tolist(),
                'quadrupolo_xy': quadrupolo_xy.tolist(),

                'densidade_maxima': rho_max.tolist(),
                'potencial_maximo': phi_max.tolist(),
                'campo_maximo': campo_max.tolist(),

                'energia_eletrostatica': energia.tolist(),
                'energia_campo': energia_campo.tolist(),
                'energia_nao_linear': energia_nao_linear.tolist(),

                'energia_eletrostatica_total': float(
                    np.sum(energia)
                ),

                'energia_campo_total': float(
                    np.sum(energia_campo)
                ),

                'energia_nao_linear_total': float(
                    np.sum(energia_nao_linear)
                ),

                'energia_acoplamento': float(
                    energia_acoplamento
                ),

                'funcional_energia': float(
                    funcional_energia
                ),

                'lambda_nao_linear': lam,
                'alpha_acoplamento': alpha,
                'metodo_iterativo': metodo_iterativo,
                'metodo_executado': metodo_executado,
                'relaxacao': relaxacao,

                'termo_cubico_maximo': termo_cubico_max.tolist(),

                'termo_acoplamento_maximo': float(
                    termo_acoplamento_max
                ),

                'diferenca_potenciais_maxima': float(
                    diferenca_potenciais_max
                ),

                'iteracoes': int(iteracoes),
                'convergiu': bool(convergiu),

                'residuo_maximo': residuo_max,
                'residuos_campos': residuo_individual.tolist(),

                'residuo_relativo': residuo_relativo,

                'residuos_relativos_campos':
                    residuo_relativo_campos.tolist(),

                'erro_contorno': erro_contorno,

                'erros_contorno_campos':
                    erro_contorno_individual.tolist(),

                'campos_validos': campos_validos.tolist(),
                'solucao_valida': solucao_valida,
            })

            potenciais.append(phi)
            cargas.append(rho_grid)

            residuos.append(residuo_max)
            residuos_campos.append(residuo_individual)

            campos_x.append(Ex)
            campos_y.append(Ey)

            if not solucao_valida:
                tqdm.write(
                    f"[AVISO] Sistema {i} | "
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
        print(f"Método executado: {metodo_executado}")
        if metodo_executado == 'picard':
            print(f"Relaxação: {relaxacao:.4f}")
        print(f"Grau espectral: {N}")
        print(f"Dispositivo: {self.device}")
        print(f"Número de campos: {n_campos}")
        print(f"Espaçamento dx: {dx:.4f}")
        print(f"Espaçamento dy: {dy:.4f}")
        print(f"Lambda: {lam:.2e}")
        print(f"Alpha: {alpha:.2e}")
        print(f"Total de sistemas: {n_cargas}")
        print(f"Total de campos: {n_cargas * n_campos}")
        print(f"Média de iterações: {media_iteracoes:.2f}")
        print(f"Sistemas válidos: {n_validas}")
        print(f"Sistemas sinalizados: {n_cargas - n_validas}")

        return {
            'potencial': np.stack(potenciais),
            'cargas': np.stack(cargas),

            'residuos': np.array(residuos),
            'residuos_campos': np.stack(residuos_campos),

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
            'alpha_acoplamento': alpha,
            'metodo_iterativo': metodo_iterativo,
            'metodo_executado': metodo_executado,
            'relaxacao': relaxacao,

            'media_iteracoes': float(media_iteracoes),

            'n_campos': n_campos,
            'n_cargas': n_cargas,
            'n_validas': n_validas,
            'n_invalidas': n_cargas - n_validas,
        }