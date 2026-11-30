"""
Classe para resolver a equação de Poisson 2D (adimensional) usando o método
pseudo-espectral de Galerkin-Colocação com polinômios de Chebyshev.

Sistema: ∇²φ̃ = -ρ̃, φ̃ = g̃ em ∂Ω
"""

import numpy as np
from scipy.integrate import trapezoid
from tqdm import tqdm
from .me import PoissonSpectral2D


class PoissonEletrostatico:
    """
    Resolve ∇²φ̃ = -ρ̃ para uma ou várias distribuições de carga.
    A adimensionalização absorve ε₀ na escala do potencial.
    """

    def __init__(self, device='cpu'):
        self.device = device
        self.solver = PoissonSpectral2D(device=device)

    def resolve(self, densidade_carga, condicao_contorno, params):
        N = int(params['N'])
        dominio = params['dominio']

        if N < 2:
            raise ValueError("O grau espectral N deve ser >= 2.")

        if dominio['xmin'] >= dominio['xmax']:
            raise ValueError("Domínio inválido no eixo x.")

        if dominio['ymin'] >= dominio['ymax']:
            raise ValueError("Domínio inválido no eixo y.")

        if callable(densidade_carga):
            densidade_carga = [densidade_carga]

        n_cargas = len(densidade_carga)

        if n_cargas == 0:
            raise ValueError("Nenhuma distribuição de carga fornecida.")

        if callable(condicao_contorno):
            condicao_contorno = [condicao_contorno] * n_cargas

        if len(condicao_contorno) != n_cargas:
            raise ValueError(
                f"BC: {len(condicao_contorno)} != cargas: {n_cargas}"
            )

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
                desc="Simulações espectrais",
                unit="sim",
                ncols=100
            )
        ):

            solucao = self.solver.solve(rho, bc, params)

            phi = np.asarray(solucao['phi'], dtype=np.float64)
            rho_grid = np.asarray(solucao['rho'], dtype=np.float64)

            x = np.asarray(solucao['x'], dtype=np.float64)
            y = np.asarray(solucao['y'], dtype=np.float64)

            residuo = np.asarray(solucao['residuo'])

            if phi.shape != (N + 1, N + 1):
                raise ValueError(
                    f"Dimensão inválida do potencial na carga {i}."
                )

            if rho_grid.shape != phi.shape:
                raise ValueError(
                    f"Dimensão inválida da densidade na carga {i}."
                )

            if not np.isfinite(phi).all():
                raise ValueError(
                    f"Potencial contém NaN ou infinito na carga {i}."
                )

            if not np.isfinite(rho_grid).all():
                raise ValueError(
                    f"Densidade contém NaN ou infinito na carga {i}."
                )

            if not np.isfinite(residuo).all():
                raise ValueError(
                    f"Resíduo contém NaN ou infinito na carga {i}."
                )

            ix = np.argsort(x)
            iy = np.argsort(y)

            xs = x[ix]
            ys = y[iy]

            rho_ord = rho_grid[np.ix_(ix, iy)]
            phi_ord = phi[np.ix_(ix, iy)]

            Xg, Yg = np.meshgrid(xs, ys, indexing='ij')

            carga_liquida = trapezoid(
                trapezoid(rho_ord, x=ys, axis=1),
                x=xs
            )

            carga_absoluta = trapezoid(
                trapezoid(np.abs(rho_ord), x=ys, axis=1),
                x=xs
            )

            indice_neutralidade = (
                abs(carga_liquida) / carga_absoluta
                if carga_absoluta > eps
                else np.nan
            )

            dipolo_x = trapezoid(
                trapezoid(Xg * rho_ord, x=ys, axis=1),
                x=xs
            )

            dipolo_y = trapezoid(
                trapezoid(Yg * rho_ord, x=ys, axis=1),
                x=xs
            )

            dipolo_modulo = np.sqrt(
                dipolo_x**2 + dipolo_y**2
            )

            quadrupolo_xx = trapezoid(
                trapezoid(
                    (Xg**2 - Yg**2) * rho_ord,
                    x=ys,
                    axis=1
                ),
                x=xs
            )

            quadrupolo_yy = -quadrupolo_xx

            quadrupolo_xy = trapezoid(
                trapezoid(
                    2 * Xg * Yg * rho_ord,
                    x=ys,
                    axis=1
                ),
                x=xs
            )

            dphi_dx, dphi_dy = np.gradient(
                phi,
                x,
                y,
                edge_order=2
            )

            Ex = -dphi_dx
            Ey = -dphi_dy

            E_modulo = np.sqrt(Ex**2 + Ey**2)

            energia = 0.5 * trapezoid(
                trapezoid(
                    rho_ord * phi_ord,
                    x=ys,
                    axis=1
                ),
                x=xs
            )

            rho_max = np.max(np.abs(rho_grid))
            phi_max = np.max(np.abs(phi))
            campo_max = np.max(E_modulo)

            X, Y = np.meshgrid(x, y, indexing='ij')

            g = np.broadcast_to(
                np.asarray(bc(X, Y), dtype=np.float64),
                phi.shape
            )

            erro_contorno = max(
                np.max(np.abs(phi[0, :] - g[0, :])),
                np.max(np.abs(phi[-1, :] - g[-1, :])),
                np.max(np.abs(phi[:, 0] - g[:, 0])),
                np.max(np.abs(phi[:, -1] - g[:, -1]))
            )

            residuo_max = np.max(np.abs(residuo))

            residuo_relativo = (
                residuo_max / max(rho_max, eps)
            )

            solucao_valida = bool(
                residuo_relativo <= tol_residuo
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

                'residuo_maximo': float(residuo_max),
                'residuo_relativo': float(residuo_relativo),
                'erro_contorno': float(erro_contorno),

                'solucao_valida': solucao_valida,
            })

            potenciais.append(phi)
            cargas.append(rho_grid)
            residuos.append(residuo)

            campos_x.append(Ex)
            campos_y.append(Ey)

            if not solucao_valida:
                tqdm.write(
                    f"[AVISO] Carga {i} | "
                    f"Resíduo relativo: {residuo_relativo:.2e} | "
                    f"Erro contorno: {erro_contorno:.2e}"
                )

        n_validas = sum(
            d['solucao_valida'] for d in diagnosticos
        )

        print(f"\nGrau espectral: {N}")
        print(f"Dispositivo: {self.device}")
        print(f"Total de distribuições: {n_cargas}")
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

            'n_cargas': n_cargas,
            'n_validas': n_validas,
            'n_invalidas': n_cargas - n_validas,
        }