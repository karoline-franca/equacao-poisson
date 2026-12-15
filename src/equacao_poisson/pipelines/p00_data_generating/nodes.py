import os
import numpy as np
import pandas as pd
import json

from equacao_poisson.utils import cria_grafico_2d
from .ep import PoissonEletrostatico


def le_distribuicao_carga_node(parameters):

    cfg = parameters['densidade_carga']
    tipo = cfg['tipo']
    p = cfg['parametros']

    n = int(parameters['simulation']['n_cargas'])

    rng = np.random.default_rng(
        parameters.get('seed', 42)
    )

    if tipo != 'gaussiana_anisotropica':
        raise ValueError(f"Tipo não suportado: {tipo}")

    if n <= 0:
        raise ValueError("O número de cargas deve ser positivo.")

    configuracoes = cfg.get('configuracoes', {
        'monopolar_positiva': 0.20,
        'monopolar_negativa': 0.20,
        'dipolar': 0.20,
        'multipolar_neutra': 0.10,
        'sinais_mistos_nao_neutra': 0.25,
        'carga_nula': 0.05,
    })

    categorias = list(configuracoes.keys())

    probabilidades = np.array(
        list(configuracoes.values()),
        dtype=float
    )

    if (
        not np.isfinite(probabilidades).all()
        or np.any(probabilidades < 0)
        or not np.isclose(probabilidades.sum(), 1.0)
    ):
        raise ValueError(
            "As probabilidades das configurações "
            "devem ser não negativas e somar 1."
        )

    quantidades = np.floor(
        n * probabilidades
    ).astype(int)

    restantes = n - quantidades.sum()

    ordem = np.argsort(
        -(n * probabilidades - quantidades)
    )

    quantidades[ordem[:restantes]] += 1

    tipos_fisicos = np.repeat(
        categorias,
        quantidades
    )

    rng.shuffle(tipos_fisicos)

    tol_neutralidade = cfg.get(
        'neutralidade', {}
    ).get(
        'tolerancia_carga_relativa', 0.05
    )

    geometria = cfg.get('geometria', {})

    distancia_min = geometria.get(
        'distancia_minima_dipolo', 6.0
    )

    distancia_max = geometria.get(
        'distancia_maxima_dipolo', 40.0
    )

    sigma_y_min = p.get('sigma_y_min', 3.0)
    sigma_y_max = p.get('sigma_y_max', 20.0)

    amplitude_max = min(
        abs(p['amplitude_min']),
        p['amplitude_max']
    )

    if amplitude_max <= 0:
        raise ValueError(
            "O intervalo de amplitudes deve admitir "
            "cargas positivas e negativas."
        )

    amplitude_min = 0.05 * amplitude_max

    registros = []

    for i, configuracao in enumerate(tipos_fisicos):

        if configuracao == 'carga_nula':

            k = 1

        elif configuracao == 'dipolar':

            k = 2

        elif configuracao == 'multipolar_neutra':

            k = int(rng.integers(3, 5))

        elif configuracao == 'sinais_mistos_nao_neutra':

            k = int(rng.integers(2, 5))

        elif configuracao in (
            'monopolar_positiva',
            'monopolar_negativa'
        ):

            k = int(rng.integers(
                p['n_componentes_min'],
                p['n_componentes_max'] + 1
            ))

        else:

            raise ValueError(
                f"Configuração não suportada: {configuracao}"
            )

        for tentativa in range(1000):

            comps = []

            for _ in range(k):

                sx = rng.uniform(
                    p['sigma_x_min'],
                    p['sigma_x_max']
                )

                ratio_min = max(
                    p['aspect_ratio_min'],
                    sigma_y_min / sx
                )

                ratio_max = min(
                    p['aspect_ratio_max'],
                    sigma_y_max / sx
                )

                if ratio_min > ratio_max:
                    break

                aspect_ratio = rng.uniform(
                    ratio_min,
                    ratio_max
                )

                sy = sx * aspect_ratio

                comps.append(dict(

                    A=rng.uniform(
                        amplitude_min,
                        amplitude_max
                    ),

                    sx=sx,
                    sy=sy,

                    th=rng.uniform(
                        p['theta_min'],
                        p['theta_max']
                    ),

                    cx=rng.uniform(
                        p['centro_x_min'],
                        p['centro_x_max']
                    ),

                    cy=rng.uniform(
                        p['centro_y_min'],
                        p['centro_y_max']
                    ),
                ))

            if len(comps) != k:
                continue

            if configuracao == 'carga_nula':

                comps[0]['A'] = 0.0

            elif configuracao == 'monopolar_positiva':

                for c in comps:
                    c['A'] = abs(c['A'])

            elif configuracao == 'monopolar_negativa':

                for c in comps:
                    c['A'] = -abs(c['A'])

            else:

                sinais = rng.choice(
                    [-1.0, 1.0],
                    size=k
                )

                sinais[0] = 1.0
                sinais[1] = -1.0

                rng.shuffle(sinais)

                for c, sinal in zip(comps, sinais):
                    c['A'] *= sinal

            if configuracao == 'dipolar':

                distancia = np.hypot(
                    comps[0]['cx'] - comps[1]['cx'],
                    comps[0]['cy'] - comps[1]['cy']
                )

                if not (
                    distancia_min <= distancia <= distancia_max
                ):
                    continue

            if configuracao in (
                'dipolar',
                'multipolar_neutra'
            ):

                Q_pos = sum(
                    2 * np.pi * c['A'] * c['sx'] * c['sy']
                    for c in comps
                    if c['A'] > 0
                )

                Q_neg = abs(sum(
                    2 * np.pi * c['A'] * c['sx'] * c['sy']
                    for c in comps
                    if c['A'] < 0
                ))

                if Q_pos > Q_neg:

                    for c in comps:

                        if c['A'] > 0:
                            c['A'] *= Q_neg / Q_pos

                elif Q_neg > Q_pos:

                    for c in comps:

                        if c['A'] < 0:
                            c['A'] *= Q_pos / Q_neg

            Q = np.array([
                2 * np.pi * c['A'] * c['sx'] * c['sy']
                for c in comps
            ])

            carga_liquida = Q.sum()

            carga_absoluta_componentes = np.abs(Q).sum()

            indice_neutralidade = (
                abs(carga_liquida)
                / carga_absoluta_componentes

                if carga_absoluta_componentes > 0
                else np.nan
            )

            if configuracao == 'sinais_mistos_nao_neutra':

                if indice_neutralidade <= tol_neutralidade:
                    continue

            dipolo_x = sum(
                q * c['cx']
                for q, c in zip(Q, comps)
            )

            dipolo_y = sum(
                q * c['cy']
                for q, c in zip(Q, comps)
            )

            break

        else:

            raise RuntimeError(
                f"Não foi possível gerar a carga {i} "
                f"do tipo {configuracao}."
            )

        registros.append({

            'carga_id': i,
            'tipo': tipo,
            'configuracao_fisica': configuracao,
            'componentes': comps,
            'n_componentes': len(comps),

            'carga_liquida_analitica': float(
                carga_liquida
            ),

            'carga_absoluta_componentes': float(
                carga_absoluta_componentes
            ),

            'indice_neutralidade_componentes': float(
                indice_neutralidade
            ),

            'dipolo_x_analitico': float(dipolo_x),
            'dipolo_y_analitico': float(dipolo_y),
        })

    df = pd.DataFrame(registros)

    print("\nDistribuições físicas geradas:")

    print(
        df['configuracao_fisica'].value_counts()
    )

    return df


def constroi_densidade_carga(row, dom):

    if row.tipo != 'gaussiana_anisotropica':

        raise ValueError(
            f"Tipo não suportado: {row.tipo}"
        )

    comps = row.componentes

    def rho(Xg, Yg):

        total = np.zeros_like(
            Xg,
            dtype=np.float64
        )

        for c in comps:

            dx = Xg - c['cx']
            dy = Yg - c['cy']

            cos_th = np.cos(c['th'])
            sin_th = np.sin(c['th'])

            xr = cos_th * dx + sin_th * dy
            yr = -sin_th * dx + cos_th * dy

            total += c['A'] * np.exp(
                -0.5 * (
                    (xr / c['sx'])**2
                    + (yr / c['sy'])**2
                )
            )

        return total

    return rho


def executa_simulacao_espectral_node(distribuicoes_carga, parameters):

    device = 'cpu'
    params_solver = dict(parameters['solver'])
    params_solver['N'] = int(params_solver['N'])

    params_solver['nao_linearidade'] = parameters['nao_linearidade']

    params_solver['tolerancias'] = parameters.get(
        'validacao_fisica', {}
    ).get('tolerancias', {})

    dom = params_solver['dominio']

    densidades = [
        constroi_densidade_carga(row, dom)
        for row in distribuicoes_carga.itertuples()
    ]

    contorno = lambda Xg, Yg: np.zeros_like(Xg)
    solver = PoissonEletrostatico(device=device)
    solucao = solver.resolve(densidades, contorno, params_solver)

    metadados = {
        'dispositivo': device,
        'metodo': solucao['metodo'],
        'dx': solucao['dx'],
        'dy': solucao['dy'],
        'N': params_solver['N'],
        'n_cargas': len(distribuicoes_carga),
        'dominio': dom,
        'nao_linearidade': params_solver.get('nao_linearidade', {}),
        'lambda_nao_linear': solucao['lambda_nao_linear'],
        'metodo_iterativo': solucao['metodo_iterativo'],
        'relaxacao': solucao['relaxacao'],
        'media_iteracoes': solucao['media_iteracoes'],
        'n_validas': solucao['n_validas'],
        'n_invalidas': solucao['n_invalidas'],
        'configuracoes_fisicas': (
            distribuicoes_carga['configuracao_fisica']
            .value_counts().to_dict()
        ),
    }

    return solucao, metadados


def gera_base_consolidada_node(
    solucao,
    distribuicoes_carga
):

    N = solucao['N']

    x = solucao['x']
    y = solucao['y']

    n = len(distribuicoes_carga)
    m = N + 1
    pontos = m**2

    if solucao['potencial'].shape != (n, m, m):

        raise ValueError(
            "Dimensão inválida da matriz de potenciais."
        )

    if solucao['cargas'].shape != (n, m, m):

        raise ValueError(
            "Dimensão inválida da matriz de cargas."
        )

    Xg, Yg = np.meshgrid(
        x,
        y,
        indexing='ij'
    )

    ix, iy = np.meshgrid(
        np.arange(m),
        np.arange(m),
        indexing='ij'
    )

    componentes_json = [
        json.dumps([
            {
                k: float(v)
                for k, v in c.items()
            }
            for c in comps
        ])
        for comps in distribuicoes_carga['componentes']
    ]

    df = pd.DataFrame({

        'carga_id': np.repeat(
            distribuicoes_carga['carga_id'].values,
            pontos
        ),

        'x_col': np.tile(
            ix.ravel(),
            n
        ),

        'y_col': np.tile(
            iy.ravel(),
            n
        ),

        'x': np.tile(
            Xg.ravel(),
            n
        ),

        'y': np.tile(
            Yg.ravel(),
            n
        ),

        'potencial': (
            solucao['potencial'].ravel()
        ),

        'densidade_carga': (
            solucao['cargas'].ravel()
        ),

        'n_componentes': np.repeat(
            distribuicoes_carga['n_componentes'].values,
            pontos
        ),

        'componentes': pd.Categorical(
            np.repeat(
                np.asarray(componentes_json, dtype=object),
                pontos
            )
        ),

        'configuracao_fisica': pd.Categorical(
            np.repeat(
                distribuicoes_carga[
                    'configuracao_fisica'
                ].values,
                pontos
            )
        ),
    })

    if 'diagnosticos' in solucao:

        diagnosticos = pd.DataFrame(
            solucao['diagnosticos']
        )

        if len(diagnosticos) != n:

            raise ValueError(
                "Número inconsistente de diagnósticos."
            )

        if not np.array_equal(
            diagnosticos['carga_id'].values,
            distribuicoes_carga['carga_id'].values
        ):

            raise ValueError(
                "IDs dos diagnósticos não correspondem "
                "aos IDs das distribuições."
            )

        for coluna in [

            'carga_liquida',
            'carga_absoluta',
            'indice_neutralidade',
            'dipolo_modulo',
            'energia_eletrostatica',
            'energia_campo',
            'energia_nao_linear',
            'funcional_energia',
            'lambda_nao_linear',
            'metodo_iterativo',
            'relaxacao',
            'termo_cubico_maximo',
            'iteracoes',
            'convergiu',
            'residuo_relativo',
            'erro_contorno',
            'solucao_valida',

        ]:

            if coluna in diagnosticos.columns:

                valores = np.repeat(
                    diagnosticos[coluna].values,
                    pontos
                )

                df[coluna] = (
                    pd.Categorical(valores)
                    if coluna == 'metodo_iterativo' else valores
                )

    print("\nBase consolidada:")

    print(f"Distribuições: {n:,}")
    print(f"Pontos por distribuição: {pontos:,}")
    print(f"Total de registros: {len(df):,}")

    print(
        f"Memória do DataFrame: "
        f"{df.memory_usage(deep=True).sum() / 1e6:.2f} MB"
    )

    return df


def cria_visualizacoes_node(
    solucao,
    distribuicoes_carga,
    parameters
):

    out = (
        f"data/05_model_input/"
        f"{parameters.get('exp_name', 'default_exp')}/"
        f"{parameters.get('data_version', 'default_v1')}"
    )

    os.makedirs(out, exist_ok=True)

    rho_max = np.abs(
        solucao['cargas']
    ).max(axis=(1, 2))

    phi_max = np.abs(
        solucao['potencial']
    ).max(axis=(1, 2))

    n_comp = distribuicoes_carga[
        'n_componentes'
    ].values

    categorias = distribuicoes_carga[
        'configuracao_fisica'
    ].values

    n = len(rho_max)

    picks = []

    for categoria in np.unique(categorias):

        indices = np.where(
            categorias == categoria
        )[0]

        ordem = indices[
            np.argsort(phi_max[indices])
        ]

        picks.append(
            int(ordem[len(ordem) // 2])
        )

    picks += [

        int(np.argmin(rho_max)),
        int(np.argmax(rho_max)),
        int(np.argmax(phi_max)),
    ]

    if 'diagnosticos' in solucao:

        diagnosticos = pd.DataFrame(
            solucao['diagnosticos']
        )

        if 'residuo_relativo' in diagnosticos:

            picks.append(
                int(
                    diagnosticos[
                        'residuo_relativo'
                    ].values.argmax()
                )
            )

    picks = list(dict.fromkeys(picks))

    ordem = np.argsort(rho_max)

    for q in (0.2, 0.4, 0.6, 0.8):

        idx = int(
            ordem[int(q * (n - 1))]
        )

        if idx not in picks:
            picks.append(idx)

    nulas = [i for i in picks if rho_max[i] == 0]
    picks = [i for i in picks if i not in nulas[1:]]

    for i in ordem:
        if len(picks) >= 10:
            break
        if i not in picks and rho_max[i] > 0:
            picks.append(int(i))

    picks = picks[:10]

    print("\nAmostras selecionadas para visualização:")

    for grafico_id, i in enumerate(picks):

        carga_id = distribuicoes_carga.iloc[i]['carga_id']

        print(
            f"Gráfico {grafico_id} | "
            f"Carga {carga_id} | "
            f"Tipo: {categorias[i]} | "
            f"K: {n_comp[i]} | "
            f"rho_max: {rho_max[i]:.4f} | "
            f"phi_max: {phi_max[i]:.4f}"
        )

    fig = cria_grafico_2d({

        'potencial': solucao['potencial'][picks],

        'cargas': solucao['cargas'][picks],

        'x': solucao['x'],
        'y': solucao['y'],

        'N': solucao['N'],

        'n_cargas': len(picks),

        'carga_ids': (
            distribuicoes_carga.iloc[picks]['carga_id']
            .tolist()
        ),

        'configuracoes_fisicas': (
            distribuicoes_carga.iloc[picks]['configuracao_fisica']
            .tolist()
        ),
    })

    fig.write_html(
        f"{out}/potencial_eletrostatico_2d.html"
    )