"""
Nodes do pipeline Kedro para a equação de Poisson 2D adimensional.
"""

import os
import numpy as np
import pandas as pd
import json
import torch

from equacao_poisson.utils import cria_grafico_2d
from .ep import PoissonEletrostatico


def le_distribuicao_carga_node(parameters):
    cfg      = parameters['densidade_carga']
    tipo     = cfg['tipo']
    p        = cfg['parametros']
    n        = parameters['simulation']['n_cargas']
    rng      = np.random.default_rng(parameters.get('seed', 42))

    if tipo != 'gaussiana_anisotropica':
        raise ValueError(f"Tipo não suportado: {tipo}")

    n_comp = rng.integers(p['n_componentes_min'], p['n_componentes_max'] + 1, n)

    componentes = [
        [
            dict(
                A  = rng.uniform(p['amplitude_min'], p['amplitude_max']),
                sx = rng.uniform(p['sigma_x_min'], p['sigma_x_max']),
                sy = rng.uniform(p['sigma_x_min'], p['sigma_x_max']) * \
                     rng.uniform(p['aspect_ratio_min'], p['aspect_ratio_max']),
                th = rng.uniform(p['theta_min'], p['theta_max']),
                cx = rng.uniform(p['centro_x_min'], p['centro_x_max']),
                cy = rng.uniform(p['centro_y_min'], p['centro_y_max']),
            )
            for _ in range(k)
        ]
        for k in n_comp
    ]

    return pd.DataFrame({'tipo': tipo, 'componentes': componentes})


def constroi_densidade_carga(row, dom):
    assert row.tipo == 'gaussiana_anisotropica', row.tipo
    comps = row.componentes

    def rho(Xg, Yg):
        total = np.zeros_like(Xg)
        for c in comps:
            dx, dy = Xg - c['cx'], Yg - c['cy']
            xr =  np.cos(c['th']) * dx + np.sin(c['th']) * dy
            yr = -np.sin(c['th']) * dx + np.cos(c['th']) * dy
            total = total + c['A'] * np.exp(-0.5 * ((xr / c['sx'])**2 + (yr / c['sy'])**2))
        return total

    return rho


def executa_simulacao_espectral_node(distribuicoes_carga, parameters):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    params_solver = {
        'N': int(parameters['solver']['N']),
        'dominio': parameters['solver']['dominio'],
    }
    dom = params_solver['dominio']

    densidades = [constroi_densidade_carga(row, dom)
                  for row in distribuicoes_carga.itertuples()]
    contornos  = [lambda Xg, Yg: np.zeros_like(Xg)] * len(densidades)

    solver  = PoissonEletrostatico(device=device)
    solucao = solver.resolve(densidades, contornos, params_solver)

    metadados = {
        'dispositivo': device,
        'N': params_solver['N'],
        'n_cargas': len(distribuicoes_carga),
        'dominio': dom,
    }
    return solucao, metadados


def gera_base_consolidada_node(solucao, distribuicoes_carga):
    N = solucao['N']
    x, y = solucao['x'], solucao['y']

    registros = []
    for i, (row, phi, rho) in enumerate(zip(
            distribuicoes_carga.itertuples(),
            solucao['potencial'],
            solucao['cargas'])):
        comps = row.componentes
        for ix in range(N + 1):
            for iy in range(N + 1):
                registros.append({
                    'carga_id': i,
                    'x_col': ix,
                    'y_col': iy,
                    'x': float(x[ix]),
                    'y': float(y[iy]),
                    'potencial': float(phi[ix, iy]),
                    'densidade_carga': float(rho[ix, iy]),
                    'n_componentes': len(comps),
                    'componentes': comps,
                })

    df = pd.DataFrame(registros)
    df['componentes'] = df['componentes'].apply(
        lambda comps: json.dumps([
            {k: float(v) for k, v in c.items()} for c in comps
        ])
    )
    return df

def cria_visualizacoes_node(solucao, parameters):
    out = f"data/05_model_input/{parameters.get('exp_name', 'default_exp')}/{parameters.get('data_version', 'default_v1')}"
    os.makedirs(out, exist_ok=True)

    K = min(solucao['n_cargas'], 10)
    fig = cria_grafico_2d({
        'potencial': solucao['potencial'][:K],
        'cargas':    solucao['cargas'][:K],
        'x': solucao['x'],
        'y': solucao['y'],
        'N': solucao['N'],
        'n_cargas': K,
    })
    fig.write_html(f"{out}/potencial_eletrostatico_2d.html")