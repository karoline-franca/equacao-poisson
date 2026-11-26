"""
Nodes do pipeline MLP para prever φ̃(x,y) a partir de ρ̃(x,y) na
equação de Poisson 2D adimensional.
"""

import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from typing import Dict, Any, Tuple

from .model import MLP
from equacao_poisson.utils import (
    cria_grafico_distribuicao_max_rho,
    cria_grafico_distribuicao_max_phi,
    cria_grafico_distribuicao_cargas,
    cria_grafico_historico_treinamento,
    cria_grafico_real_previsto_mlp,
    cria_grafico_previsoes_espaco_fases,
)


def _device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def fixa_sementes(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

def _centroides(distribuicoes_carga):
    """centro_x/centro_y/amplitude representativos por carga (centróide por |A|)."""
    rows = []
    for i, comps in enumerate(distribuicoes_carga['componentes']):
        w = np.abs([c['A'] for c in comps]) + 1e-12
        w = w / w.sum()
        rows.append({
            'carga_id': i,
            'centro_x': float(sum(wi * c['cx'] for wi, c in zip(w, comps))),
            'centro_y': float(sum(wi * c['cy'] for wi, c in zip(w, comps))),
            'amplitude': float(max(abs(c['A']) for c in comps)),
        })
    return pd.DataFrame(rows).set_index('carga_id')


def _split_indices(n, seed=42):
    idx = np.random.RandomState(seed).permutation(n)
    n_tr, n_va = int(0.7 * n), int(0.2 * n)
    return idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]


def prepara_dados_mlp_node(base_eletrostatica, distribuicoes_carga, parameters):
    fixa_sementes(parameters.get('seed', 42))

    base = base_eletrostatica.sort_values(['carga_id', 'x_col', 'y_col'])
    cargas_unicas = base['carga_id'].unique()
    n = len(cargas_unicas)

    X_raw = np.stack([
        base.loc[base['carga_id'] == c, 'densidade_carga'].values.astype(np.float32)
        for c in cargas_unicas
    ])
    y_raw = np.stack([
        base.loc[base['carga_id'] == c, 'potencial'].values.astype(np.float32)
        for c in cargas_unicas
    ])

    centro = _centroides(distribuicoes_carga).loc[cargas_unicas].reset_index()

    tr, va, te = _split_indices(n)
    X_train, y_train = X_raw[tr], y_raw[tr]
    X_val,   y_val   = X_raw[va], y_raw[va]
    X_test,  y_test  = X_raw[te], y_raw[te]

    scaler_X, scaler_y = StandardScaler().fit(X_train), StandardScaler().fit(y_train)
    scaler_X.scale_[scaler_X.scale_ == 0] = 1.0
    scaler_y.scale_[scaler_y.scale_ == 0] = 1.0

    return (
        scaler_X.transform(X_train), scaler_y.transform(y_train),
        scaler_X.transform(X_val),   scaler_y.transform(y_val),
        scaler_X.transform(X_test),  scaler_y.transform(y_test),
        X_raw.shape[1], y_raw.shape[1],
        scaler_X, scaler_y,
        cargas_unicas[tr], cargas_unicas[va], cargas_unicas[te],
        centro.iloc[tr].reset_index(drop=True),
        centro.iloc[va].reset_index(drop=True),
        centro.iloc[te].reset_index(drop=True),
        n,
    )


def visualiza_distribuicao_max_rho_node(base_eletrostatica, distribuicoes_carga, parameters):
    out = f"data/08_reporting/{parameters.get('exp_name','default_exp')}"
    os.makedirs(out, exist_ok=True)

    base = base_eletrostatica
    cargas = base['carga_id'].unique()
    amps = base.groupby('carga_id')['densidade_carga'].apply(lambda s: np.max(np.abs(s))).to_dict()

    tr, va, te = _split_indices(len(cargas))
    fig = cria_grafico_distribuicao_max_rho(
        cargas_train=cargas[tr], cargas_val=cargas[va], cargas_test=cargas[te],
        parametros_carga=_centroides(distribuicoes_carga),
        amplitudes_carga=amps,
        titulo="Distribuição das Amplitudes Máximas de Densidade de Carga por Conjunto",
    )
    fig.write_html(f"{out}/distribuicao_max_rho.html")


def visualiza_distribuicao_max_phi_node(base_eletrostatica, distribuicoes_carga, parameters):
    out = f"data/08_reporting/{parameters.get('exp_name','default_exp')}"
    os.makedirs(out, exist_ok=True)

    base = base_eletrostatica
    cargas = base['carga_id'].unique()
    amps = base.groupby('carga_id')['potencial'].apply(lambda s: np.max(np.abs(s))).to_dict()

    tr, va, te = _split_indices(len(cargas))
    fig = cria_grafico_distribuicao_max_phi(
        cargas_train=cargas[tr], cargas_val=cargas[va], cargas_test=cargas[te],
        parametros_carga=_centroides(distribuicoes_carga),
        amplitudes_potencial=amps,
        titulo="Distribuição das Amplitudes Máximas de Potencial Elétrico por Conjunto",
    )
    fig.write_html(f"{out}/distribuicao_max_phi.html")


def visualiza_distribuicao_dados_separado(base_eletrostatica, distribuicoes_carga, parameters):
    out = f"data/08_reporting/{parameters.get('exp_name','default_exp')}"
    os.makedirs(out, exist_ok=True)

    base = base_eletrostatica.sort_values(['carga_id', 'x_col', 'y_col'])
    cargas = base['carga_id'].unique()
    n = len(cargas)

    rho_max = base.groupby('carga_id')['densidade_carga'].apply(lambda s: np.max(np.abs(s)))
    phi_max = base.groupby('carga_id')['potencial'].apply(lambda s: np.max(np.abs(s)))
    print(f"ρ̃ máx: min={rho_max.min():.4e}  max={rho_max.max():.4e}  med={rho_max.median():.4e}")
    print(f"φ̃ máx: min={phi_max.min():.4e}  max={phi_max.max():.4e}  med={phi_max.median():.4e}")

    tr, va, te = _split_indices(n)
    Np1 = int(round(np.sqrt(len(base) // n)))
    densidades = {
        c: base.loc[base['carga_id'] == c, 'densidade_carga'].values.astype(np.float32).reshape(Np1, Np1, order='F')
        for c in cargas
    }
    g0 = base[base['carga_id'] == cargas[0]]
    grid_x, grid_y = g0['x'].unique(), g0['y'].unique()

    fig = cria_grafico_distribuicao_cargas(
        cargas_train=cargas[tr], cargas_val=cargas[va], cargas_test=cargas[te],
        densidades_por_carga=densidades,
        parametros_carga=_centroides(distribuicoes_carga),
        grid_x=grid_x, grid_y=grid_y,
        titulo="Distribuição de Densidade de Carga por Conjunto",
    )
    fig.write_html(f"{out}/distribuicao_cargas_conjuntos.html")

def cria_modelo_mlp_node(input_dim: int, output_dim: int, parameters: Dict[str, Any]) -> nn.Module:
    cfg = parameters.get('mlp', {})
    seed = parameters.get('seed', 42)
    fixa_sementes(seed)

    model = MLP(
        input_dim=input_dim,
        hidden_dims=cfg.get('hidden_dims', [64, 128, 64]),
        output_dim=output_dim,
        activation=cfg.get('activation', 'relu'),
        seed=seed,
    )
    print(f"MLP criado | entrada={input_dim} | ocultas={cfg.get('hidden_dims', [64,128,64])} "
          f"| saída={output_dim} | params={sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    return model


def treina_mlp_node(model, X_train, y_train, X_val, y_val, parameters):
    cfg = parameters.get('mlp', {})
    seed = parameters.get('seed', 42)
    batch_size    = cfg.get('batch_size', 16)
    epochs        = cfg.get('epochs', 500)
    learning_rate = cfg.get('learning_rate', 0.005)
    weight_decay  = cfg.get('weight_decay', 0.0001)

    out = f"data/08_reporting/{parameters.get('exp_name','default_exp')}/{parameters.get('data_version','base_01')}"
    os.makedirs(out, exist_ok=True)

    device = _device()
    model = model.to(device)

    def _loader(X, y, shuffle):
        ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                           torch.tensor(y, dtype=torch.float32))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                          generator=torch.Generator().manual_seed(seed) if shuffle else None)

    train_loader, val_loader = _loader(X_train, y_train, True), _loader(X_val, y_val, False)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    history = {'train_loss': [], 'val_loss': []}

    for epoch in range(epochs):
        model.train()
        train_loss = sum(
            (lambda l: (optimizer.zero_grad(), l.backward(), optimizer.step(), l.item())[-1])(
                criterion(model(bx.to(device)), by.to(device))
            )
            for bx, by in train_loader
        ) / len(train_loader)

        model.eval()
        with torch.no_grad():
            val_loss = sum(
                criterion(model(bx.to(device)), by.to(device)).item()
                for bx, by in val_loader
            ) / len(val_loader)

        history['train_loss'].append(float(train_loss))
        history['val_loss'].append(float(val_loss))
        scheduler.step(val_loss)

        if epoch % 10 == 0:
            print(f"Epoch {epoch:4d} | Train {train_loss:.6f} | Val {val_loss:.6f}")

    fig = cria_grafico_historico_treinamento(
        history=history,
        titulo="Evolução da Função de Custo Durante o Treinamento do MLP",
    )
    fig.write_html(f"{out}/historico_treinamento_loss.html")
    print(f"Treino concluído | train={history['train_loss'][-1]:.6f} | val={history['val_loss'][-1]:.6f}")
    return model, history


def avalia_metricas_mlp_node(model, X_val, y_val, X_test, y_test, scaler_y) -> Dict[str, float]:
    device = _device()
    model = model.to(device).eval()

    def _pred(X):
        with torch.no_grad():
            return scaler_y.inverse_transform(
                model(torch.tensor(X, dtype=torch.float32).to(device)).cpu().numpy()
            )

    pv, pt = _pred(X_val), _pred(X_test)
    yv, yt = scaler_y.inverse_transform(y_val), scaler_y.inverse_transform(y_test)

    metrics = {
        'rmse_val':  float(np.sqrt(mean_squared_error(yv.flatten(), pv.flatten()))),
        'r2_val':    float(r2_score(yv.flatten(), pv.flatten())),
        'rmse_test': float(np.sqrt(mean_squared_error(yt.flatten(), pt.flatten()))),
        'r2_test':   float(r2_score(yt.flatten(), pt.flatten())),
        'erro_max_val':  float(np.max(np.abs(yv - pv))),
        'erro_max_test': float(np.max(np.abs(yt - pt))),
    }
    print(f"RMSE val={metrics['rmse_val']:.3e} | R² val={metrics['r2_val']:.4f} "
          f"| RMSE test={metrics['rmse_test']:.3e} | R² test={metrics['r2_test']:.4f}")
    return metrics


def visualiza_previsoes_mlp_node(model, X_test, y_test, scaler_y, parameters):
    out = f"data/08_reporting/{parameters.get('exp_name','default_exp')}/{parameters.get('data_version','base_01')}"
    os.makedirs(out, exist_ok=True)

    device = _device()
    model = model.to(device).eval()
    with torch.no_grad():
        pred = scaler_y.inverse_transform(
            model(torch.tensor(X_test, dtype=torch.float32).to(device)).cpu().numpy()
        )
    y_true = scaler_y.inverse_transform(y_test)

    fig = cria_grafico_real_previsto_mlp(
        predictions=pred.flatten().reshape(-1, 1),
        y_true=y_true.flatten().reshape(-1, 1),
        titulo="Dados Reais vs Previstos",
    )
    fig.write_html(f"{out}/real_previsto_mlp.html")


def visualiza_previsoes_espaco_fases_node(model, X_test, y_test, scaler_y, params_test, parameters):
    out = f"data/08_reporting/{parameters.get('exp_name','default_exp')}/{parameters.get('data_version','default_v1')}"
    os.makedirs(out, exist_ok=True)

    Np1 = int(round(np.sqrt(X_test.shape[1])))
    N = Np1 - 1
    dom = parameters['solver']['dominio']

    j = np.arange(Np1)
    xi = np.cos(np.pi * j / N)
    x_grid = 0.5 * (dom['xmin'] + dom['xmax']) + 0.5 * (dom['xmax'] - dom['xmin']) * xi
    y_grid = 0.5 * (dom['ymin'] + dom['ymax']) + 0.5 * (dom['ymax'] - dom['ymin']) * xi

    device = _device()
    model = model.to(device).eval()
    with torch.no_grad():
        pred = scaler_y.inverse_transform(
            model(torch.tensor(X_test, dtype=torch.float32).to(device)).cpu().numpy()
        )
    y_true = scaler_y.inverse_transform(y_test)

    def _grid(a):
        return np.array([row.reshape(Np1, Np1, order='F') for row in a])

    fig = cria_grafico_previsoes_espaco_fases(
        phi_pred=_grid(pred),
        phi_true=_grid(y_true),
        rho_inputs=_grid(X_test),
        parametros_cargas=params_test,
        x_grid=x_grid,
        y_grid=y_grid,
        titulo="Dados Reais vs Previsões do Modelo",
    )
    fig.write_html(f"{out}/previsoes_espaco_fases.html")