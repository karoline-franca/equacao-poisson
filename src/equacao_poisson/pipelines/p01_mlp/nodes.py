import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from copy import deepcopy
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MaxAbsScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from typing import Dict, Any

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
    return torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'
    )


def fixa_sementes(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _pesos_trapezios(N, n_campos=2):
    if N < 2:
        raise ValueError("O grau espectral deve ser >= 2.")
    w = np.ones(N + 1, dtype=np.float64)
    w[0] = w[-1] = 0.5
    pesos = np.outer(w, w)
    return np.tile((pesos / pesos.sum()).ravel(order='C'), n_campos) / n_campos


def _centroides(distribuicoes_carga):
    rows = []
    for carga_id, grupo in distribuicoes_carga.sort_values(['carga_id', 'campo_id']).groupby('carga_id'):
        if grupo['campo_id'].tolist() != [0, 1]:
            raise ValueError(f"Campos inválidos no sistema {carga_id}.")
        comps = [c for componentes in grupo['componentes'] for c in componentes]
        categorias = grupo['configuracao_fisica'].tolist()
        Q = np.array([
            2 * np.pi * c['A'] * c['sx'] * c['sy']
            for c in comps
        ])
        w = np.abs(Q)
        if w.sum() > 0:
            w /= w.sum()
            centro_x = sum(
                wi * c['cx']
                for wi, c in zip(w, comps)
            )
            centro_y = sum(
                wi * c['cy']
                for wi, c in zip(w, comps)
            )
        else:
            centro_x = np.nan
            centro_y = np.nan
        rows.append({
            'carga_id': carga_id,
            'centro_x': float(centro_x),
            'centro_y': float(centro_y),
            'amplitude': float(
                max(abs(c['A']) for c in comps)
            ),
            'n_componentes': len(comps),
            'configuracao_fisica': ' | '.join(categorias),
            'configuracao_estrato': categorias[0],
            'configuracao_campo_1': categorias[0],
            'configuracao_campo_2': categorias[1],
            'n_componentes_campo_1': len(grupo.iloc[0]['componentes']),
            'n_componentes_campo_2': len(grupo.iloc[1]['componentes']),
            'carga_liquida_analitica': float(Q.sum()),
            'carga_absoluta_componentes': float(
                np.abs(Q).sum()
            ),
        })
    return pd.DataFrame(rows).set_index('carga_id')


def _split_indices(n, seed=42, categorias=None):
    idx = np.arange(n)
    tr, temp = train_test_split(
        idx,
        test_size=0.30,
        random_state=seed,
        stratify=categorias,
    )
    categorias_temp = (
        categorias[temp]
        if categorias is not None
        else None
    )
    va, te = train_test_split(
        temp,
        test_size=0.50,
        random_state=seed,
        stratify=categorias_temp,
    )
    return tr, va, te


def _seleciona_10(rho_max, n_comp, categorias=None):
    n = len(rho_max)
    if n == 0:
        return []
    ordem = np.argsort(rho_max)
    picks = []
    if categorias is not None:
        categorias = np.asarray(categorias)
        for categoria in np.unique(categorias):
            indices = np.where(categorias == categoria)[0]
            ordenados = indices[np.argsort(rho_max[indices])]
            picks.append(int(ordenados[len(ordenados) // 2]))
    picks.extend([
        int(ordem[0]),
        int(ordem[-1]),
    ])
    for k in np.unique(n_comp):
        indices = np.where(n_comp == k)[0]
        picks.append(int(indices[0]))
    for q in (0.2, 0.4, 0.6, 0.8):
        picks.append(int(ordem[int(q * (n - 1))]))
    picks = list(dict.fromkeys(picks))
    nulas = [i for i in picks if rho_max[i] == 0]
    picks = [i for i in picks if i not in nulas[1:]]
    for i in ordem:
        if len(picks) >= 10:
            break
        if i not in picks and rho_max[i] > 0:
            picks.append(int(i))
    return picks[:10]


def prepara_dados_mlp_node(
    base_eletrostatica,
    distribuicoes_carga,
    parameters
):
    seed = parameters.get('seed', 42)
    fixa_sementes(seed)
    N = int(parameters['solver']['N'])
    pontos = 2 * (N + 1) ** 2
    base = base_eletrostatica
    if 'solucao_valida' in base.columns:
        cargas_invalidas = base.loc[
            ~base['solucao_valida'],
            'carga_id'
        ].unique()
        base = base.loc[
            ~base['carga_id'].isin(cargas_invalidas)
        ]
        print(
            f"Distribuições inválidas removidas: "
            f"{len(cargas_invalidas)}"
        )
    base = base.sort_values([
        'carga_id',
        'campo_id',
        'x_col',
        'y_col'
    ])
    cargas_unicas = base['carga_id'].unique()
    n = len(cargas_unicas)
    if n == 0:
        raise ValueError(
            "Nenhuma distribuição válida disponível."
        )
    if not base['campo_id'].isin([0, 1]).all() or not base['x_col'].isin(range(N + 1)).all() or not base['y_col'].isin(range(N + 1)).all():
        raise ValueError('Índices de campo ou malha inválidos.')
    contagem = base.groupby('carga_id').size()
    if not (contagem == pontos).all():
        raise ValueError(
            "Existem distribuições com malhas incompletas."
        )
    if base.duplicated([
        'carga_id', 'campo_id', 'x_col', 'y_col'
    ]).any():
        raise ValueError(
            "Existem pontos espaciais duplicados."
        )
    X_raw = base['densidade_carga'].to_numpy(
        dtype=np.float32
    ).reshape(n, pontos, order='C')
    y_raw = base['potencial'].to_numpy(
        dtype=np.float32
    ).reshape(n, pontos, order='C')
    if not np.isfinite(X_raw).all():
        raise ValueError(
            "Densidade contém NaN ou infinito."
        )
    if not np.isfinite(y_raw).all():
        raise ValueError(
            "Potencial contém NaN ou infinito."
        )
    centro = (
        _centroides(distribuicoes_carga)
        .loc[cargas_unicas]
        .reset_index()
    )
    categorias = centro[
        'configuracao_estrato'
    ].to_numpy()
    tr, va, te = _split_indices(
        n,
        seed=seed,
        categorias=categorias,
    )
    X_train, y_train = X_raw[tr], y_raw[tr]
    X_val, y_val = X_raw[va], y_raw[va]
    X_test, y_test = X_raw[te], y_raw[te]
    scaler_X = MaxAbsScaler().fit(X_train)
    scaler_y = MaxAbsScaler().fit(y_train)
    centro['rho_max'] = np.abs(X_raw).max(axis=1)
    centro['phi_max'] = np.abs(y_raw).max(axis=1)
    params_train = centro.iloc[tr].reset_index(drop=True)
    params_val = centro.iloc[va].reset_index(drop=True)
    params_test = centro.iloc[te].reset_index(drop=True)
    print("\nSeparação dos dados:")
    print(f"Distribuições: {n}")
    print(f"Treino: {len(tr)}")
    print(f"Validação: {len(va)}")
    print(f"Teste: {len(te)}")
    print(f"Pontos por distribuição: {pontos}")
    print("\nConfigurações físicas no treino:")
    print(params_train['configuracao_fisica'].value_counts())
    print("\nConfigurações físicas na validação:")
    print(params_val['configuracao_fisica'].value_counts())
    print("\nConfigurações físicas no teste:")
    print(params_test['configuracao_fisica'].value_counts())
    return (
        scaler_X.transform(X_train),
        scaler_y.transform(y_train),
        scaler_X.transform(X_val),
        scaler_y.transform(y_val),
        scaler_X.transform(X_test),
        scaler_y.transform(y_test),
        X_raw.shape[1],
        y_raw.shape[1],
        scaler_X,
        scaler_y,
        cargas_unicas[tr],
        cargas_unicas[va],
        cargas_unicas[te],
        params_train,
        params_val,
        params_test,
        n,
    )


def visualiza_distribuicao_max_rho_node(
    base_eletrostatica,
    distribuicoes_carga,
    parameters
):
    out = (
        f"data/08_reporting/"
        f"{parameters.get('exp_name', 'default_exp')}/"
        f"{parameters.get('data_version', 'default_v1')}"
    )
    os.makedirs(out, exist_ok=True)
    base = base_eletrostatica
    if 'solucao_valida' in base.columns:
        invalidas = base.loc[
            ~base['solucao_valida'],
            'carga_id'
        ].unique()
        base = base.loc[
            ~base['carga_id'].isin(invalidas)
        ]
    cargas = np.sort(base['carga_id'].unique())
    centro = _centroides(
        distribuicoes_carga
    ).loc[cargas]
    categorias = centro[
        'configuracao_estrato'
    ].to_numpy()
    amps = (
        base.groupby('carga_id')['densidade_carga']
        .apply(lambda s: np.max(np.abs(s)))
        .to_dict()
    )
    tr, va, te = _split_indices(
        len(cargas),
        seed=parameters.get('seed', 42),
        categorias=categorias,
    )
    for campo in range(2):
        dados_campo = distribuicoes_carga.loc[distribuicoes_carga['campo_id'] == campo].set_index('carga_id').loc[cargas]
        centro_campo = centro.copy()
        centro_campo['componentes'] = dados_campo['componentes']
        amps_campo = base.loc[base['campo_id'] == campo].groupby('carga_id')['densidade_carga'].apply(lambda v: np.abs(v).max()).to_dict()
        fig = cria_grafico_distribuicao_max_rho(
            cargas_train=cargas[tr],
            cargas_val=cargas[va],
            cargas_test=cargas[te],
            parametros_carga=centro_campo,
            amplitudes_carga=amps_campo,
            titulo=(
                "Distribuição das Amplitudes Máximas "
                "de Densidade de Carga por Conjunto"
            ),
        )
        fig.write_html(
            f"{out}/distribuicao_max_rho_campo_{campo+1}.html"
        )


def visualiza_distribuicao_max_phi_node(
    base_eletrostatica,
    distribuicoes_carga,
    parameters
):
    out = (
        f"data/08_reporting/"
        f"{parameters.get('exp_name', 'default_exp')}/"
        f"{parameters.get('data_version', 'default_v1')}"
    )
    os.makedirs(out, exist_ok=True)
    base = base_eletrostatica
    if 'solucao_valida' in base.columns:
        invalidas = base.loc[
            ~base['solucao_valida'],
            'carga_id'
        ].unique()
        base = base.loc[
            ~base['carga_id'].isin(invalidas)
        ]
    cargas = np.sort(base['carga_id'].unique())
    centro = _centroides(
        distribuicoes_carga
    ).loc[cargas]
    categorias = centro[
        'configuracao_estrato'
    ].to_numpy()
    amps = (
        base.groupby('carga_id')['potencial']
        .apply(lambda s: np.max(np.abs(s)))
        .to_dict()
    )
    tr, va, te = _split_indices(
        len(cargas),
        seed=parameters.get('seed', 42),
        categorias=categorias,
    )
    for campo in range(2):
        dados_campo = distribuicoes_carga.loc[distribuicoes_carga['campo_id'] == campo].set_index('carga_id').loc[cargas]
        centro_campo = centro.copy()
        centro_campo['componentes'] = dados_campo['componentes']
        amps_campo = base.loc[base['campo_id'] == campo].groupby('carga_id')['potencial'].apply(lambda v: np.abs(v).max()).to_dict()
        fig = cria_grafico_distribuicao_max_phi(
            cargas_train=cargas[tr],
            cargas_val=cargas[va],
            cargas_test=cargas[te],
            parametros_carga=centro_campo,
            amplitudes_potencial=amps_campo,
            titulo=(
                "Distribuição das Amplitudes Máximas "
                "de Potencial Elétrico por Conjunto"
            ),
        )
        fig.write_html(
            f"{out}/distribuicao_max_phi_campo_{campo+1}.html"
        )


def visualiza_distribuicao_dados_separado(
    base_eletrostatica,
    distribuicoes_carga,
    parameters
):
    out = (
        f"data/08_reporting/"
        f"{parameters.get('exp_name', 'default_exp')}/"
        f"{parameters.get('data_version', 'default_v1')}"
    )
    os.makedirs(out, exist_ok=True)
    base = base_eletrostatica
    if 'solucao_valida' in base.columns:
        invalidas = base.loc[
            ~base['solucao_valida'],
            'carga_id'
        ].unique()
        base = base.loc[
            ~base['carga_id'].isin(invalidas)
        ]
    base = base.sort_values([
        'carga_id',
        'campo_id',
        'x_col',
        'y_col'
    ])
    cargas = base['carga_id'].unique()
    n = len(cargas)
    Np1 = int(parameters['solver']['N']) + 1
    rho = base['densidade_carga'].to_numpy(
        dtype=np.float32
    ).reshape(n, 2, Np1, Np1, order='C')
    rho_max = np.abs(rho).max(axis=(1, 2, 3))
    centro = _centroides(
        distribuicoes_carga
    ).loc[cargas]
    categorias = centro[
        'configuracao_estrato'
    ].to_numpy()
    n_comp = centro['n_componentes'].to_numpy()
    tr, va, te = _split_indices(
        n,
        seed=parameters.get('seed', 42),
        categorias=categorias,
    )
    picks_tr = _seleciona_10(
        rho_max[tr],
        n_comp[tr],
        categorias[tr]
    )
    picks_va = _seleciona_10(
        rho_max[va],
        n_comp[va],
        categorias[va]
    )
    picks_te = _seleciona_10(
        rho_max[te],
        n_comp[te],
        categorias[te]
    )
    indices_sel = np.concatenate([
        tr[picks_tr],
        va[picks_va],
        te[picks_te],
    ])
    densidades_sel = {
        cargas[i]: rho[i]
        for i in indices_sel
    }
    g0 = base.loc[
        base['carga_id'] == cargas[0]
    ]
    grid_x = g0['x'].unique()
    grid_y = g0['y'].unique()
    for campo in range(2):
        centro_campo = centro.copy()
        centro_campo['componentes'] = distribuicoes_carga.loc[distribuicoes_carga['campo_id'] == campo].set_index('carga_id')['componentes']
        fig = cria_grafico_distribuicao_cargas(
            cargas_train=cargas[tr][picks_tr],
            cargas_val=cargas[va][picks_va],
            cargas_test=cargas[te][picks_te],
            densidades_por_carga={k: v[campo] for k, v in densidades_sel.items()},
            parametros_carga=centro_campo,
            grid_x=grid_x,
            grid_y=grid_y,
            titulo=(
                "Distribuição de Densidade de Carga "
                "por Conjunto"
            ),
        )
        fig.write_html(
            f"{out}/distribuicao_cargas_conjuntos_campo_{campo+1}.html"
        )


def cria_modelo_mlp_node(
    input_dim: int,
    output_dim: int,
    parameters: Dict[str, Any]
) -> nn.Module:
    cfg = parameters.get('mlp', {})
    seed = parameters.get('seed', 42)
    fixa_sementes(seed)
    model = MLP(
        input_dim=input_dim,
        hidden_dims=cfg.get('hidden_dims', []),
        output_dim=output_dim,
        activation=cfg.get('activation', 'relu'),
        seed=seed,
    )
    n_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
    print("\nModelo criado:")
    print(f"Entrada: {input_dim}")
    print(f"Camadas ocultas: {cfg.get('hidden_dims', [])}")
    print(f"Saída: {output_dim}")
    print(f"Parâmetros treináveis: {n_params:,}")
    return model


def treina_mlp_node(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    scaler_y,
    parameters
):
    cfg = parameters.get('mlp', {})
    seed = parameters.get('seed', 42)
    fixa_sementes(seed)
    batch_size = cfg.get('batch_size', 32)
    epochs = cfg.get('epochs', 400)
    learning_rate = cfg.get('learning_rate', 0.001)
    weight_decay = cfg.get('weight_decay', 0.0)
    patience = cfg.get('patience', 40)
    min_delta = cfg.get('min_delta', 1e-7)
    loss_type = cfg.get('loss', 'weighted_mse')
    N = int(parameters['solver']['N'])
    pontos = 2 * (N + 1) ** 2
    out = (
        f"data/08_reporting/"
        f"{parameters.get('exp_name', 'default_exp')}/"
        f"{parameters.get('data_version', 'default_v1')}"
    )
    os.makedirs(out, exist_ok=True)
    device = _device()
    model = model.to(device)
    if X_train.shape[1] != pontos:
        raise ValueError(
            "Dimensão da entrada incompatível com a malha."
        )
    if y_train.shape[1] != pontos:
        raise ValueError(
            "Dimensão da saída incompatível com a malha."
        )
    if len(scaler_y.scale_) != pontos:
        raise ValueError(
            "Scaler incompatível com a dimensão da saída."
        )
    if loss_type == 'weighted_mse':
        pesos = _pesos_trapezios(N)
    elif loss_type == 'mse':
        pesos = np.ones(pontos) / pontos
    else:
        raise ValueError(
            f"Função de custo inválida: {loss_type}"
        )
    pesos_espaciais = torch.as_tensor(
        pesos,
        dtype=torch.float32,
        device=device,
    )
    escala_phi = torch.as_tensor(
        scaler_y.scale_,
        dtype=torch.float32,
        device=device,
    )
    escala_global = escala_phi.max().item()
    if escala_global <= 0 or not np.isfinite(escala_global):
        raise ValueError(
            "Escala global do potencial inválida."
        )
    pesos_loss = (
        pesos_espaciais
        * (escala_phi / escala_global).square()
    )
    print("\nConfiguração do treinamento:")
    print(f"Dispositivo: {device}")
    print(f"Função de custo: {loss_type}")
    print(f"Grau espectral: {N}")
    print(f"Pontos por distribuição: {pontos}")
    print(f"Soma dos pesos espaciais: {pesos.sum():.8f}")
    print(f"Peso espacial mínimo: {pesos.min():.6e}")
    print(f"Peso espacial máximo: {pesos.max():.6e}")
    print(f"Escala global do potencial: {escala_global:.6e}")
    train_dataset = TensorDataset(
        torch.as_tensor(X_train, dtype=torch.float32),
        torch.as_tensor(y_train, dtype=torch.float32),
    )
    val_dataset = TensorDataset(
        torch.as_tensor(X_val, dtype=torch.float32),
        torch.as_tensor(y_val, dtype=torch.float32),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
    )
    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        patience=10,
        factor=0.5,
    )
    history = {
        'train_loss': [],
        'val_loss': [],
    }
    best_val_loss = float('inf')
    best_weights = None
    best_epoch = 0
    referencia_early_stopping = float('inf')
    epochs_sem_melhoria = 0
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for bx, by in train_loader:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            erro_quadratico = (pred - by).square()
            loss = (
                erro_quadratico * pesos_loss
            ).sum(dim=1).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Função de perda não finita."
                )
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * bx.size(0)
        train_loss /= len(train_dataset)
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx = bx.to(device)
                by = by.to(device)
                pred = model(bx)
                erro_quadratico = (pred - by).square()
                loss = (
                    erro_quadratico * pesos_loss
                ).sum(dim=1).mean()
                val_loss += loss.item() * bx.size(0)
        val_loss /= len(val_dataset)
        if not np.isfinite(val_loss):
            raise RuntimeError(
                "Perda de validação não finita."
            )
        history['train_loss'].append(float(train_loss))
        history['val_loss'].append(float(val_loss))
        scheduler.step(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = deepcopy(model.state_dict())
            best_epoch = epoch + 1
        if val_loss < referencia_early_stopping - min_delta:
            referencia_early_stopping = val_loss
            epochs_sem_melhoria = 0
        else:
            epochs_sem_melhoria += 1
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"Epoch {epoch + 1:4d} | "
                f"Train {train_loss:.6e} | "
                f"Val {val_loss:.6e} | "
                f"LR {optimizer.param_groups[0]['lr']:.2e}"
            )
        if epochs_sem_melhoria >= patience:
            print(
                f"Early stopping na época {epoch + 1}"
            )
            break
    if best_weights is not None:
        model.load_state_dict(best_weights)
    model = model.cpu().eval()
    nome_loss = (
        "MSE Ponderado Espacialmente"
        if loss_type == 'weighted_mse'
        else "MSE Convencional"
    )
    fig = cria_grafico_historico_treinamento(
        history=history,
        titulo=f"Evolução da Função de Custo — {nome_loss}",
    )
    fig.write_html(
        f"{out}/historico_treinamento_loss.html"
    )
    print("\nTreinamento concluído:")
    print(f"Melhor época: {best_epoch}")
    print(f"Melhor loss de validação: {best_val_loss:.6e}")
    print(
        f"RMSE físico de validação ({nome_loss}): "
        f"{np.sqrt(best_val_loss) * escala_global:.6e}"
    )
    return model, history


def avalia_metricas_mlp_node(
    model,
    X_val,
    y_val,
    X_test,
    y_test,
    scaler_y
) -> Dict[str, float]:
    device = _device()
    model = model.to(device).eval()
    metrics = {}
    Np1 = int(round(np.sqrt(y_val.shape[1] / 2)))
    N = Np1 - 1
    if 2 * Np1**2 != y_val.shape[1]:
        raise ValueError(
            "Dimensão incompatível com uma malha quadrada."
        )
    pesos = _pesos_trapezios(N)
    for nome, X, y in (
        ('val', X_val, y_val),
        ('test', X_test, y_test),
    ):
        pred = []
        with torch.no_grad():
            for inicio in range(0, len(X), 32):
                bx = torch.as_tensor(
                    X[inicio:inicio + 32],
                    dtype=torch.float32,
                    device=device,
                )
                pred.append(
                    model(bx).cpu().numpy()
                )
        pred = np.concatenate(pred, axis=0)
        pred = scaler_y.inverse_transform(pred)
        real = scaler_y.inverse_transform(y)
        pred = pred.astype(np.float64)
        real = real.astype(np.float64)
        erro = pred - real
        metrics[f'mse_{nome}'] = float(
            mean_squared_error(
                real.ravel(),
                pred.ravel()
            )
        )
        metrics[f'rmse_{nome}'] = float(
            np.sqrt(metrics[f'mse_{nome}'])
        )
        metrics[f'mae_{nome}'] = float(
            np.mean(np.abs(erro))
        )
        metrics[f'r2_{nome}'] = float(
            r2_score(
                real.ravel(),
                pred.ravel()
            )
        )
        metrics[f'erro_max_{nome}'] = float(
            np.abs(erro).max()
        )
        mse_ponderado = np.mean(
            np.sum(
                pesos * erro**2,
                axis=1
            )
        )
        metrics[f'wmse_{nome}'] = float(
            mse_ponderado
        )
        metrics[f'wrmse_{nome}'] = float(
            np.sqrt(mse_ponderado)
        )
        metrics[f'wmae_{nome}'] = float(
            np.mean(
                np.sum(
                    pesos * np.abs(erro),
                    axis=1
                )
            )
        )
        norma_real = np.linalg.norm(real)
        metrics[f'erro_relativo_l2_{nome}'] = float(
            np.linalg.norm(erro)
            / max(norma_real, 1e-12)
        )
        numerador = np.sum(
            pesos * erro**2
        )
        denominador = np.sum(
            pesos * real**2
        )
        metrics[f'erro_relativo_l2_ponderado_{nome}'] = float(
            np.sqrt(numerador)
            / max(np.sqrt(denominador), 1e-12)
        )
        phi = pred.reshape(
            -1, Np1, Np1,
            order='C'
        )
        erro_contorno = max(
            np.abs(phi[:, 0, :]).max(),
            np.abs(phi[:, -1, :]).max(),
            np.abs(phi[:, :, 0]).max(),
            np.abs(phi[:, :, -1]).max(),
        )
        metrics[f'erro_contorno_{nome}'] = float(
            erro_contorno
        )
        for campo in range(2):
            fatia = slice(campo * Np1**2, (campo + 1) * Np1**2)
            e = erro[:, fatia]
            r = real[:, fatia]
            p = pred[:, fatia]
            w = _pesos_trapezios(N, 1)
            sufixo = f'{nome}_campo_{campo+1}'
            metrics[f'mse_{sufixo}'] = float(np.mean(e**2))
            metrics[f'rmse_{sufixo}'] = float(np.sqrt(np.mean(e**2)))
            metrics[f'mae_{sufixo}'] = float(np.mean(np.abs(e)))
            metrics[f'r2_{sufixo}'] = float(r2_score(r.ravel(), p.ravel()))
            metrics[f'wrmse_{sufixo}'] = float(np.sqrt(np.mean(np.sum(w * e**2, axis=1))))
            metrics[f'erro_relativo_l2_{sufixo}'] = float(np.linalg.norm(e) / max(np.linalg.norm(r), 1e-12))
            campo_grid = p.reshape(-1, Np1, Np1)
            metrics[f'erro_contorno_{sufixo}'] = float(max(
                np.abs(campo_grid[:, [0, -1], :]).max(),
                np.abs(campo_grid[:, :, [0, -1]]).max()
            ))
            mask_induzido = np.all(X[:, fatia] == 0, axis=1) & np.any(X != 0, axis=1)
            metrics[f'n_campos_induzidos_{sufixo}'] = int(mask_induzido.sum())
            if mask_induzido.any():
                metrics[f'rmse_campos_induzidos_{sufixo}'] = float(np.sqrt(np.mean(e[mask_induzido]**2)))
        mask_nula = np.all(X == 0, axis=1)
        metrics[f'n_cargas_nulas_{nome}'] = int(
            mask_nula.sum()
        )
        if mask_nula.any():
            metrics[f'erro_carga_nula_{nome}'] = float(
                np.abs(pred[mask_nula]).max()
            )
        mask_nao_nula = ~mask_nula
        if mask_nao_nula.any():
            erro_nao_nulo = erro[mask_nao_nula]
            metrics[f'rmse_nao_nulas_{nome}'] = float(
                np.sqrt(
                    np.mean(erro_nao_nulo**2)
                )
            )
            metrics[f'wrmse_nao_nulas_{nome}'] = float(
                np.sqrt(
                    np.mean(
                        np.sum(
                            pesos * erro_nao_nulo**2,
                            axis=1
                        )
                    )
                )
            )
    model.cpu()
    print("\nMétricas do modelo:")
    for chave, valor in metrics.items():
        print(f"{chave}: {valor:.6e}")
    return metrics


def visualiza_previsoes_mlp_node(
    model,
    X_test,
    y_test,
    scaler_y,
    parameters
):
    out = (
        f"data/08_reporting/"
        f"{parameters.get('exp_name', 'default_exp')}/"
        f"{parameters.get('data_version', 'default_v1')}"
    )
    os.makedirs(out, exist_ok=True)
    device = _device()
    model = model.to(device).eval()
    pred = []
    with torch.no_grad():
        for inicio in range(0, len(X_test), 32):
            bx = torch.as_tensor(
                X_test[inicio:inicio + 32],
                dtype=torch.float32,
                device=device,
            )
            pred.append(
                model(bx).cpu().numpy()
            )
    pred = scaler_y.inverse_transform(
        np.concatenate(pred, axis=0)
    )
    y_true = scaler_y.inverse_transform(y_test)
    model.cpu()
    fig = cria_grafico_real_previsto_mlp(
        predictions=pred,
        y_true=y_true,
        pesos_espaciais=_pesos_trapezios(int(parameters['solver']['N'])),
        titulo="Potencial Elétrico Real vs Previsto",
    )
    fig.write_html(
        f"{out}/real_previsto_mlp.html"
    )
    N = int(parameters['solver']['N'])
    pontos = (N + 1)**2
    for campo in range(2):
        fatia = slice(campo * pontos, (campo + 1) * pontos)
        fig = cria_grafico_real_previsto_mlp(
            predictions=pred[:, fatia],
            y_true=y_true[:, fatia],
            pesos_espaciais=_pesos_trapezios(N, 1),
            titulo=f'Potencial Real vs Previsto — Campo {campo+1}',
        )
        fig.write_html(f'{out}/real_previsto_mlp_campo_{campo+1}.html')



def visualiza_previsoes_espaco_fases_node(
    model,
    X_test,
    y_test,
    scaler_X,
    scaler_y,
    params_test,
    parameters
):
    out = (
        f"data/08_reporting/"
        f"{parameters.get('exp_name', 'default_exp')}/"
        f"{parameters.get('data_version', 'default_v1')}"
    )
    os.makedirs(out, exist_ok=True)
    N = int(parameters['solver']['N'])
    Np1 = N + 1
    dom = parameters['solver']['dominio']
    x_grid = np.linspace(dom['xmin'], dom['xmax'], Np1)
    y_grid = np.linspace(dom['ymin'], dom['ymax'], Np1)
    rho_max = params_test['rho_max'].to_numpy()
    n_comp = params_test['n_componentes'].to_numpy()
    categorias = params_test[
        'configuracao_fisica'
    ].to_numpy()
    picks = _seleciona_10(
        rho_max,
        n_comp,
        categorias,
    )
    device = _device()
    model = model.to(device).eval()
    with torch.no_grad():
        bx = torch.as_tensor(
            X_test[picks],
            dtype=torch.float32,
            device=device,
        )
        pred = model(bx).cpu().numpy()
    pred = scaler_y.inverse_transform(pred)
    y_true = scaler_y.inverse_transform(
        y_test[picks]
    )
    rho_original = scaler_X.inverse_transform(
        X_test[picks]
    )
    model.cpu()
    phi_pred = pred.reshape(
        -1, 2, Np1, Np1,
        order='C'
    )
    phi_true = y_true.reshape(
        -1, 2, Np1, Np1,
        order='C'
    )
    rho_inputs = rho_original.reshape(
        -1, 2, Np1, Np1,
        order='C'
    )
    print("\nDistribuições selecionadas:")
    print(
        params_test.iloc[picks][[
            'carga_id',
            'configuracao_fisica',
            'rho_max',
            'n_componentes',
        ]]
    )
    for campo in range(2):
        parametros_campo = params_test.iloc[picks].reset_index(drop=True).copy()
        parametros_campo['configuracao_fisica'] = parametros_campo[f'configuracao_campo_{campo+1}']
        parametros_campo['n_componentes'] = parametros_campo[f'n_componentes_campo_{campo+1}']
        fig = cria_grafico_previsoes_espaco_fases(
            phi_pred=phi_pred[:, campo],
            phi_true=phi_true[:, campo],
            rho_inputs=rho_inputs[:, campo],
            parametros_cargas=parametros_campo,
            x_grid=x_grid,
            y_grid=y_grid,
            titulo="Potencial Elétrico Real vs Previsto",
        )
        fig.write_html(
            f"{out}/previsoes_espaco_fases_campo_{campo+1}.html"
        )
