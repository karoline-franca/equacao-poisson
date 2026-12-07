import json
import numpy as np
from typing import Dict
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import mean_squared_error, r2_score

CORES_PALETA = [
    '#C41E3A','#2E7D32','#1565C0','#E65100','#6A1B9A',
    '#00695C','#AD1457','#F57F17','#37474F','#D84315',
    '#1B5E20','#0D47A1','#4A148C','#BF360C','#1A237E',
    '#004D40','#880E4F','#4E342E','#263238','#B71C1C'
]

def formatar_numero_pt_br(numero):
    try:
        valor = float(numero)
        return f"{valor:.3f}".replace('.', ',')
    except (ValueError, TypeError):
        return str(numero)

def viridis_deslocado(i_carga):
    viridis = [
        [0.0,  '#440154'],
        [0.1,  '#482777'],
        [0.2,  '#3F4A8A'],
        [0.3,  '#31688E'],
        [0.4,  '#26828E'],
        [0.5,  '#1F9E89'],
        [0.6,  '#35B779'],
        [0.7,  '#6CCE59'],
        [0.8,  '#B4DE2C'],
        [0.9,  '#FDE725'],
        [1.0,  '#FDE725'],
    ]

    n = len(viridis)
    shift = (i_carga * 3) % n

    reordenada = viridis[shift:] + viridis[:shift]
    escala = []
    for k, (_, cor) in enumerate(reordenada):
        escala.append([k / (n - 1), cor])

    return escala

def cria_grafico_2d(solucao):

    n_cargas = solucao['n_cargas']
    N = solucao['N']

    x = np.asarray(solucao['x'])
    y = np.asarray(solucao['y'])

    cargas = np.asarray(solucao['cargas'])
    potenciais = np.asarray(solucao['potencial'])

    if cargas.ndim == 4:
        if cargas.shape != (n_cargas, 2, N + 1, N + 1) or potenciais.shape != cargas.shape:
            raise ValueError("Dimensão inválida dos campos acoplados.")
        ids = solucao.get('carga_ids', list(range(n_cargas)))
        configs = solucao.get('configuracoes_fisicas', ['Não informada'] * n_cargas)
        solucao = dict(solucao)
        solucao['carga_ids'] = [f"{ids[i]} | Campo {c+1}" for i in range(n_cargas) for c in range(2)]
        solucao['configuracoes_fisicas'] = [str(configs[i][c] if isinstance(configs[i], (list, tuple, np.ndarray)) else configs[i]) for i in range(n_cargas) for c in range(2)]
        n_cargas *= 2
        cargas = cargas.reshape(n_cargas, N + 1, N + 1)
        potenciais = potenciais.reshape(cargas.shape)

    if n_cargas <= 0:
        raise ValueError(
            "Nenhuma distribuição disponível para visualização."
        )

    if cargas.shape != (n_cargas, N + 1, N + 1):
        raise ValueError(
            "Dimensão inválida das densidades de carga."
        )

    if potenciais.shape != cargas.shape:
        raise ValueError(
            "Dimensão inválida dos potenciais."
        )

    if not np.isfinite(cargas).all():
        raise ValueError(
            "Densidades contêm NaN ou infinito."
        )

    if not np.isfinite(potenciais).all():
        raise ValueError(
            "Potenciais contêm NaN ou infinito."
        )

    carga_ids = solucao.get(
        'carga_ids',
        list(range(n_cargas))
    )

    configuracoes = solucao.get(
        'configuracoes_fisicas',
        ['Não informada'] * n_cargas
    )

    ix = np.argsort(x)
    iy = np.argsort(y)

    x = x[ix]
    y = y[iy]

    eps = 1e-12

    rho_lim = max(
        float(np.abs(cargas).max()),
        eps
    )

    phi_lim = max(
        float(np.abs(potenciais).max()),
        eps
    )

    fig = make_subplots(

        rows=1,
        cols=2,

        subplot_titles=(
            "Densidade de Carga ρ̃(x,y)",
            "Potencial Elétrico φ̃(x,y)"
        ),

        horizontal_spacing=0.20,
    )

    limites_globais = []
    limites_individuais = []

    for i_carga in range(n_cargas):

        rho_plano = cargas[i_carga][np.ix_(ix, iy)]
        phi_plano = potenciais[i_carga][np.ix_(ix, iy)]

        visivel = (i_carga == 0)

        carga_id = carga_ids[i_carga]
        configuracao = configuracoes[i_carga]

        rho_individual = max(
            float(np.abs(rho_plano).max()),
            eps
        )

        phi_individual = max(
            float(np.abs(phi_plano).max()),
            eps
        )

        limites_globais.extend([
            rho_lim,
            phi_lim
        ])

        limites_individuais.extend([
            rho_individual,
            phi_individual
        ])

        fig.add_trace(

            go.Contour(

                x=x,
                y=y,
                z=rho_plano.T,

                colorscale="RdBu_r",

                zmin=-rho_lim,
                zmax=rho_lim,
                zauto=False,

                contours=dict(
                    coloring='heatmap',
                    showlabels=False
                ),

                ncontours=20,

                line=dict(
                    width=0.5,
                    color='rgba(80,80,80,0.35)'
                ),

                colorbar=dict(
                    title="ρ̃(x,y)",
                    x=-0.08,
                    len=0.75,
                    xanchor="right",
                    tickformat=".2e",
                    thickness=18,
                ),

                name=f"Densidade de carga {carga_id}",

                showlegend=False,
                showscale=True,
                visible=visivel,

                hovertemplate=(

                    f"<b>Densidade de carga {carga_id}</b><br>"
                    f"Configuração: {configuracao}<br>"

                    "x = %{x:.3f}<br>"
                    "y = %{y:.3f}<br>"
                    "ρ̃ = %{z:.3e}<br>"

                    "<extra></extra>"
                ),
            ),

            row=1,
            col=1,
        )

        fig.add_trace(

            go.Contour(

                x=x,
                y=y,
                z=phi_plano.T,

                colorscale="RdBu_r",

                zmin=-phi_lim,
                zmax=phi_lim,
                zauto=False,

                contours=dict(
                    coloring='heatmap',
                    showlabels=False
                ),

                ncontours=20,

                line=dict(
                    width=0.5,
                    color='rgba(80,80,80,0.35)'
                ),

                colorbar=dict(
                    title="φ̃(x,y)",
                    x=1.05,
                    len=0.75,
                    xanchor="left",
                    tickformat=".2e",
                    thickness=18,
                ),

                name=f"Potencial elétrico {carga_id}",

                showlegend=False,
                showscale=True,
                visible=visivel,

                hovertemplate=(

                    f"<b>Potencial elétrico {carga_id}</b><br>"
                    f"Configuração: {configuracao}<br>"

                    "x = %{x:.3f}<br>"
                    "y = %{y:.3f}<br>"
                    "φ̃ = %{z:.3e}<br>"

                    "<extra></extra>"
                ),
            ),

            row=1,
            col=2,
        )

    Xg, Yg = np.meshgrid(
        x,
        y,
        indexing='ij'
    )

    for coluna in (1, 2):

        fig.add_trace(

            go.Scatter(

                x=Xg.ravel(),
                y=Yg.ravel(),

                mode='markers',

                marker=dict(
                    size=2,
                    color='black',
                    opacity=0.35,
                ),

                name='Malha uniforme',

                showlegend=False,
                hoverinfo='skip',
                visible=False,
            ),

            row=1,
            col=coluna,
        )

    n_tracos_dados = 2 * n_cargas

    botoes_cargas = []

    for i_carga in range(n_cargas):

        carga_id = carga_ids[i_carga]
        configuracao = configuracoes[i_carga]

        visibilidade = [False] * n_tracos_dados

        visibilidade[2 * i_carga] = True
        visibilidade[2 * i_carga + 1] = True

        botoes_cargas.append(dict(

            label=f"Carga {carga_id}",

            method="update",

            args=[

                {
                    "visible": visibilidade
                },

                {
                    "title.text": (
                        "<b>Densidade de Carga e "
                        "Potencial Elétrico</b><br>"

                        f"Carga {carga_id} | "
                        f"{configuracao} | "
                        f"Grau N = {N}"
                    )
                },

                list(range(n_tracos_dados)),
            ],
        ))

    botoes_escalas = [

        dict(

            label="Escala global",

            method="restyle",

            args=[

                {
                    "zmin": [
                        -v for v in limites_globais
                    ],

                    "zmax": limites_globais,
                },

                list(range(n_tracos_dados)),
            ],
        ),

        dict(

            label="Escala individual",

            method="restyle",

            args=[

                {
                    "zmin": [
                        -v for v in limites_individuais
                    ],

                    "zmax": limites_individuais,
                },

                list(range(n_tracos_dados)),
            ],
        ),
    ]

    indices_malha = [
        n_tracos_dados,
        n_tracos_dados + 1
    ]

    botoes_malha = [

        dict(
            label="Ocultar malha",

            method="restyle",

            args=[
                {"visible": False},
                indices_malha
            ],
        ),

        dict(
            label="Exibir malha",

            method="restyle",

            args=[
                {"visible": True},
                indices_malha
            ],
        ),
    ]

    fig.update_layout(

        title=dict(

            text=(
                "<b>Densidade de Carga e "
                "Potencial Elétrico</b><br>"

                f"Carga {carga_ids[0]} | "
                f"{configuracoes[0]} | "
                f"Grau N = {N}"
            ),

            x=0.50,
            y=0.97,

            font=dict(size=20),
        ),

        updatemenus=[

            dict(

                type="dropdown",
                buttons=botoes_cargas,

                direction="down",

                x=0.0,
                y=1.17,

                xanchor="left",
                yanchor="top",

                showactive=True,

                bgcolor="white",
                bordercolor="black",

                font=dict(size=13),
            ),

            dict(

                type="dropdown",
                buttons=botoes_escalas,

                direction="down",

                x=0.40,
                y=1.17,

                xanchor="left",
                yanchor="top",

                showactive=True,

                bgcolor="white",
                bordercolor="black",

                font=dict(size=13),
            ),

            dict(

                type="dropdown",
                buttons=botoes_malha,

                direction="down",

                x=0.78,
                y=1.17,

                xanchor="left",
                yanchor="top",

                showactive=True,

                bgcolor="white",
                bordercolor="black",

                font=dict(size=13),
            ),
        ],

        width=1700,
        height=800,

        hovermode='closest',

        plot_bgcolor='white',
        paper_bgcolor='white',

        margin=dict(
            t=190,
            r=180,
            b=60,
            l=180,
        ),
    )

    fig.update_xaxes(

        title_text="x",

        showgrid=False,
        zeroline=False,

        title_font=dict(size=16),
        tickfont=dict(size=14),

        range=[x.min(), x.max()],

        constrain="domain",

        row=1,
        col=1,
    )

    fig.update_yaxes(

        title_text="y",

        showgrid=False,
        zeroline=False,

        title_font=dict(size=16),
        tickfont=dict(size=14),

        range=[y.min(), y.max()],

        scaleanchor="x",
        scaleratio=1,

        constrain="domain",

        row=1,
        col=1,
    )

    fig.update_xaxes(

        title_text="x",

        showgrid=False,
        zeroline=False,

        title_font=dict(size=16),
        tickfont=dict(size=14),

        range=[x.min(), x.max()],

        constrain="domain",

        row=1,
        col=2,
    )

    fig.update_yaxes(

        title_text="y",

        showgrid=False,
        zeroline=False,

        title_font=dict(size=16),
        tickfont=dict(size=14),

        range=[y.min(), y.max()],

        scaleanchor="x2",
        scaleratio=1,

        constrain="domain",

        row=1,
        col=2,
    )

    return fig

def cria_grafico_distribuicao_max_rho(
    cargas_train, cargas_val, cargas_test,
    parametros_carga,
    amplitudes_carga,
    titulo="Distribuição das Amplitudes Máximas de Densidade de Carga por Conjunto"
):

    n_train = len(cargas_train)
    n_val   = len(cargas_val)
    n_test  = len(cargas_test)
    total   = n_train + n_val + n_test

    todas_amplitudes = np.abs(list(amplitudes_carga.values()))
    amin = 0.0
    amax = max(float(max(todas_amplitudes)), 1e-12)

    def _coords_lista(cargas):
        xs, ys, amps = [], [], []
        for carga_id in cargas:
            if hasattr(parametros_carga, 'loc'):
                if 'carga_id' in parametros_carga.columns:
                    row = parametros_carga.loc[parametros_carga['carga_id'] == carga_id].iloc[0]
                else:
                    row = parametros_carga.loc[carga_id]
            else:
                row = {k: v[carga_id] for k, v in parametros_carga.items()}
            if 'componentes' in row:
                comps = row['componentes']
                if isinstance(comps, str):
                    comps = json.loads(comps)
            else:
                comps = [{'cx': row['centro_x'], 'cy': row['centro_y']}]
            for c in comps:
                xs.append(float(c['cx']))
                ys.append(float(c['cy']))
                amps.append(abs(float(amplitudes_carga[carga_id])))
        return xs, ys, amps

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=[None], y=[None],
        mode='markers',
        marker=dict(
            colorscale="Viridis",
            cmin=amin, cmax=amax,
            showscale=True,
            colorbar=dict(
                title="max |ρ̃(x,y)|",
                x=1.02,
                len=0.55,
            ),
        ),
        showlegend=False,
        hoverinfo='skip',
        name='colorbar_rho_max',
    ))

    x_train, y_train, a_train = _coords_lista(cargas_train)
    fig.add_trace(go.Scatter(
        x=x_train, y=y_train,
        mode='markers',
        name=f'Treino ({n_train})',
        marker=dict(
            color=a_train,
            colorscale="Viridis",
            cmin=amin, cmax=amax,
            size=11, symbol='circle',
            line=dict(width=2, color='#2E7D32'),
            showscale=False,
        ),
        hovertemplate=(
            "<b>Treino</b><br>"
            "centro_x = %{x:.3f}<br>"
            "centro_y = %{y:.3f}<br>"
            "max |ρ̃(x,y)| = %{marker.color:.3e}<br>"
            "<extra></extra>"
        )
    ))

    x_val, y_val, a_val = _coords_lista(cargas_val)
    fig.add_trace(go.Scatter(
        x=x_val, y=y_val,
        mode='markers',
        name=f'Validação ({n_val})',
        marker=dict(
            color=a_val,
            colorscale="Viridis",
            cmin=amin, cmax=amax,
            size=11, symbol='square',
            line=dict(width=2, color='#0D47A1'),
            showscale=False,
        ),
        hovertemplate=(
            "<b>Validação</b><br>"
            "centro_x = %{x:.3f}<br>"
            "centro_y = %{y:.3f}<br>"
            "max |ρ̃(x,y)| = %{marker.color:.3e}<br>"
            "<extra></extra>"
        )
    ))

    x_test, y_test, a_test = _coords_lista(cargas_test)
    fig.add_trace(go.Scatter(
        x=x_test, y=y_test,
        mode='markers',
        name=f'Teste ({n_test})',
        marker=dict(
            color=a_test,
            colorscale="Viridis",
            cmin=amin, cmax=amax,
            size=11, symbol='diamond',
            line=dict(width=2, color='#F57F17'),
            showscale=False,
        ),
        hovertemplate=(
            "<b>Teste</b><br>"
            "centro_x = %{x:.3f}<br>"
            "centro_y = %{y:.3f}<br>"
            "max |ρ̃(x,y)| = %{marker.color:.3e}<br>"
            "<extra></extra>"
        )
    ))

    fig.update_layout(
        title=dict(
            text=f"<span style='font-size:20px; font-weight:bold;'>{titulo}</span><br><br>"
                 f"<span style='font-size:16px; color:#555555;'>"
                 f"Total: {total} Distribuições de Densidade de Carga | "
                 f"Treino: {n_train} ({n_train/total*100:.1f}%) | "
                 f"Validação: {n_val} ({n_val/total*100:.1f}%) | "
                 f"Teste: {n_test} ({n_test/total*100:.1f}%)</span>",
            x=0.5, y=0.95, font=dict(size=20)
        ),
        xaxis_title="x (Centro da componente)",
        yaxis_title="y (Centro da componente)",
        width=1200, height=900,
        legend=dict(
            title="Legenda",
            x=1.02, y=1.00,
            xanchor="left", yanchor="top",
            bgcolor='rgba(255, 255, 255, 0.9)',
            bordercolor='black',
            borderwidth=1,
            font=dict(size=12),
            itemclick="toggle",
            itemdoubleclick="toggleothers"
        ),
        hovermode='closest',
        plot_bgcolor='white',
        margin=dict(t=140, r=200),
        xaxis=dict(
            showgrid=False, zeroline=False,
            title_font=dict(size=16), tickfont=dict(size=14),
            scaleanchor="y", scaleratio=1,
        ),
        yaxis=dict(
            showgrid=False, zeroline=False,
            title_font=dict(size=16), tickfont=dict(size=14),
        ),
    )

    return fig

def cria_grafico_distribuicao_max_phi(
    cargas_train, cargas_val, cargas_test,
    parametros_carga,
    amplitudes_potencial,
    titulo="Distribuição das Amplitudes Máximas de Potencial Elétrico por Conjunto"
):

    n_train = len(cargas_train)
    n_val   = len(cargas_val)
    n_test  = len(cargas_test)
    total   = n_train + n_val + n_test

    todas_amplitudes = np.abs(list(amplitudes_potencial.values()))
    amin = 0.0
    amax = max(float(max(todas_amplitudes)), 1e-12)

    def _coords_lista(cargas):
        xs, ys, amps = [], [], []
        for carga_id in cargas:
            if hasattr(parametros_carga, 'loc'):
                if 'carga_id' in parametros_carga.columns:
                    row = parametros_carga.loc[parametros_carga['carga_id'] == carga_id].iloc[0]
                else:
                    row = parametros_carga.loc[carga_id]
            else:
                row = {k: v[carga_id] for k, v in parametros_carga.items()}
            if 'componentes' in row:
                comps = row['componentes']
                if isinstance(comps, str):
                    comps = json.loads(comps)
            else:
                comps = [{'cx': row['centro_x'], 'cy': row['centro_y']}]
            for c in comps:
                xs.append(float(c['cx']))
                ys.append(float(c['cy']))
                amps.append(abs(float(amplitudes_potencial[carga_id])))
        return xs, ys, amps

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=[None], y=[None],
        mode='markers',
        marker=dict(
            colorscale="Viridis",
            cmin=amin, cmax=amax,
            showscale=True,
            colorbar=dict(title="max |φ̃(x,y)|", x=1.02, len=0.55),
        ),
        showlegend=False,
        hoverinfo='skip',
        name='colorbar_phi_max',
    ))

    x_train, y_train, a_train = _coords_lista(cargas_train)
    fig.add_trace(go.Scatter(
        x=x_train, y=y_train,
        mode='markers',
        name=f'Treino ({n_train})',
        marker=dict(
            color=a_train,
            colorscale="Viridis",
            cmin=amin, cmax=amax,
            size=11, symbol='circle',
            line=dict(width=2, color='#2E7D32'),
            showscale=False,
        ),
        hovertemplate=(
            "<b>Treino</b><br>"
            "centro_x = %{x:.3f}<br>"
            "centro_y = %{y:.3f}<br>"
            "max |φ̃(x,y)| = %{marker.color:.3e}<br>"
            "<extra></extra>"
        )
    ))

    x_val, y_val, a_val = _coords_lista(cargas_val)
    fig.add_trace(go.Scatter(
        x=x_val, y=y_val,
        mode='markers',
        name=f'Validação ({n_val})',
        marker=dict(
            color=a_val,
            colorscale="Viridis",
            cmin=amin, cmax=amax,
            size=11, symbol='square',
            line=dict(width=2, color='#0D47A1'),
            showscale=False,
        ),
        hovertemplate=(
            "<b>Validação</b><br>"
            "centro_x = %{x:.3f}<br>"
            "centro_y = %{y:.3f}<br>"
            "max |φ̃(x,y)| = %{marker.color:.3e}<br>"
            "<extra></extra>"
        )
    ))

    x_test, y_test, a_test = _coords_lista(cargas_test)
    fig.add_trace(go.Scatter(
        x=x_test, y=y_test,
        mode='markers',
        name=f'Teste ({n_test})',
        marker=dict(
            color=a_test,
            colorscale="Viridis",
            cmin=amin, cmax=amax,
            size=11, symbol='diamond',
            line=dict(width=2, color='#F57F17'),
            showscale=False,
        ),
        hovertemplate=(
            "<b>Teste</b><br>"
            "centro_x = %{x:.3f}<br>"
            "centro_y = %{y:.3f}<br>"
            "max |φ̃(x,y)| = %{marker.color:.3e}<br>"
            "<extra></extra>"
        )
    ))

    fig.update_layout(
        title=dict(
            text=f"<span style='font-size:20px; font-weight:bold;'>{titulo}</span><br><br>"
                 f"<span style='font-size:16px; color:#555555;'>"
                 f"Total: {total} Distribuições de Potencial Elétrico | "
                 f"Treino: {n_train} ({n_train/total*100:.1f}%) | "
                 f"Validação: {n_val} ({n_val/total*100:.1f}%) | "
                 f"Teste: {n_test} ({n_test/total*100:.1f}%)</span>",
            x=0.5, y=0.95, font=dict(size=20)
        ),
        xaxis_title="x (Centro da componente)",
        yaxis_title="y (Centro da componente)",
        width=1200, height=900,
        legend=dict(
            title="Legenda",
            x=1.02, y=1.00,
            xanchor="left", yanchor="top",
            bgcolor='rgba(255, 255, 255, 0.9)',
            bordercolor='black',
            borderwidth=1,
            font=dict(size=12),
            itemclick="toggle",
            itemdoubleclick="toggleothers"
        ),
        hovermode='closest',
        plot_bgcolor='white',
        margin=dict(t=140, r=200),
        xaxis=dict(
            showgrid=False, zeroline=False,
            title_font=dict(size=16), tickfont=dict(size=14),
            scaleanchor="y", scaleratio=1,
        ),
        yaxis=dict(
            showgrid=False, zeroline=False,
            title_font=dict(size=16), tickfont=dict(size=14),
        ),
    )

    return fig

def cria_grafico_distribuicao_cargas(
    cargas_train, cargas_val, cargas_test,
    densidades_por_carga,
    parametros_carga,
    grid_x,
    grid_y,
    titulo="Distribuição de ρ̃ (x,y) por Conjunto de Dados"
):

    cargas_ids = list(densidades_por_carga.keys())
    n_cargas   = len(cargas_ids)

    n_train = len(cargas_train)
    n_val   = len(cargas_val)
    n_test  = len(cargas_test)
    total   = n_train + n_val + n_test

    amps_global = [float(np.max(np.abs(densidades_por_carga[c]))) for c in cargas_ids]
    amax = max(float(max(amps_global)), 1e-12)
    amin = -amax

    Xg, Yg = np.meshgrid(grid_x, grid_y, indexing="ij")
    xs = Xg.ravel(order="C")
    ys = Yg.ravel(order="C")

    set_train = set(cargas_train.tolist() if hasattr(cargas_train, 'tolist') else list(cargas_train))
    set_val   = set(cargas_val.tolist()   if hasattr(cargas_val,   'tolist') else list(cargas_val))
    set_test  = set(cargas_test.tolist()  if hasattr(cargas_test,  'tolist') else list(cargas_test))

    def _conjunto_de(carga_id):
        if carga_id in set_train:
            return "Treino"
        elif carga_id in set_val:
            return "Validação"
        elif carga_id in set_test:
            return "Teste"
        return "Desconhecido"

    fig = go.Figure()

    for i_carga, carga_id in enumerate(cargas_ids):
        rho2d = np.asarray(densidades_por_carga[carga_id])
        if rho2d.shape != Xg.shape:
            raise ValueError("Forneça uma malha bidimensional por campo.")
        zs = rho2d.ravel(order="C")
        visivel = (i_carga == 0)
        conjunto = _conjunto_de(carga_id)

        fig.add_trace(go.Scattergl(
            x=xs,
            y=ys,
            mode='markers',
            marker=dict(
                size=4,
                color=zs,
                colorscale="RdBu_r",
                cmin=amin, cmax=amax,
                showscale=False,
                line=dict(width=0),
            ),
            visible=visivel,
            name=f"Densidade de Carga {carga_id} (Dados de {conjunto})",
            showlegend=False,
            hovertemplate=(
                f"<b>Densidade de Carga {carga_id} (Dados de {conjunto})</b><br>"
                "x = %{x:.3f}<br>"
                "y = %{y:.3f}<br>"
                "ρ̃ = %{marker.color:.3e}<br>"
                "<extra></extra>"
            ),
        ))

    fig.add_trace(go.Scattergl(
        x=[None], y=[None],
        mode='markers',
        marker=dict(
            colorscale="RdBu_r",
            cmin=amin, cmax=amax,
            showscale=True,
            colorbar=dict(
                title="ρ̃ (x,y)",
                x=1.02,
                len=0.55,
            ),
        ),
        showlegend=False,
        hoverinfo='skip',
        name='colorbar_rho',
    ))

    n_tracos_dados = n_cargas
    botoes = []
    for i_carga, carga_id in enumerate(cargas_ids):
        visibilidade = [False] * n_tracos_dados + [True]
        visibilidade[i_carga] = True

        conjunto = _conjunto_de(carga_id)

        botoes.append(dict(
            label=f"ρ̃ (x,y) {carga_id} (Dados de {conjunto})",
            method="update",
            args=[
                {"visible": visibilidade},
                {"title.text":
                    f"<span style='font-size:20px; font-weight:bold;'>{titulo}</span><br><br>"
                    f"<span style='font-size:16px; color:#555555;'>"
                    f"Densidade de Carga {carga_id}: Dados de <b>{conjunto}</b> | "
                    f"Treino: {n_train} | Validação: {n_val} | Teste: {n_test}</span>"}
            ],
        ))

    fig.update_layout(
        title=dict(
            text=f"<span style='font-size:20px; font-weight:bold;'>{titulo}</span><br><br>"
                 f"<span style='font-size:16px; color:#555555;'>"
                 f"Treino: {n_train} | Validação: {n_val} | Teste: {n_test}</span>",
            x=0.5, y=0.95, font=dict(size=20)
        ),
        updatemenus=[dict(
            type="dropdown",
            buttons=botoes,
            direction="down",
            x=1.02, y=0.95,
            xanchor="left", yanchor="top",
            showactive=True,
            bgcolor="white", bordercolor="black",
            font=dict(size=13),
        )],
        xaxis_title="x",
        yaxis_title="y",
        width=1200, height=900,
        hovermode='closest',
        plot_bgcolor='white',
        margin=dict(t=140, r=180),
        xaxis=dict(
            showgrid=False, zeroline=False,
            title_font=dict(size=16), tickfont=dict(size=14),
            scaleanchor="y", scaleratio=1,
        ),
        yaxis=dict(
            showgrid=False, zeroline=False,
            title_font=dict(size=16), tickfont=dict(size=14),
        ),
    )

    return fig

def cria_grafico_historico_treinamento(
    history: Dict,
    titulo: str = "Evolução da Função de Custo Durante o Treinamento"
) -> go.Figure:

    epochs = list(range(1, len(history['train_loss']) + 1))

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=epochs,
        y=history['train_loss'],
        mode='lines',
        name='Loss de Treino',
        line=dict(color='#2E7D32', width=2),
        hovertemplate=(
            "<b>Loss de Treino</b><br>" +
            "Época: %{x}<br>" +
            "Loss: %{y:.6f}<br>" +
            "<extra></extra>"
        )
    ))

    fig.add_trace(go.Scatter(
        x=epochs,
        y=history['val_loss'],
        mode='lines',
        name='Loss de Validação',
        line=dict(color='#B71C1C', width=2),
        hovertemplate=(
            "<b>Loss de Validação</b><br>" +
            "Época: %{x}<br>" +
            "Loss: %{y:.6f}<br>" +
            "<extra></extra>"
        )
    ))

    fig.update_layout(
        title=dict(
            text=f"<span style='font-size:20px; font-weight:bold;'>{titulo}</span><br><br>",
            x=0.5,
            y=0.95,
            font=dict(size=16)
        ),
        xaxis_title="Época",
        yaxis_title="Função de Custo",
        width=1400,
        height=800,
        legend=dict(
            title="Legenda",
            x=0.85,
            y=0.95,
            xanchor='left',
            yanchor='top',
            bgcolor='rgba(255, 255, 255, 0.95)',
            bordercolor='gray',
            borderwidth=1,
            font=dict(size=14),
            itemclick="toggle",
            itemdoubleclick="toggleothers"
        ),
        hovermode='closest',
        plot_bgcolor='white',
        paper_bgcolor='white',
        margin=dict(t=150, b=80, l=80, r=80),
        xaxis=dict(
            showgrid=True,
            gridcolor='lightgray',
            gridwidth=0.5,
            zeroline=True,
            zerolinecolor='lightgray',
            zerolinewidth=1,
            title_font=dict(size=16),
            tickfont=dict(size=14)
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor='lightgray',
            gridwidth=0.5,
            zeroline=True,
            zerolinecolor='lightgray',
            zerolinewidth=1,
            title_font=dict(size=16),
            tickfont=dict(size=14),
            type='log'
        )
    )

    return fig

def cria_grafico_previsoes_espaco_fases(
    phi_pred,
    phi_true,
    rho_inputs,
    parametros_cargas,
    x_grid,
    y_grid,
    titulo="Potencial Elétrico Real vs Previsto"
):

    phi_pred = np.asarray(phi_pred)
    phi_true = np.asarray(phi_true)

    x_grid = np.asarray(x_grid)
    y_grid = np.asarray(y_grid)

    if phi_pred.shape != phi_true.shape or not phi_true.size:
        raise ValueError("Previsões e alvos incompatíveis.")
    if not np.isfinite(phi_pred).all() or not np.isfinite(phi_true).all():
        raise ValueError("Potenciais contêm NaN ou infinito.")
    if phi_true.ndim == 4:
        if phi_true.shape[1:] != (2, len(x_grid), len(y_grid)):
            raise ValueError("Dimensão inválida dos campos acoplados.")
        indices = np.repeat(np.arange(min(len(phi_true), 10)), 2)
        parametros_cargas = parametros_cargas.iloc[indices].reset_index(drop=True).copy()
        campos = np.tile([1, 2], len(indices) // 2)
        for i, campo in enumerate(campos):
            for destino, origem in [('configuracao_fisica', f'configuracao_campo_{campo}'), ('n_componentes', f'n_componentes_campo_{campo}')]:
                if origem in parametros_cargas.columns:
                    parametros_cargas.loc[i, destino] = parametros_cargas.loc[i, origem]
        ids = parametros_cargas.get('carga_id', indices)
        parametros_cargas['carga_id'] = [f'{v} | Campo {c}' for v, c in zip(ids, campos)]
        phi_true = phi_true[:10].reshape(-1, len(x_grid), len(y_grid))
        phi_pred = phi_pred[:10].reshape(phi_true.shape)
        n = len(phi_true)
    else:
        n = min(len(phi_true), 10)
    if phi_true.ndim != 3 or phi_true.shape[1:] != (len(x_grid), len(y_grid)):
        raise ValueError("Dimensão inválida da malha.")

    ix = np.argsort(x_grid)
    iy = np.argsort(y_grid)

    x = x_grid[ix]
    y = y_grid[iy]

    eps = 1e-12

    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=(
            "Potencial Elétrico Real",
            "Potencial Elétrico Previsto",
            "Erro Relativo (%)"
        ),
        horizontal_spacing=0.12
    )

    titulos = []

    for i in range(n):

        real = phi_true[i]
        previsto = phi_pred[i]

        erro = previsto - real

        erro_relativo = np.divide(
            np.abs(erro),
            np.abs(real),
            out=np.full_like(real, np.nan, dtype=float),
            where=np.abs(real) > eps
        ) * 100

        norma_real = np.linalg.norm(real)

        erro_relativo_l2 = (
            100 * np.linalg.norm(erro) / norma_real
            if norma_real > eps
            else np.nan
        )

        rmse = np.sqrt(
            mean_squared_error(
                real.ravel(),
                previsto.ravel()
            )
        )

        r2 = (
            r2_score(real.ravel(), previsto.ravel())
            if np.ptp(real) > eps
            else np.nan
        )

        real_ord = real[np.ix_(ix, iy)].T
        previsto_ord = previsto[np.ix_(ix, iy)].T

        erro_ord = erro_relativo[np.ix_(ix, iy)].T

        limite_phi = max(
            np.max(np.abs(real)),
            np.max(np.abs(previsto)),
            eps
        )

        erros_validos = erro_relativo[
            np.isfinite(erro_relativo)
        ]

        limite_erro = (
            max(np.max(erros_validos), eps)
            if erros_validos.size > 0
            else 1.0
        )

        parametros = parametros_cargas.iloc[i]

        carga_id = parametros.get('carga_id', i)

        configuracao = parametros.get(
            'configuracao_fisica', ''
        )

        n_componentes = parametros.get(
            'n_componentes', ''
        )

        titulos.append(
            f"{titulo}<br>"
            f"Carga {carga_id} | "
            f"{configuracao} | "
            f"K = {n_componentes} | "
            f"RMSE = {rmse:.4f} | "
            f"R² = {r2:.6f} | "
            f"Erro Relativo L2 = {erro_relativo_l2:.4f}%"
        )

        fig.add_trace(
            go.Contour(
                x=x,
                y=y,
                z=real_ord,
                colorscale="RdBu_r",
                zmin=-limite_phi,
                zmax=limite_phi,
                autocontour=False,
                contours=dict(
                    start=-limite_phi,
                    end=limite_phi,
                    size=2 * limite_phi / 20
                ),
                line=dict(width=0.5, smoothing=0),
                showscale=False,
                visible=(i == 0)
            ),
            row=1,
            col=1
        )

        fig.add_trace(
            go.Contour(
                x=x,
                y=y,
                z=previsto_ord,
                colorscale="RdBu_r",
                zmin=-limite_phi,
                zmax=limite_phi,
                autocontour=False,
                contours=dict(
                    start=-limite_phi,
                    end=limite_phi,
                    size=2 * limite_phi / 20
                ),
                line=dict(width=0.5, smoothing=0),
                colorbar=dict(
                    title="Potencial",
                    x=0.65
                ),
                showscale=True,
                visible=(i == 0)
            ),
            row=1,
            col=2
        )

        fig.add_trace(
            go.Contour(
                x=x,
                y=y,
                z=erro_ord,
                colorscale="Viridis",
                zmin=0,
                zmax=limite_erro,
                autocontour=False,
                contours=dict(
                    start=0,
                    end=limite_erro,
                    size=limite_erro / 20
                ),
                line=dict(width=0.5, smoothing=0),
                connectgaps=False,
                colorbar=dict(
                    title="Erro Relativo (%)",
                    x=1.02
                ),
                showscale=True,
                visible=(i == 0)
            ),
            row=1,
            col=3
        )

    botoes = []

    for i in range(n):

        visibilidade = [False] * (3 * n)

        visibilidade[3 * i:3 * i + 3] = [
            True, True, True
        ]

        botoes.append(
            dict(
                label=f"Sistema {parametros_cargas.iloc[i].get('carga_id', i)}",
                method="update",
                args=[
                    {"visible": visibilidade},
                    {"title": titulos[i]}
                ]
            )
        )

    fig.update_layout(
        title=dict(
            text=titulos[0],
            x=0.5
        ),
        width=1800,
        height=750,
        template="plotly_white",
        updatemenus=[
            dict(
                buttons=botoes,
                direction="down",
                x=1.02,
                y=1.00,
                xanchor="left",
                yanchor="top",
                showactive=True
            )
        ]
    )

    for col in range(1, 4):

        fig.update_xaxes(
            title_text="x",
            row=1,
            col=col
        )

        fig.update_yaxes(
            title_text="y",
            scaleanchor="x" if col == 1 else f"x{col}",
            scaleratio=1,
            row=1,
            col=col
        )

    return fig

def cria_grafico_real_previsto_mlp(
    predictions,
    y_true,
    titulo="Previsões do Modelo MLP",
    pesos_espaciais=None
):

    predictions = np.asarray(predictions, dtype=float)
    y_true = np.asarray(y_true, dtype=float)

    if predictions.shape != y_true.shape or not y_true.size:
        raise ValueError("Previsões e alvos incompatíveis.")

    if not np.isfinite(predictions).all() or not np.isfinite(y_true).all():
        raise ValueError("Previsões ou alvos contêm NaN ou infinito.")

    y_pred_flat = predictions.ravel()
    y_true_flat = y_true.ravel()

    eps = 1e-12

    erro = y_pred_flat - y_true_flat

    erro_relativo = np.divide(
        np.abs(erro),
        np.abs(y_true_flat),
        out=np.full_like(y_true_flat, np.nan),
        where=np.abs(y_true_flat) > eps
    ) * 100

    norma_real = np.linalg.norm(y_true_flat)

    erro_relativo_l2 = (
        100 * np.linalg.norm(erro) / norma_real
        if norma_real > eps else np.nan
    )

    rmse = np.sqrt(mean_squared_error(y_true_flat, y_pred_flat))
    r2 = r2_score(y_true_flat, y_pred_flat) if np.ptp(y_true_flat) > eps else np.nan

    texto_wrmse = ""

    if pesos_espaciais is not None:

        w = np.asarray(pesos_espaciais, dtype=float).ravel()

        if (
            w.size == 0
            or y_true.size % w.size != 0
            or not np.isfinite(w).all()
            or np.any(w < 0)
            or w.sum() <= 0
        ):
            raise ValueError("Pesos incompatíveis com os vetores da malha.")

        wrmse = np.sqrt(
            np.mean(
                np.sum(
                    (predictions - y_true).reshape(-1, w.size)**2 * (w / w.sum()),
                    axis=1
                )
            )
        )

        texto_wrmse = f" | WRMSE: {wrmse:.4e}"

    idx = np.linspace(
        0,
        y_true_flat.size - 1,
        min(100000, y_true_flat.size),
        dtype=int
    )

    idx_erro = idx[np.isfinite(erro_relativo[idx])]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Real vs. Previsto",
            "Erro Relativo vs. Valor Real"
        ),
        horizontal_spacing=0.12
    )

    fig.add_trace(
        go.Scattergl(
            x=y_true_flat[idx],
            y=y_pred_flat[idx],
            mode='markers',
            name='Real vs. Previsto',
            marker=dict(
                color='#BF360C',
                size=3,
                opacity=0.5,
                symbol='circle'
            ),
            hovertemplate=(
                "Real: %{x:.3e}<br>"
                "Previsto: %{y:.3e}<extra></extra>"
            )
        ),
        row=1,
        col=1
    )

    min_val = min(y_true_flat.min(), y_pred_flat.min())
    max_val = max(y_true_flat.max(), y_pred_flat.max())

    fig.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode='lines',
            name='Referência (y=x)',
            line=dict(color='#1B5E20', width=2, dash='dot'),
            hovertemplate='Referência: %{x:.3e}<extra></extra>'
        ),
        row=1,
        col=1
    )

    fig.add_trace(
        go.Scattergl(
            x=y_true_flat[idx_erro],
            y=erro_relativo[idx_erro],
            mode='markers',
            name='Erro Relativo vs. φ̃ real',
            marker=dict(
                color='#1565C0',
                size=3,
                opacity=0.5,
                symbol='diamond'
            ),
            hovertemplate=(
                "φ̃ real: %{x:.3e}<br>"
                "Erro Relativo: %{y:.4f}%<extra></extra>"
            )
        ),
        row=1,
        col=2
    )

    fig.update_layout(
        title=dict(
            text=(
                f"<b>{titulo}</b><br><br>"
                f"<sup>RMSE: {rmse:.4e}{texto_wrmse} | "
                f"R²: {r2:.4f} | "
                f"Erro Relativo L2: {erro_relativo_l2:.4f}%</sup>"
            ),
            x=0.5,
            y=0.95,
            font=dict(size=20)
        ),
        width=1500,
        height=700,
        legend=dict(
            title="Legenda",
            x=1.02,
            y=0.95,
            xanchor="left",
            yanchor="top",
            bgcolor='rgba(255, 255, 255, 0.9)',
            bordercolor='black',
            borderwidth=1,
            font=dict(size=14)
        ),
        hovermode='closest',
        plot_bgcolor='white',
        paper_bgcolor='white',
        margin=dict(t=140, r=160, b=60, l=60)
    )

    fig.update_xaxes(
        title_text="φ̃ (x,y) Real",
        row=1, col=1,
        showgrid=False,
        zeroline=True,
        zerolinecolor='darkgray'
    )

    fig.update_yaxes(
        title_text="φ̃ (x,y) Previsto",
        row=1, col=1,
        showgrid=False,
        zeroline=True,
        zerolinecolor='darkgray',
        scaleanchor="x",
        scaleratio=1
    )

    fig.update_xaxes(
        title_text="φ̃ (x,y) Real",
        row=1, col=2,
        showgrid=True,
        gridcolor='lightgray'
    )

    fig.update_yaxes(
        title_text="Erro Relativo (%)",
        row=1, col=2,
        showgrid=True,
        gridcolor='lightgray',
        type='linear'
    )

    return fig