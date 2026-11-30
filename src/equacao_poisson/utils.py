"""
Utilitários para o pipeline da equação de Poisson 2D em eletrostática.
"""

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
    """Formata número no padrão brasileiro com 3 casas decimais."""
    try:
        valor = float(numero)
        return f"{valor:.3f}".replace('.', ',')
    except (ValueError, TypeError):
        return str(numero)


def viridis_deslocado(i_carga):
    """
    Gera uma escala de cores baseada no Viridis, mas deslocada no espectro
    conforme o índice da carga.
    """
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
    """
    Visualiza a densidade de carga e o potencial elétrico
    obtidos pelo método espectral de Chebyshev.
    """

    n_cargas = solucao['n_cargas']
    N = solucao['N']

    x = np.asarray(solucao['x'])
    y = np.asarray(solucao['y'])

    cargas = np.asarray(solucao['cargas'])
    potenciais = np.asarray(solucao['potencial'])

    # ----------------------------------------------------------
    # 1. Validação dos dados
    # ----------------------------------------------------------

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

    # ----------------------------------------------------------
    # 2. Identificação das distribuições
    # ----------------------------------------------------------

    # Compatível com o nodes.py atual, mesmo quando
    # os identificadores originais não são fornecidos.

    carga_ids = solucao.get(
        'carga_ids',
        list(range(n_cargas))
    )

    configuracoes = solucao.get(
        'configuracoes_fisicas',
        ['Não informada'] * n_cargas
    )

    # ----------------------------------------------------------
    # 3. Ordenação das coordenadas
    # ----------------------------------------------------------

    # Os pontos de Chebyshev são originalmente decrescentes.
    # A ordenação é realizada apenas para visualização.

    ix = np.argsort(x)
    iy = np.argsort(y)

    x = x[ix]
    y = y[iy]

    # ----------------------------------------------------------
    # 4. Escalas globais simétricas
    # ----------------------------------------------------------

    eps = 1e-12

    rho_lim = max(
        float(np.abs(cargas).max()),
        eps
    )

    phi_lim = max(
        float(np.abs(potenciais).max()),
        eps
    )

    # ----------------------------------------------------------
    # 5. Criação dos subplots
    # ----------------------------------------------------------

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

    # ----------------------------------------------------------
    # 6. Gráficos de densidade e potencial
    # ----------------------------------------------------------

    for i_carga in range(n_cargas):

        rho_plano = cargas[i_carga][np.ix_(ix, iy)]
        phi_plano = potenciais[i_carga][np.ix_(ix, iy)]

        visivel = (i_carga == 0)

        carga_id = carga_ids[i_carga]
        configuracao = configuracoes[i_carga]

        # Limites individuais simétricos.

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

        # ------------------------------------------------------
        # Densidade de carga
        # ------------------------------------------------------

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

        # ------------------------------------------------------
        # Potencial elétrico
        # ------------------------------------------------------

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

    # ----------------------------------------------------------
    # 7. Pontos de colocação de Chebyshev
    # ----------------------------------------------------------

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

                name='Malha de Chebyshev',

                showlegend=False,
                hoverinfo='skip',
                visible=False,
            ),

            row=1,
            col=coluna,
        )

    # ----------------------------------------------------------
    # 8. Dropdown de seleção das distribuições
    # ----------------------------------------------------------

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

    # ----------------------------------------------------------
    # 9. Dropdown das escalas de cores
    # ----------------------------------------------------------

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

    # ----------------------------------------------------------
    # 10. Controle da visualização da malha
    # ----------------------------------------------------------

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

    # ----------------------------------------------------------
    # 11. Layout
    # ----------------------------------------------------------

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

            # Seleção da distribuição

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

            # Seleção da escala de cores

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

            # Visualização da malha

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

    # ----------------------------------------------------------
    # 12. Eixos do gráfico de densidade
    # ----------------------------------------------------------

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

    # ----------------------------------------------------------
    # 13. Eixos do gráfico de potencial
    # ----------------------------------------------------------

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
    """
    Cria gráfico 2D com a distribuição espacial (centro_x, centro_y) das
    cargas de cada conjunto (treino/validação/teste), com o marcador de cada
    carga colorido pelo valor máximo de ρ̃ (x,y).

    Uma cor fixa por conjunto (verde, azul, laranja) distingue treino,
    validação e teste. A intensidade da cor (na escala Viridis) reflete
    a amplitude máxima de ρ̃ (x,y) da carga.
    """

    n_train = len(cargas_train)
    n_val   = len(cargas_val)
    n_test  = len(cargas_test)
    total   = n_train + n_val + n_test

    # escala de cores global (todas as cargas compartilham o mesmo range)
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

    # treino (círculos, borda verde)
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

    # validação (quadrados, borda azul)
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

    # teste (losangos, borda laranja)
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
            "ρ̃ (x,y) = %{marker.color:.3e}<br>"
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
    """
    Cria gráfico 2D com a distribuição espacial (centro_x, centro_y) das
    cargas de cada conjunto (treino/validação/teste), com o marcador de cada
    carga colorido pelo valor máximo de φ̃.

    Uma cor fixa por conjunto (verde, azul, laranja) distingue treino,
    validação e teste. A intensidade da cor (na escala Viridis) reflete
    a amplitude máxima de φ̃ (x,y) da carga.
    """

    n_train = len(cargas_train)
    n_val   = len(cargas_val)
    n_test  = len(cargas_test)
    total   = n_train + n_val + n_test

    # escala de cores global (todas as cargas compartilham o mesmo range)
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

    # treino (círculos, borda verde)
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

    # validação (quadrados, borda azul)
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

    # teste (losangos, borda laranja)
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
            "φ̃ (x,y) = %{marker.color:.3e}<br>"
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
    """
    Cria gráfico com TODOS os pontos da malha de integração numérica, coloridos
    pelo valor de ρ̃(x,y) da carga atualmente selecionada no dropdown.
    """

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
    xs = Xg.ravel(order="F")
    ys = Yg.ravel(order="F")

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
        rho2d = densidades_por_carga[carga_id]
        zs = rho2d.ravel(order="F")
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
    """
    Cria gráfico da evolução das funções de custo de treino e validação ao
    longo das épocas (loss em escala).
    """

    epochs = list(range(1, len(history['train_loss']) + 1))

    fig = go.Figure()

    # função de custo de treino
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

    # loss de validação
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
        yaxis_title="Função de Custo (MSE / MSE ponderado)",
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
    titulo="Dados Reais vs Previsões do Modelo"
):
    """
    Cria três painéis de curvas de nível:

    - Potencial elétrico real (solução espectral).
    - Potencial elétrico previsto (MLP).
    - Erro absoluto entre as soluções.

    Cada distribuição possui uma escala de cores simétrica
    individual, compartilhada entre o potencial real e o previsto.

    O erro absoluto possui uma escala de cores independente.

    Preserva a assinatura original e as métricas RMSE, WRMSE e R².
    """

    phi_pred = np.asarray(phi_pred)
    phi_true = np.asarray(phi_true)

    x_grid = np.asarray(x_grid)
    y_grid = np.asarray(y_grid)

    n_cargas = phi_pred.shape[0]

    if (
        n_cargas == 0
        or phi_pred.shape != phi_true.shape
        or phi_pred.shape[1:] != (len(x_grid), len(y_grid))
    ):
        raise ValueError("Potenciais incompatíveis com a malha.")

    # ==========================================================
    # Pesos espaciais de Clenshaw-Curtis
    # ==========================================================

    pesos = []

    for grid in (x_grid, y_grid):

        N = len(grid) - 1

        if N < 2:
            raise ValueError("A malha GLC deve ter N >= 2.")

        theta = np.pi * np.arange(N + 1) / N

        esperado = (
            (max(grid) + min(grid)) / 2
            + (max(grid) - min(grid)) / 2 * np.cos(theta)
        )

        if not (
            np.allclose(grid, esperado)
            or np.allclose(grid, esperado[::-1])
        ):
            raise ValueError(
                "A quadratura requer coordenadas GLC ordenadas."
            )

        w = np.zeros(N + 1)
        v = np.ones(N - 1)

        if N % 2 == 0:

            w[0] = w[-1] = 1 / (N**2 - 1)

            for k in range(1, N // 2):

                v -= (
                    2 * np.cos(2 * k * theta[1:-1])
                    / (4 * k**2 - 1)
                )

            v -= (
                np.cos(N * theta[1:-1])
                / (N**2 - 1)
            )

        else:

            w[0] = w[-1] = 1 / N**2

            for k in range(1, (N + 1) // 2):

                v -= (
                    2 * np.cos(2 * k * theta[1:-1])
                    / (4 * k**2 - 1)
                )

        w[1:-1] = 2 * v / N

        pesos.append(w / w.sum())

    pesos_2d = np.outer(*pesos)

    # ==========================================================
    # Ordenação das coordenadas da malha GLC
    # ==========================================================

    idx_x = np.argsort(x_grid)
    idx_y = np.argsort(y_grid)

    x_plot = x_grid[idx_x]
    y_plot = y_grid[idx_y]

    MAX_CARGAS_VIS = min(10, n_cargas)

    # ==========================================================
    # Criação dos três painéis
    # ==========================================================

    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=(
            "Potencial Elétrico Real (Método Espectral)",
            "Potencial Elétrico Previsto (MLP)",
            "Erro Absoluto"
        ),
        horizontal_spacing=0.12,
    )

    # ==========================================================
    # Construção das curvas de nível por distribuição
    # ==========================================================

    for i_carga in range(MAX_CARGAS_VIS):

        visivel = (i_carga == 0)

        potencial_real = phi_true[i_carga]
        potencial_previsto = phi_pred[i_carga]

        erro_absoluto = np.abs(
            potencial_real - potencial_previsto
        )

        # Escala simétrica individual compartilhada entre
        # o potencial real e o previsto.

        phi_vmax = max(
            float(np.abs(potencial_real).max()),
            float(np.abs(potencial_previsto).max()),
            1e-12,
        )

        phi_vmin = -phi_vmax

        # Escala independente para o erro absoluto.

        erro_vmax = max(
            float(erro_absoluto.max()),
            1e-12,
        )

        # Ordenação das matrizes e transposição para o Plotly.
        # As matrizes originais possuem organização (x, y).
        # O go.Contour espera organização (y, x).

        z_real = potencial_real[np.ix_(idx_x, idx_y)].T

        z_previsto = potencial_previsto[
            np.ix_(idx_x, idx_y)
        ].T

        z_erro = erro_absoluto[
            np.ix_(idx_x, idx_y)
        ].T

        # ======================================================
        # Painel 1: potencial elétrico real
        # ======================================================

        fig.add_trace(
            go.Contour(
                x=x_plot,
                y=y_plot,
                z=z_real,

                colorscale="RdBu_r",
                zmin=phi_vmin,
                zmax=phi_vmax,
                zauto=False,

                autocontour=False,

                contours=dict(
                    start=phi_vmin,
                    end=phi_vmax,
                    size=(phi_vmax - phi_vmin) / 20,
                    coloring="fill",
                    showlines=True,
                ),

                line=dict(
                    width=0.5,
                    color="rgba(0, 0, 0, 0.25)",
                    smoothing=0,
                ),

                showscale=False,
                visible=visivel,
                showlegend=False,

                name=f"Potencial real {i_carga}",

                hovertemplate=(
                    "<b>Potencial Elétrico Real</b><br>"
                    "x = %{x:.3f}<br>"
                    "y = %{y:.3f}<br>"
                    "φ̃ = %{z:.6e}<br>"
                    "<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )

        # ======================================================
        # Painel 2: potencial elétrico previsto
        # ======================================================

        fig.add_trace(
            go.Contour(
                x=x_plot,
                y=y_plot,
                z=z_previsto,

                colorscale="RdBu_r",
                zmin=phi_vmin,
                zmax=phi_vmax,
                zauto=False,

                autocontour=False,

                contours=dict(
                    start=phi_vmin,
                    end=phi_vmax,
                    size=(phi_vmax - phi_vmin) / 20,
                    coloring="fill",
                    showlines=True,
                ),

                line=dict(
                    width=0.5,
                    color="rgba(0, 0, 0, 0.25)",
                    smoothing=0,
                ),

                showscale=True,

                colorbar=dict(
                    title="φ̃(x,y)",
                    x=0.65,
                    xanchor="left",
                    len=0.70,
                    thickness=15,
                    tickformat=".2e",
                ),

                visible=visivel,
                showlegend=False,

                name=f"Potencial previsto {i_carga}",

                hovertemplate=(
                    "<b>Potencial Elétrico Previsto</b><br>"
                    "x = %{x:.3f}<br>"
                    "y = %{y:.3f}<br>"
                    "φ̃ = %{z:.6e}<br>"
                    "<extra></extra>"
                ),
            ),
            row=1,
            col=2,
        )

        # ======================================================
        # Painel 3: erro absoluto
        # ======================================================

        fig.add_trace(
            go.Contour(
                x=x_plot,
                y=y_plot,
                z=z_erro,

                colorscale="Viridis",
                zmin=0,
                zmax=erro_vmax,
                zauto=False,

                autocontour=False,

                contours=dict(
                    start=0,
                    end=erro_vmax,
                    size=erro_vmax / 20,
                    coloring="fill",
                    showlines=True,
                ),

                line=dict(
                    width=0.5,
                    color="rgba(0, 0, 0, 0.25)",
                    smoothing=0,
                ),

                showscale=True,

                colorbar=dict(
                    title="Erro absoluto",
                    x=1.02,
                    xanchor="left",
                    len=0.70,
                    thickness=15,
                    tickformat=".2e",
                ),

                visible=visivel,
                showlegend=False,

                name=f"Erro absoluto {i_carga}",

                hovertemplate=(
                    "<b>Erro Absoluto</b><br>"
                    "x = %{x:.3f}<br>"
                    "y = %{y:.3f}<br>"
                    "|φ̃ real − φ̃ previsto| = %{z:.6e}<br>"
                    "<extra></extra>"
                ),
            ),
            row=1,
            col=3,
        )

    # ==========================================================
    # Métricas individuais por distribuição
    # ==========================================================

    def _metricas_carga(i_carga):

        y_true = phi_true[i_carga].flatten()
        y_pred = phi_pred[i_carga].flatten()

        rmse = float(
            np.sqrt(mean_squared_error(y_true, y_pred))
        )

        r2 = (
            float(r2_score(y_true, y_pred))
            if np.ptp(y_true) > 0
            else np.nan
        )

        wrmse = float(
            np.sqrt(
                np.sum(
                    pesos_2d
                    * (
                        phi_pred[i_carga]
                        - phi_true[i_carga]
                    )**2
                )
            )
        )

        erro_maximo = float(
            np.abs(
                phi_pred[i_carga]
                - phi_true[i_carga]
            ).max()
        )

        return rmse, wrmse, r2, erro_maximo

    # ==========================================================
    # Subtítulo com identificação e métricas
    # ==========================================================

    def _subtitulo_carga(i_carga):

        rmse, wrmse, r2, erro_maximo = _metricas_carga(
            i_carga
        )

        r2_texto = (
            f"{r2:.6f}"
            if np.isfinite(r2)
            else "Indefinido"
        )

        if hasattr(parametros_cargas, "iloc"):

            dados = parametros_cargas.iloc[i_carga]

            carga_id = dados.get("carga_id", i_carga)

            configuracao = dados.get(
                "configuracao_fisica", ""
            )

            n_componentes = dados.get(
                "n_componentes", ""
            )

        else:

            carga_id = parametros_cargas.get(
                "carga_id", range(n_cargas)
            )[i_carga]

            configuracao = parametros_cargas.get(
                "configuracao_fisica", [""] * n_cargas
            )[i_carga]

            n_componentes = parametros_cargas.get(
                "n_componentes", [""] * n_cargas
            )[i_carga]

        return (
            f"Distribuição {i_carga} | "
            f"Carga ID: {carga_id} | "
            f"Tipo: {configuracao} | "
            f"K = {n_componentes}<br>"
            f"RMSE = {rmse:.3e} | "
            f"WRMSE = {wrmse:.3e} | "
            f"R² = {r2_texto} | "
            f"Erro máximo = {erro_maximo:.3e}"
        )

    # ==========================================================
    # Menu interativo de seleção das distribuições
    # ==========================================================

    n_tracos_dados = 3 * MAX_CARGAS_VIS

    botoes = []

    for i_carga in range(MAX_CARGAS_VIS):

        visibilidade = [False] * n_tracos_dados

        visibilidade[3 * i_carga] = True
        visibilidade[3 * i_carga + 1] = True
        visibilidade[3 * i_carga + 2] = True

        botoes.append(
            dict(
                label=f"Distribuição {i_carga}",

                method="update",

                args=[
                    {
                        "visible": visibilidade
                    },
                    {
                        "title.text": (
                            f"<span style='font-size:20px; "
                            f"font-weight:bold;'>{titulo}</span>"
                            f"<br><br>"
                            f"<span style='font-size:14px; "
                            f"color:#555555;'>"
                            f"{_subtitulo_carga(i_carga)}"
                            f"</span>"
                        )
                    }
                ],
            )
        )

    # ==========================================================
    # Configuração do layout
    # ==========================================================

    fig.update_layout(

        title=dict(
            text=(
                f"<span style='font-size:20px; "
                f"font-weight:bold;'>{titulo}</span>"
                f"<br><br>"
                f"<span style='font-size:14px; "
                f"color:#555555;'>"
                f"{_subtitulo_carga(0)}</span>"
            ),
            x=0.5,
            y=0.97,
            xanchor="center",
            font=dict(size=20),
        ),

        updatemenus=[
            dict(
                type="dropdown",
                buttons=botoes,
                direction="down",
                x=1.0,
                y=1.12,
                xanchor="right",
                yanchor="top",
                showactive=True,
                bgcolor="white",
                bordercolor="black",
                font=dict(size=13),
            )
        ],

        width=1800,
        height=750,

        hovermode="closest",

        plot_bgcolor="white",
        paper_bgcolor="white",

        margin=dict(
            t=200,
            r=150,
            b=70,
            l=70,
        ),
    )

    # ==========================================================
    # Configuração dos eixos espaciais
    # ==========================================================

    for col in range(1, 4):

        eixo_x = "x" if col == 1 else f"x{col}"

        fig.update_xaxes(
            title_text="x",
            range=[x_plot.min(), x_plot.max()],
            showgrid=False,
            zeroline=False,
            constrain="domain",
            row=1,
            col=col,
        )

        fig.update_yaxes(
            title_text="y",
            range=[y_plot.min(), y_plot.max()],
            scaleanchor=eixo_x,
            scaleratio=1,
            showgrid=False,
            zeroline=False,
            constrain="domain",
            row=1,
            col=col,
        )

    return fig


def cria_grafico_real_previsto_mlp(
    predictions,
    y_true,
    titulo="Previsões do Modelo MLP",
    pesos_espaciais=None
):
    """
    Cria uma figura com dois painéis lado a lado:
      - esquerda: dispersão real vs. previsto (y=x)
      - direita:  dispersão do erro absoluto |previsto − real| em função
                  do valor real φ̃

    Cada linha de `predictions` e `y_true` corresponde a uma distribuição de
    carga completa (malha inteira achatada). Os arrays são achatados para
    agregação visual ponto a ponto de todas as cargas × todos os pontos da
    malha.
    """

    predictions = np.asarray(predictions)
    y_true = np.asarray(y_true)
    if predictions.shape != y_true.shape or not y_true.size:
        raise ValueError("Previsões e alvos incompatíveis.")
    y_pred_flat = predictions.flatten() if predictions.ndim > 1 else predictions
    y_true_flat = y_true.flatten()     if y_true.ndim     > 1 else y_true

    # erro absoluto ponto a ponto
    erro_absoluto = np.abs(y_pred_flat - y_true_flat)

    rmse = float(np.sqrt(mean_squared_error(y_true_flat, y_pred_flat)))
    r2   = float(r2_score(y_true_flat, y_pred_flat))

    texto_wrmse = ""
    if pesos_espaciais is not None:
        w = np.asarray(pesos_espaciais, dtype=float).ravel()
        if y_true.ndim != 2 or w.size != y_true.shape[1] or not np.isfinite(w).all() or np.any(w < 0) or w.sum() <= 0:
            raise ValueError("Pesos incompatíveis com os vetores da malha.")
        wrmse = np.sqrt(np.mean(np.sum((predictions-y_true)**2 * (w/w.sum()), axis=1)))
        texto_wrmse = f" | WRMSE: {wrmse:.4e}"

    # Limite apenas visual; métricas calculadas sobre todos os pontos.
    idx = np.linspace(0, y_true_flat.size-1, min(100000, y_true_flat.size), dtype=int)
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Real vs. Previsto",
                        "Erro Absoluto vs. Valor Real"),
        horizontal_spacing=0.12,
    )

    # -----------------------------------------------------------------
    # dispersão real vs. previsto
    # -----------------------------------------------------------------
    fig.add_trace(
        go.Scattergl(
            x=y_true_flat[idx],
            y=y_pred_flat[idx],
            mode='markers',
            name='Real vs. Previsto',
            marker=dict(color='#BF360C', size=3, opacity=0.5, symbol='circle'),
            hovertemplate=(
                "Real: %{x:.3e}<br>" +
                "Previsto: %{y:.3e}<br>" +
                "<extra></extra>"
            ),
        ),
        row=1, col=1,
    )

    min_val = float(min(y_true_flat.min(), y_pred_flat.min()))
    max_val = float(max(y_true_flat.max(), y_pred_flat.max()))

    fig.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode='lines',
            name='Referência (y=x)',
            line=dict(color='#1B5E20', width=2, dash='dot'),
            hovertemplate='Referência: %{x:.3e}<extra></extra>',
        ),
        row=1, col=1,
    )

    # -----------------------------------------------------------------
    # erro absoluto vs. valor real
    # -----------------------------------------------------------------
    fig.add_trace(
        go.Scattergl(
            x=y_true_flat[idx],
            y=erro_absoluto[idx],
            mode='markers',
            name='Erro Absoluto vs. φ̃ real',
            marker=dict(color='#1565C0', size=3, opacity=0.5, symbol='diamond'),
            hovertemplate=(
                "φ̃ real: %{x:.3e}<br>" +
                "Erro absoluto: %{y:.3e}<br>" +
                "<extra></extra>"
            ),
        ),
        row=1, col=2,
    )

    fig.update_layout(
        title=dict(
            text=f"<span style='font-size:20px; font-weight:bold;'>{titulo}</span><br><br>"
                 f"<span style='font-size:20px; color:#555555;'>"
                 f"<sup>RMSE: {rmse:.4e}{texto_wrmse} | R²: {r2:.4f}</sup></span>",
            x=0.5,
            y=0.95,
            font=dict(size=20),
        ),
        width=1500,
        height=700,
        legend=dict(
            title="Legenda",
            x=1.02, y=0.95,
            xanchor="left", yanchor="top",
            bgcolor='rgba(255, 255, 255, 0.9)',
            bordercolor='black',
            borderwidth=1,
            font=dict(size=14),
            itemclick="toggle",
            itemdoubleclick="toggleothers",
        ),
        hovermode='closest',
        plot_bgcolor='white',
        paper_bgcolor='white',
        margin=dict(t=140, r=160, b=60, l=60),
    )

    # eixos do painel 1
    fig.update_xaxes(title_text="φ̃ (x,y) Real", row=1, col=1,
                     showgrid=False, zeroline=True,
                     zerolinecolor='darkgray', zerolinewidth=1,
                     title_font=dict(size=14), tickfont=dict(size=12))
    fig.update_yaxes(title_text="φ̃ (x,y) Previsto", row=1, col=1,
                     showgrid=False, zeroline=True,
                     zerolinecolor='darkgray', zerolinewidth=1,
                     scaleanchor="x", scaleratio=1,
                     title_font=dict(size=14), tickfont=dict(size=12))

    # eixos do painel 2
    fig.update_xaxes(title_text="φ̃ (x,y) Real", row=1, col=2,
                     showgrid=True, gridcolor='lightgray',
                     title_font=dict(size=14), tickfont=dict(size=12))
    fig.update_yaxes(title_text="Erro Absoluto", row=1, col=2,
                     showgrid=True, gridcolor='lightgray',
                     title_font=dict(size=14), tickfont=dict(size=12),
                     type='linear')

    return fig
