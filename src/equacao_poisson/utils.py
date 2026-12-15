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
    x, y = map(np.asarray, (solucao['x'], solucao['y']))
    rho, phi = map(np.asarray, (solucao['cargas'], solucao['potencial']))
    if rho.ndim == 3:
        rho, phi = rho[:, None], phi[:, None]
    n, c = rho.shape[:2]
    if not n or c not in (1, 2) or rho.shape != phi.shape or rho.shape[2:] != (len(x), len(y)):
        raise ValueError('Dimensões incompatíveis.')
    if not np.isfinite(rho).all() or not np.isfinite(phi).all():
        raise ValueError('Campos não finitos.')
    ids = solucao.get('carga_ids', list(range(n)))
    configs = solucao.get('configuracoes_fisicas', ['Não informada'] * n)
    ix, iy = np.argsort(x), np.argsort(y)
    x, y = x[ix], y[iy]
    fig = make_subplots(rows=c, cols=2, subplot_titles=[f'{s} (Equação {j+1})' for j in range(c) for s in ('Densidade ρ̃', 'Potencial φ̃')])
    globais = [max(float(np.abs(a).max()), 1e-12) for a in (rho, phi)]
    limites = [[], []]
    for i in range(n):
        locais = [max(float(np.abs(a[i]).max()), 1e-12) for a in (rho, phi)]
        for j in range(c):
            for k, a in enumerate((rho, phi)):
                fig.add_trace(go.Contour(x=x, y=y, z=a[i,j][np.ix_(ix,iy)].T,
                    colorscale='RdBu_r', zmin=-globais[k], zmax=globais[k], zauto=False,
                    ncontours=20, showscale=j==0, visible=i==0,
                    colorbar=dict(title=('ρ̃','φ̃')[k], x=(0.46,1.02)[k], len=0.8),
                    hovertemplate='x=%{x:.3f}<br>y=%{y:.3f}<br>Valor=%{z:.3e}<extra></extra>'), row=j+1, col=k+1)
                limites[0].append(globais[k]); limites[1].append(locais[k])
    X, Y = np.meshgrid(x,y,indexing='ij')
    for j in range(c):
        for k in range(2):
            fig.add_trace(go.Scatter(x=X.ravel(),y=Y.ravel(),mode='markers',marker=dict(size=2,color='black',opacity=.35),visible=False,showlegend=False,hoverinfo='skip'),row=j+1,col=k+1)
    t = 2*c*n
    titulos = [
        f'<b>Densidades de Carga e Potenciais Elétricos</b><br>'
        f'<sup>Sistema {ids[i]} | {configs[i]} | N = {solucao["N"]}</sup>'
        for i in range(n)
    ]
    botoes = [dict(label=f'Sistema {ids[i]}',method='update',args=[{'visible':[q//(2*c)==i for q in range(t)]},{'title.text':titulos[i]},list(range(t))]) for i in range(n)]
    escalas = [dict(label=s,method='restyle',args=[{'zmin':[-v for v in lim],'zmax':lim},list(range(t))]) for s,lim in zip(('Escala global','Escala individual'),limites)]
    malha = [dict(label=s,method='restyle',args=[{'visible':v},list(range(t,t+2*c))]) for s,v in [('Ocultar malha',False),('Exibir malha',True)]]
    fig.update_layout(
        title=dict(
            text=titulos[0],
            x=0.5,
            y=0.98,
            font=dict(size=22)
        ),
        template='plotly_white',
        width=1600,
        height=550*c+150,
        margin=dict(t=150, r=320),
        updatemenus=[
            dict(
                buttons=b,
                x=1.15,
                y=1.0-k*0.07,
                xanchor='left',
                yanchor='top',
                direction='down',
                font=dict(size=16)
            )
            for k, b in enumerate((botoes, escalas, malha))
        ]
    )
    for j in range(c):
        for k in range(2):
            q=2*j+k+1
            fig.update_xaxes(title_text='x',row=j+1,col=k+1,constrain='domain')
            fig.update_yaxes(title_text='y',scaleanchor='x' if q==1 else f'x{q}',scaleratio=1,row=j+1,col=k+1)
    return fig

def cria_grafico_distribuicao_max_rho(cargas_train, cargas_val, cargas_test, parametros_carga, amplitudes_carga, titulo="Distribuição das Amplitudes Máximas de Densidade de Carga por Conjunto"):
    conjuntos = (cargas_train, cargas_val, cargas_test)
    nomes = ('Treino', 'Validação', 'Teste')
    c = np.asarray(next(iter(amplitudes_carga.values()))).size
    if c not in (1,2):
        raise ValueError('Amplitudes incompatíveis.')
    fig = make_subplots(rows=1,cols=c,subplot_titles=[f'Equação {j+1}' for j in range(c)])
    limite = max(float(np.abs(list(amplitudes_carga.values())).max()),1e-12)
    for j in range(c):
        for ids,nome,simbolo,cor in zip(conjuntos,nomes,('circle','square','diamond'),('#2E7D32','#0D47A1','#F57F17')):
            xs,ys,amps=[],[],[]
            for i in ids:
                if hasattr(parametros_carga,'loc'):
                    if 'campo_id' in parametros_carga.columns:
                        row=parametros_carga.loc[(parametros_carga['carga_id']==i)&(parametros_carga['campo_id']==j)].iloc[0]
                    elif 'carga_id' in parametros_carga.columns:
                        row=parametros_carga.loc[parametros_carga['carga_id']==i].iloc[0]
                    else:
                        row=parametros_carga.loc[i]
                else:
                    row={k:v[i] for k,v in parametros_carga.items()}
                comps=row.get(f'componentes_campo_{j+1}',row.get('componentes'))
                if comps is None:
                    comps=[dict(cx=row['centro_x'],cy=row['centro_y'])]
                if isinstance(comps,str):
                    comps=json.loads(comps)
                for comp in comps:
                    xs.append(comp['cx']); ys.append(comp['cy']); amps.append(abs(np.asarray(amplitudes_carga[i]).ravel()[j]))
            fig.add_trace(go.Scattergl(x=xs,y=ys,mode='markers',name=f'{nome} ({len(ids)})',legendgroup=nome,showlegend=j==0,marker=dict(color=amps,coloraxis='coloraxis',size=8,symbol=simbolo,line=dict(color=cor,width=1)),hovertemplate='x=%{x:.3f}<br>y=%{y:.3f}<br>Amplitude=%{marker.color:.3e}<extra></extra>'),row=1,col=j+1)
        fig.update_xaxes(title_text='x (centro)',row=1,col=j+1)
        fig.update_yaxes(title_text='y (centro)',scaleanchor='x' if j==0 else f'x{j+1}',scaleratio=1,row=1,col=j+1)
    fig.update_layout(title=dict(text=titulo,x=.5),template='plotly_white',width=1300,height=750,coloraxis=dict(colorscale='Viridis',cmin=0,cmax=limite,colorbar=dict(title='max |valor|')))
    return fig


def cria_grafico_distribuicao_max_phi(cargas_train, cargas_val, cargas_test, parametros_carga, amplitudes_potencial, titulo="Distribuição das Amplitudes Máximas de Potencial Elétrico por Conjunto"):
    return cria_grafico_distribuicao_max_rho(cargas_train,cargas_val,cargas_test,parametros_carga,amplitudes_potencial,titulo)


def cria_grafico_distribuicao_cargas(cargas_train,cargas_val,cargas_test,densidades_por_carga,parametros_carga,grid_x,grid_y,titulo="Distribuição de ρ̃ (x,y) por Conjunto de Dados"):
    ids=list(densidades_por_carga)
    a=np.asarray(list(densidades_por_carga.values()))
    if a.ndim==3:
        a=a[:,None]
    n,c=a.shape[:2]
    if not n or c not in (1,2) or a.shape[2:]!=(len(grid_x),len(grid_y)):
        raise ValueError('Malha incompatível.')
    lim=max(float(np.abs(a).max()),1e-12)
    ix,iy=np.argsort(grid_x),np.argsort(grid_y)
    x,y=np.asarray(grid_x)[ix],np.asarray(grid_y)[iy]
    fig=make_subplots(rows=1,cols=c,subplot_titles=[f'Equação {j+1}' for j in range(c)])
    grupos={i:s for conjunto,s in zip((cargas_train,cargas_val,cargas_test),('Treino','Validação','Teste')) for i in conjunto}
    for i in range(n):
        for j in range(c):
            fig.add_trace(go.Contour(x=x,y=y,z=a[i,j][np.ix_(ix,iy)].T,coloraxis='coloraxis',visible=i==0,ncontours=20),row=1,col=j+1)
    botoes=[dict(label=f'Sistema {v} — {grupos.get(v,"Desconhecido")}',method='update',args=[{'visible':[q//c==i for q in range(n*c)]},{'title.text':f'{titulo}<br>Sistema {v} — {grupos.get(v,"Desconhecido")}'}]) for i,v in enumerate(ids)]
    fig.update_layout(title=dict(text=f'{titulo}<br>Sistema {ids[0]} — {grupos.get(ids[0],"Desconhecido")}',x=.5),template='plotly_white',width=1300,height=750,coloraxis=dict(colorscale='RdBu_r',cmin=-lim,cmax=lim,colorbar=dict(title='ρ̃')),updatemenus=[dict(buttons=botoes,x=0,y=1.12)])
    for j in range(c):
        fig.update_xaxes(title_text='x',row=1,col=j+1)
        fig.update_yaxes(title_text='y',scaleanchor='x' if j==0 else f'x{j+1}',scaleratio=1,row=1,col=j+1)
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


def cria_grafico_previsoes_espaco_fases(phi_pred,phi_true,rho_inputs,parametros_cargas,x_grid,y_grid,titulo="Potencial Elétrico Real vs Previsto"):
    real,prev=np.asarray(phi_true,dtype=float),np.asarray(phi_pred,dtype=float)
    if real.ndim==3:
        real,prev=real[:,None],prev[:,None]
    if real.shape!=prev.shape or real.ndim!=4 or real.shape[2:]!=(len(x_grid),len(y_grid)) or not real.size:
        raise ValueError('Previsões incompatíveis.')
    if not np.isfinite(real).all() or not np.isfinite(prev).all():
        raise ValueError('Potenciais não finitos.')
    n,c=min(len(real),10),real.shape[1]
    ix,iy=np.argsort(x_grid),np.argsort(y_grid)
    x,y=np.asarray(x_grid)[ix],np.asarray(y_grid)[iy]
    fig=make_subplots(rows=c,cols=3,subplot_titles=[f'Equação {j+1} — {s}' for j in range(c) for s in ('Real','Previsto','Erro relativo (%)')],horizontal_spacing=.10)
    titulos=[]
    for i in range(n):
        erro=prev[i]-real[i]
        rel=np.divide(np.abs(erro),np.abs(real[i]),out=np.full_like(erro,np.nan),where=np.abs(real[i])>1e-12)*100
        lim=max(float(np.abs(real[i]).max()),float(np.abs(prev[i]).max()),1e-12)
        validos=rel[np.isfinite(rel)]
        le=max(float(validos.max()),1e-12) if validos.size else 1.
        p=parametros_cargas.iloc[i]
        textos=[]
        for j in range(c):
            r=real[i,j]; e=erro[j]
            rmse=np.sqrt(np.mean(e**2)); norma=np.linalg.norm(r)
            l2=100*np.linalg.norm(e)/norma if norma>1e-12 else np.nan
            r2=r2_score(r.ravel(),prev[i,j].ravel()) if np.ptp(r)>1e-12 else np.nan
            textos.append(f'Campo {j+1}: RMSE={rmse:.4g} | R²={r2:.5f} | L2={l2:.3g}%')
            for k,z in enumerate((r,prev[i,j],rel[j])):
                fig.add_trace(go.Contour(x=x,y=y,z=z[np.ix_(ix,iy)].T,colorscale='Viridis' if k==2 else 'RdBu_r',zmin=0 if k==2 else -lim,zmax=le if k==2 else lim,zauto=False,ncontours=20,connectgaps=False,visible=i==0,showscale=j==0 and k!=0,colorbar=dict(title='Erro (%)' if k==2 else 'φ̃',x=1.02 if k==2 else .65,len=.8)),row=j+1,col=k+1)
        titulos.append(f'{titulo} | Sistema {p.get("carga_id",i)}<br>'+ ' | '.join(textos))
    botoes=[dict(label=f'Sistema {parametros_cargas.iloc[i].get("carga_id",i)}',method='update',args=[{'visible':[q//(3*c)==i for q in range(n*3*c)]},{'title.text':titulos[i]}]) for i in range(n)]
    fig.update_layout(title=dict(text=titulos[0],x=.5),template='plotly_white',width=1800,height=500*c+150,margin=dict(t=150,r=100),updatemenus=[dict(buttons=botoes,x=0,y=1.10)])
    for j in range(c):
        for k in range(3):
            q=3*j+k+1
            fig.update_xaxes(title_text='x',row=j+1,col=k+1)
            fig.update_yaxes(title_text='y',scaleanchor='x' if q==1 else f'x{q}',scaleratio=1,row=j+1,col=k+1)
    return fig


def cria_grafico_real_previsto_mlp(predictions,y_true,titulo="Previsões do Modelo MLP",pesos_espaciais=None):
    p,r=np.asarray(predictions,dtype=float),np.asarray(y_true,dtype=float)
    if p.shape!=r.shape or not r.size or not np.isfinite(p).all() or not np.isfinite(r).all():
        raise ValueError('Previsões incompatíveis.')
    if r.ndim==4:
        p,r=p.reshape(len(p),p.shape[1],-1),r.reshape(len(r),r.shape[1],-1)
    elif r.ndim==2:
        pontos=r.shape[1]
        lado=int(np.sqrt(pontos//2))
        c=2 if 2*lado**2==pontos else 1
        p,r=p.reshape(len(p),c,-1),r.reshape(len(r),c,-1)
    elif r.ndim==1:
        p,r=p.reshape(1,1,-1),r.reshape(1,1,-1)
    n,c,m=r.shape
    w=None
    if pesos_espaciais is not None:
        w=np.asarray(pesos_espaciais,dtype=float).ravel()
        if w.size==m:
            w=np.tile(w,c)
        if w.size!=c*m or not np.isfinite(w).all() or np.any(w<0) or w.sum()<=0:
            raise ValueError('Pesos incompatíveis.')
        w=w.reshape(c,m)
    fig=make_subplots(rows=c,cols=2,subplot_titles=[f'Equação {j+1} — {s}' for j in range(c) for s in ('Real vs previsto','Erro relativo (%)')])
    minimo,maximo=min(r.min(),p.min()),max(r.max(),p.max())
    textos=[]
    for j in range(c):
        a,b=r[:,j].ravel(),p[:,j].ravel()
        e=b-a
        rel=np.divide(np.abs(e),np.abs(a),out=np.full_like(e,np.nan),where=np.abs(a)>1e-12)*100
        idx=np.linspace(0,len(a)-1,min(100000,len(a)),dtype=int)
        ok=idx[np.isfinite(rel[idx])]
        rmse=np.sqrt(np.mean(e**2)); norma=np.linalg.norm(a)
        l2=100*np.linalg.norm(e)/norma if norma>1e-12 else np.nan
        r2=r2_score(a,b) if np.ptp(a)>1e-12 else np.nan
        texto=f'Campo {j+1}: RMSE={rmse:.4g} | R²={r2:.5f} | L2={l2:.3g}%'
        if w is not None and w[j].sum()>0:
            texto+=f' | WRMSE={np.sqrt(np.mean(np.sum(e.reshape(n,m)**2*w[j]/w[j].sum(),axis=1))):.4g}'
        textos.append(texto)
        fig.add_trace(go.Scattergl(x=a[idx],y=b[idx],mode='markers',marker=dict(size=3,opacity=.5),showlegend=False),row=j+1,col=1)
        fig.add_trace(go.Scatter(x=[minimo,maximo],y=[minimo,maximo],mode='lines',line=dict(dash='dot'),name='y=x',showlegend=j==0),row=j+1,col=1)
        fig.add_trace(go.Scattergl(x=a[ok],y=rel[ok],mode='markers',marker=dict(size=3,opacity=.5),showlegend=False),row=j+1,col=2)
        fig.update_xaxes(title_text='φ̃ real',row=j+1)
        fig.update_yaxes(title_text='φ̃ previsto',scaleanchor='x' if j==0 else f'x{2*j+1}',scaleratio=1,row=j+1,col=1)
        fig.update_yaxes(title_text='Erro relativo (%)',row=j+1,col=2)
    fig.update_layout(title=dict(text=titulo+'<br>'+'<br>'.join(textos),x=.5),template='plotly_white',width=1500,height=500*c+180,margin=dict(t=160))
    return fig
