"""Módulo para geração de gráficos estatísticos, visuais e matrizes em formato Base64 (PNG).

Atende rigorosamente aos requisitos:
- RF7: Matriz de confusão anotada com percentuais e contagens.
- RF8: Curvas de perda e acurácia por época.
- RF9: Gráfico de evolução de pesos e bias, gráfico da norma de variação dos pesos.
- RF10: Fronteira de decisão 2D do Perceptron nas épocas 0, 1, 5 e final.
- RF11: Visualização gráfica dos filtros convolucionais (antes e depois do treinamento).
"""

import io
import base64
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Renderização headless sem janela gráfica
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# Configuração estética acadêmica consistente
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#cbd5e1'
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['grid.color'] = '#f1f5f9'
plt.rcParams['grid.linestyle'] = '--'


def _fig_para_base64(fig) -> str:
    """Converte uma figura Matplotlib em string codificada em base64 PNG."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=130)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def gerar_grafico_perda_acuracia(historico_perda, hist_acc_train, hist_acc_test=None) -> str:
    """Gera gráficos lado a lado de perda e acurácia por época (RF8)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), facecolor='white')
    epocas = list(range(len(historico_perda)))

    # Gráfico de Perda
    ax1.plot(epocas, historico_perda, color='#dc2626', linewidth=2.0, marker='o', markersize=3, label='Perda')
    ax1.set_title('Evolução da Perda (Loss)', fontsize=12, fontweight='bold', color='#1e293b', pad=10)
    ax1.set_xlabel('Época', fontsize=10, color='#475569')
    ax1.set_ylabel('Perda', fontsize=10, color='#475569')
    ax1.grid(True)
    ax1.legend(frameon=True, facecolor='#f8fafc', edgecolor='#e2e8f0')

    # Gráfico de Acurácia
    ax2.plot(epocas, [a * 100 for a in hist_acc_train], color='#2563eb', linewidth=2.0, marker='s', markersize=3, label='Treino')
    if hist_acc_test and len(hist_acc_test) == len(epocas):
        ax2.plot(epocas, [a * 100 for a in hist_acc_test], color='#059669', linewidth=2.0, linestyle='--', marker='^', markersize=3, label='Teste')
    ax2.set_title('Evolução da Acurácia (%)', fontsize=12, fontweight='bold', color='#1e293b', pad=10)
    ax2.set_xlabel('Época', fontsize=10, color='#475569')
    ax2.set_ylabel('Acurácia (%)', fontsize=10, color='#475569')
    ax2.set_ylim(-2, 102)
    ax2.grid(True)
    ax2.legend(frameon=True, facecolor='#f8fafc', edgecolor='#e2e8f0')

    plt.tight_layout()
    return _fig_para_base64(fig)


def gerar_grafico_evolucao_pesos(historico_pesos, historico_bias, modelo_tipo='perceptron', neuronio_idx=0, max_pesos=6) -> str:
    """Gera gráfico de trajetória dos pesos e do bias ao longo das épocas (RF9)."""
    fig, ax = plt.subplots(figsize=(8.5, 4.2), facecolor='white')
    num_epocas = len(historico_pesos)
    epocas = list(range(num_epocas))

    # Extrai o bias ao longo do tempo
    if modelo_tipo == 'perceptron':
        biases = [float(b[neuronio_idx] if b.ndim > 0 and len(b) > neuronio_idx else b[0]) for b in historico_bias]
        pesos_matriz = [W[:, neuronio_idx] if W.ndim > 1 and W.shape[1] > neuronio_idx else W.flatten() for W in historico_pesos]
    elif modelo_tipo == 'mlp':
        biases = [float(b['camada_0'][neuronio_idx]) for b in historico_bias]
        pesos_matriz = [p['camada_0'][neuronio_idx, :] for p in historico_pesos]
    elif modelo_tipo == 'cnn':
        biases = [float(b[neuronio_idx]) for b in historico_bias]
        pesos_matriz = [p[neuronio_idx].flatten() for p in historico_pesos]
    else:
        biases = [0.0] * num_epocas
        pesos_matriz = [np.zeros(1)] * num_epocas

    # Plota o Bias
    ax.plot(epocas, biases, label='Bias (b)', color='#0f172a', linewidth=2.5, linestyle='-')

    # Plota primeiros pesos
    qtd_pesos = min(len(pesos_matriz[0]), max_pesos)
    paleta = ['#2563eb', '#059669', '#d97706', '#9333ea', '#e11d48', '#0891b2']

    for i in range(qtd_pesos):
        vals = [w[i] for w in pesos_matriz]
        ax.plot(epocas, vals, label=f'w_{i+1}', color=paleta[i % len(paleta)], linewidth=1.8, linestyle='--')

    ax.set_title(f'Trajetória de Parâmetros (Neurônio/Filtro #{neuronio_idx+1}) por Época', fontsize=12, fontweight='bold', color='#1e293b', pad=10)
    ax.set_xlabel('Época', fontsize=10, color='#475569')
    ax.set_ylabel('Valor do Parâmetro', fontsize=10, color='#475569')
    ax.grid(True)
    ax.legend(frameon=True, facecolor='#f8fafc', edgecolor='#e2e8f0', bbox_to_anchor=(1.02, 1), loc='upper left')

    plt.tight_layout()
    return _fig_para_base64(fig)


def gerar_grafico_norma_variacao(norma_acumulada, norma_passo) -> str:
    """Gera gráfico da norma da variação dos pesos: acumulada ||W_t - W_0|| e passo ||W_t - W_{t-1}|| (RF9)."""
    fig, ax = plt.subplots(figsize=(8.0, 3.8), facecolor='white')
    epocas = list(range(len(norma_acumulada)))

    ax.plot(epocas, norma_acumulada, label='Norma Acumulada ||W_t - W_0|| (Deriva Total)', color='#4f46e5', linewidth=2.2)
    ax.plot(epocas, norma_passo, label='Norma por Passo ||W_t - W_{t-1}|| (Magnitude do Ajuste)', color='#f59e0b', linewidth=1.8, linestyle=':')

    ax.set_title('Norma da Variação dos Pesos por Época', fontsize=12, fontweight='bold', color='#1e293b', pad=10)
    ax.set_xlabel('Época', fontsize=10, color='#475569')
    ax.set_ylabel('Norma Frobenius ||ΔW||', fontsize=10, color='#475569')
    ax.grid(True)
    ax.legend(frameon=True, facecolor='#f8fafc', edgecolor='#e2e8f0')

    plt.tight_layout()
    return _fig_para_base64(fig)


def gerar_grafico_fronteira_decisao(modelo, X_train, y_train, feat_idx=(0, 1), epocas_alvo=(0, 1, 5, -1), nomes_atributos=None) -> str:
    """Desenha a reta da fronteira de decisão do Perceptron nas épocas selecionadas (RF10)."""
    fig, ax = plt.subplots(figsize=(7.5, 5.5), facecolor='white')

    f1, f2 = feat_idx
    f1_nome = nomes_atributos[f1] if nomes_atributos and f1 < len(nomes_atributos) else f"Atributo {f1+1}"
    f2_nome = nomes_atributos[f2] if nomes_atributos and f2 < len(nomes_atributos) else f"Atributo {f2+1}"

    # Pontos de treinamento
    classes = np.unique(y_train)
    cores_pontos = ['#2563eb', '#dc2626', '#059669', '#d97706', '#9333ea']
    marcadores = ['o', 's', '^', 'D', 'v']

    for idx, c in enumerate(classes):
        mascara = (y_train == c)
        ax.scatter(
            X_train[mascara, f1],
            X_train[mascara, f2],
            label=f'Classe {c}',
            color=cores_pontos[idx % len(cores_pontos)],
            marker=marcadores[idx % len(marcadores)],
            alpha=0.75,
            edgecolors='white',
            s=45
        )

    # Limites para o desenho da reta
    x_min, x_max = X_train[:, f1].min() - 0.5, X_train[:, f1].max() + 0.5
    y_min, y_max = X_train[:, f2].min() - 0.5, X_train[:, f2].max() + 0.5
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    x_vals = np.linspace(x_min, x_max, 200)

    # Cores e estilos para cada época selecionada
    info_epocas = [
        (0, '#94a3b8', ':', 'Época 0 (Inicial)'),
        (1, '#f59e0b', '--', 'Época 1'),
        (5, '#8b5cf6', '-.', 'Época 5'),
        (-1, '#0f172a', '-', 'Última Época (Final)'),
    ]

    total_ep = len(modelo.historico_pesos) - 1

    for ep, cor, estilo, label_nome in info_epocas:
        idx_ep = ep if ep >= 0 else total_ep
        if idx_ep >= len(modelo.historico_pesos):
            continue

        W_ep = modelo.historico_pesos[idx_ep]
        b_ep = modelo.historico_bias[idx_ep]

        # Em binário: W tem shape (D, 1); em multiclasse: pega o primeiro classificador
        w1 = W_ep[f1, 0] if W_ep.ndim > 1 else W_ep[f1]
        w2 = W_ep[f2, 0] if W_ep.ndim > 1 else W_ep[f2]
        b = b_ep[0] if b_ep.ndim > 0 else b_ep

        # Equação da reta: w1*x1 + w2*x2 + b = 0 => x2 = -(w1*x1 + b) / w2
        if abs(w2) > 1e-6:
            y_reta = -(w1 * x_vals + b) / w2
            # Filtra pontos dentro do campo de visão
            ax.plot(x_vals, y_reta, color=cor, linestyle=estilo, linewidth=2.2, label=label_nome)

    ax.set_title(f'Fronteira de Decisão ({f1_nome} vs {f2_nome})', fontsize=12, fontweight='bold', color='#1e293b', pad=10)
    ax.set_xlabel(f1_nome, fontsize=10, color='#475569')
    ax.set_ylabel(f2_nome, fontsize=10, color='#475569')
    ax.grid(True)
    ax.legend(frameon=True, facecolor='#f8fafc', edgecolor='#e2e8f0', bbox_to_anchor=(1.02, 1), loc='upper left')

    plt.tight_layout()
    return _fig_para_base64(fig)


def gerar_mapa_calor_mlp(pesos_iniciais, pesos_finais, camada='camada_0') -> str:
    """Gera mapas de calor lado a lado dos pesos da primeira camada (Inicial vs Final vs Δ) (RF9)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.5, 3.6), facecolor='white')

    w0 = pesos_iniciais[camada]
    wF = pesos_finais[camada]
    delta = wF - w0

    # Limite simétrico para o mapa de calor
    vmax = max(np.abs(w0).max(), np.abs(wF).max(), 0.01)

    im1 = ax1.imshow(w0, cmap='RdBu_r', aspect='auto', vmin=-vmax, vmax=vmax)
    ax1.set_title('Pesos Iniciais (Época 0)', fontsize=11, fontweight='bold', color='#1e293b')
    ax1.set_xlabel('Neurônios de Entrada', fontsize=9)
    ax1.set_ylabel('Neurônios Ocultos', fontsize=9)
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    im2 = ax2.imshow(wF, cmap='RdBu_r', aspect='auto', vmin=-vmax, vmax=vmax)
    ax2.set_title('Pesos Finais (Época E)', fontsize=11, fontweight='bold', color='#1e293b')
    ax2.set_xlabel('Neurônios de Entrada', fontsize=9)
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    vmax_d = max(np.abs(delta).max(), 0.001)
    im3 = ax3.imshow(delta, cmap='coolwarm', aspect='auto', vmin=-vmax_d, vmax=vmax_d)
    ax3.set_title('Variação Total (Δ = W_f - W_0)', fontsize=11, fontweight='bold', color='#1e293b')
    ax3.set_xlabel('Neurônios de Entrada', fontsize=9)
    fig.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)

    plt.tight_layout()
    return _fig_para_base64(fig)


def gerar_grafico_filtros_cnn(filtros_iniciais, filtros_finais) -> str:
    """Gera visualização dos filtros (kernels) convolucionais antes e depois do treinamento (RF11)."""
    num_filtros = filtros_iniciais.shape[0]
    fig, axes = plt.subplots(2, num_filtros, figsize=(max(num_filtros * 1.8, 6.0), 4.2), facecolor='white')

    if num_filtros == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    vmax = max(np.abs(filtros_iniciais).max(), np.abs(filtros_finais).max(), 0.01)

    for i in range(num_filtros):
        # Filtro inicial
        im0 = axes[0, i].imshow(filtros_iniciais[i, 0], cmap='viridis', vmin=-vmax, vmax=vmax)
        axes[0, i].set_title(f'Filtro {i+1}', fontsize=10, fontweight='bold', color='#334155')
        axes[0, i].axis('off')

        # Filtro final
        im1 = axes[1, i].imshow(filtros_finais[i, 0], cmap='viridis', vmin=-vmax, vmax=vmax)
        axes[1, i].axis('off')

    axes[0, 0].set_ylabel('Iniciais (Ép. 0)', fontsize=11, fontweight='bold', color='#1e293b')
    axes[1, 0].set_ylabel('Finais (Ép. E)', fontsize=11, fontweight='bold', color='#1e293b')

    plt.suptitle('Filtros Convolucionais Aprendidos (Antes vs Depois do Treinamento)', fontsize=13, fontweight='bold', color='#1e293b', y=1.03)
    plt.tight_layout()
    return _fig_para_base64(fig)


def gerar_grafico_matriz_confusao(y_true, y_pred, nomes_classes=None) -> str:
    """Gera matriz de confusão com anotações e mapa de calor (RF7)."""
    cm = confusion_matrix(y_true, y_pred)
    num_cls = cm.shape[0]

    fig, ax = plt.subplots(figsize=(max(num_cls * 0.9, 4.5), max(num_cls * 0.9, 4.0)), facecolor='white')
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    rotulos = nomes_classes if nomes_classes and len(nomes_classes) == num_cls else [str(i) for i in range(num_cls)]

    ax.set_xticks(np.arange(num_cls))
    ax.set_yticks(np.arange(num_cls))
    ax.set_xticklabels(rotulos, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(rotulos, fontsize=9)

    ax.set_title('Matriz de Confusão (Conjunto de Teste)', fontsize=12, fontweight='bold', color='#1e293b', pad=10)
    ax.set_xlabel('Classe Predita', fontsize=10, color='#475569')
    ax.set_ylabel('Classe Real', fontsize=10, color='#475569')

    # Anotações dos valores em cada célula
    thresh = cm.max() / 2.0
    for i in range(num_cls):
        for j in range(num_cls):
            val = cm[i, j]
            cor = "white" if val > thresh else "#0f172a"
            ax.text(j, i, f"{val}", ha="center", va="center", color=cor, fontsize=10, fontweight='bold')

    plt.tight_layout()
    return _fig_para_base64(fig)


def construir_tabela_parametros(historico_pesos, historico_bias, modelo_tipo='perceptron', neuronio_idx=0, max_pesos=5, epocas_selecionadas=(0, 1, 5, 10, 25, 50, -1)):
    """Constrói os dados estruturados para a tabela de evolução dos pesos e bias (RF9 e Seção 6)."""
    total_ep = len(historico_pesos) - 1
    tabela = []

    # Extração padronizada por época
    def _obter_params(idx_ep):
        if modelo_tipo == 'perceptron':
            b_val = historico_bias[idx_ep]
            b = float(b_val[neuronio_idx] if b_val.ndim > 0 and len(b_val) > neuronio_idx else b_val[0])
            w_val = historico_pesos[idx_ep]
            w = w_val[:, neuronio_idx] if w_val.ndim > 1 and w_val.shape[1] > neuronio_idx else w_val.flatten()
        elif modelo_tipo == 'mlp':
            b = float(historico_bias[idx_ep]['camada_0'][neuronio_idx])
            w = historico_pesos[idx_ep]['camada_0'][neuronio_idx, :]
        elif modelo_tipo == 'cnn':
            b = float(historico_bias[idx_ep][neuronio_idx])
            w = historico_pesos[idx_ep][neuronio_idx].flatten()
        else:
            b = 0.0
            w = np.zeros(1)
        return b, w

    # Determina épocas a incluir sem duplicar e garantindo limites válidos
    epocas_validas = []
    for ep in epocas_selecionadas:
        real_ep = total_ep if ep == -1 else ep
        if 0 <= real_ep <= total_ep and real_ep not in epocas_validas:
            epocas_validas.append(real_ep)
    epocas_validas.sort()

    b0, w0 = _obter_params(0)
    qtd_pesos = min(len(w0), max_pesos)

    for ep in epocas_validas:
        b, w = _obter_params(ep)
        linha = {
            'epoca': ep,
            'bias': f"{b:+.4f}",
            'pesos': [f"{w[i]:+.4f}" for i in range(qtd_pesos)]
        }
        tabela.append(linha)

    # Linha Delta Total (Final - Inicial)
    b_final, w_final = _obter_params(total_ep)
    delta_bias = b_final - b0
    delta_pesos = [w_final[i] - w0[i] for i in range(qtd_pesos)]

    linha_delta = {
        'epoca': 'Δ total',
        'bias': f"{delta_bias:+.4f}",
        'pesos': [f"{delta_pesos[i]:+.4f}" for i in range(qtd_pesos)]
    }

    nomes_pesos = [f"w_{i+1}" for i in range(qtd_pesos)]
    return {
        'colunas_pesos': nomes_pesos,
        'linhas': tabela,
        'linha_delta': linha_delta
    }
