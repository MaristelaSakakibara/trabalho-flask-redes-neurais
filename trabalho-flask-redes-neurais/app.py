"""Aplicação Web Flask para Treinamento e Análise de Redes Neurais (Perceptron, MLP, CNN).

Disciplina: Aprendizado de Máquina (PEPAPRM)
Atende aos Requisitos RF1 até RF12 e seções 6 a 10 do enunciado.
"""

import os
import traceback
from datetime import datetime
import numpy as np
from flask import Flask, render_template, request, send_file, jsonify, redirect, url_for
from werkzeug.utils import secure_filename

import dados
import modelos
import graficos
import relatorio_teste_pdf

app = Flask(__name__)
app.config['SECRET_KEY'] = 'chave-secreta-trabalho-integrador-aprm'
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024  # Limite de 32MB para upload

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Armazena em memória o último experimento e o histórico da sessão
ULTIMO_EXPERIMENTO = {'config': None, 'resultado': None}
HISTORICO_ANALISES = []
HISTORICO_SEQ = 0


def _resumo_historico():
    return [
        {
            'id': item['id'],
            'hora': item['hora'],
            'modelo': item['modelo'],
            'base': item['base'],
            'ativacao': item['ativacao'],
            'epocas': item['epocas'],
            'taxa_aprendizado': item['taxa_aprendizado'],
            'batch_size': item['batch_size'],
            'semente': item['semente'],
            'acc_treino': item['acc_treino'],
            'acc_teste': item['acc_teste'],
            'perda_final': item['perda_final'],
        }
        for item in HISTORICO_ANALISES
    ]


@app.route('/', methods=['GET', 'POST'])
def index():
    global HISTORICO_SEQ
    resultado = None
    erro = None
    historico_ativo_id = None

    # Parâmetros padrão do formulário
    config = {
        'modelo': 'perceptron',
        'base': 'plantas',
        'ativacao': 'sigmoide',
        'taxa_aprendizado': 0.1,
        'epocas': 50,
        'batch_size': 16,
        'teste_prop': 0.25,
        'semente': 42,
        'camadas_ocultas': '32',
        'num_filtros': 8,
        'kernel_size': 3,
        'feat_x': 0,
        'feat_y': 1,
    }

    if request.method == 'POST':
        try:
            # Captura dados enviados pelo formulário
            modelo_tipo = request.form.get('modelo', 'perceptron').lower()
            base_nome = request.form.get('base', 'plantas').lower()
            ativacao = request.form.get('ativacao', 'sigmoide').lower()

            taxa_str = str(request.form.get('taxa_aprendizado', '0.1')).strip().replace(',', '.')
            taxa_aprendizado = float(taxa_str)
            if not (0.0001 <= taxa_aprendizado <= 2.0):
                raise dados.DadosInvalidosError("A taxa de aprendizado deve estar entre 0.0001 e 2.0.")
            epocas = int(request.form.get('epocas', 50))
            batch_size = int(request.form.get('batch_size', 16))
            teste_str = str(request.form.get('teste_prop', '0.25')).strip().replace(',', '.')
            teste_prop = float(teste_str)
            if not (0.10 <= teste_prop <= 0.50):
                raise dados.DadosInvalidosError("A proporção de teste deve estar entre 0.10 (10%) e 0.50 (50%).")
            semente = int(request.form.get('semente', 42))

            camadas_str = request.form.get('camadas_ocultas', '32')
            num_filtros = int(request.form.get('num_filtros', 8))
            kernel_size = int(request.form.get('kernel_size', 3))

            feat_x = int(request.form.get('feat_x', 0))
            feat_y = int(request.form.get('feat_y', 1))

            # Atualiza config para manter preenchido na tela
            config.update({
                'modelo': modelo_tipo,
                'base': base_nome,
                'ativacao': ativacao,
                'taxa_aprendizado': taxa_aprendizado,
                'epocas': epocas,
                'batch_size': batch_size,
                'teste_prop': teste_prop,
                'semente': semente,
                'camadas_ocultas': camadas_str,
                'num_filtros': num_filtros,
                'kernel_size': kernel_size,
                'feat_x': feat_x,
                'feat_y': feat_y,
            })

            # Processamento de Upload de CSV (RF2)
            caminho_upload = request.form.get('caminho_csv_carregado', None)
            if base_nome == 'upload':
                if 'arquivo_csv' in request.files and request.files['arquivo_csv'].filename != '':
                    arquivo = request.files['arquivo_csv']
                    if not arquivo.filename.lower().endswith('.csv'):
                        raise dados.DadosInvalidosError("O arquivo enviado deve possuir extensão .csv.")
                    nome_seguro = secure_filename(arquivo.filename)
                    caminho_upload = os.path.join(app.config['UPLOAD_FOLDER'], nome_seguro)
                    arquivo.save(caminho_upload)
                elif caminho_upload and os.path.exists(caminho_upload):
                    # Arquivo já carregado previamente via dropzone AJAX
                    pass
                else:
                    raise dados.DadosInvalidosError("Nenhum arquivo CSV foi enviado no campo de upload.")

            # Carregamento e Pré-processamento sem vazamento de dados (RF2, RF5)
            dados_carregados = dados.carregar_base(
                nome_base=base_nome,
                arquivo_upload=caminho_upload,
                teste_prop=teste_prop,
                semente=semente
            )

            # Validação rigorosa de compatibilidade (RF12)
            dados.validar_compatibilidade(
                modelo=modelo_tipo,
                tipo_base=dados_carregados['tipo_base'],
                ativacao=ativacao,
                epocas=epocas
            )

            # Instanciação e Treinamento do Modelo Escolhido (RF1, RF3, RF4)
            X_train = dados_carregados['X_train']
            y_train = dados_carregados['y_train']
            X_test = dados_carregados['X_test']
            y_test = dados_carregados['y_test']

            # Se base de imagens (ex: Digits 8x8) alimentar Perceptron ou MLP, achata os pixels (Seção 4)
            if modelo_tipo in ('perceptron', 'mlp') and X_train.ndim > 2:
                X_train = X_train.reshape((X_train.shape[0], -1))
                X_test = X_test.reshape((X_test.shape[0], -1))

            if modelo_tipo == 'perceptron':
                modelo_instancia = modelos.PerceptronNumPy(
                    taxa_aprendizado=taxa_aprendizado,
                    epocas=epocas,
                    batch_size=batch_size,
                    ativacao=ativacao,
                    semente=semente
                )
                modelo_instancia.fit(X_train, y_train, X_test, y_test)
                y_pred = modelo_instancia.predict(X_test)
                historico_pesos = modelo_instancia.historico_pesos
                historico_bias = modelo_instancia.historico_bias

            elif modelo_tipo == 'mlp':
                # Converte string '32, 16' em tupla de inteiros (32, 16)
                camadas = [int(c.strip()) for c in camadas_str.split(',') if c.strip().isdigit()]
                if not camadas:
                    camadas = [32]

                modelo_instancia = modelos.MLPModel(
                    camadas_ocultas=camadas,
                    taxa_aprendizado=taxa_aprendizado,
                    epocas=epocas,
                    batch_size=batch_size,
                    ativacao=ativacao,
                    semente=semente
                )
                modelo_instancia.fit(X_train, y_train, X_test, y_test)
                y_pred = modelo_instancia.predict(X_test)
                historico_pesos = modelo_instancia.historico_pesos
                historico_bias = modelo_instancia.historico_bias

            elif modelo_tipo == 'cnn':
                modelo_instancia = modelos.CNNModel(
                    num_filtros=num_filtros,
                    kernel_size=kernel_size,
                    taxa_aprendizado=taxa_aprendizado,
                    epocas=epocas,
                    batch_size=batch_size,
                    ativacao=ativacao,
                    semente=semente
                )
                modelo_instancia.fit(X_train, y_train, X_test, y_test)
                y_pred = modelo_instancia.predict(X_test)
                historico_pesos = modelo_instancia.historico_pesos_conv
                historico_bias = modelo_instancia.historico_bias_conv

            # Métricas Finais (RF7)
            acc_treino_final = modelo_instancia.historico_acuracia_treino[-1]
            acc_teste_final = modelo_instancia.historico_acuracia_teste[-1] if modelo_instancia.historico_acuracia_teste else 0.0
            perda_final = modelo_instancia.historico_perda[-1]

            # Geração de Gráficos e Tabelas (RF7, RF8, RF9, RF10, RF11)
            grafico_perda_acc = graficos.gerar_grafico_perda_acuracia(
                modelo_instancia.historico_perda,
                modelo_instancia.historico_acuracia_treino,
                modelo_instancia.historico_acuracia_teste
            )

            grafico_pesos = graficos.gerar_grafico_evolucao_pesos(
                historico_pesos,
                historico_bias,
                modelo_tipo=modelo_tipo,
                neuronio_idx=0
            )

            grafico_norma = graficos.gerar_grafico_norma_variacao(
                modelo_instancia.norma_variacao_acumulada,
                modelo_instancia.norma_variacao_passo
            )

            grafico_cm = graficos.gerar_grafico_matriz_confusao(
                y_test,
                y_pred,
                nomes_classes=dados_carregados['nomes_classes']
            )

            tabela_params = graficos.construir_tabela_parametros(
                historico_pesos,
                historico_bias,
                modelo_tipo=modelo_tipo,
                neuronio_idx=0
            )

            # Visualizações Especializadas por Modelo
            grafico_fronteira = None
            grafico_mapa_mlp = None
            grafico_filtros_cnn = None

            if modelo_tipo == 'perceptron':
                # Garante índices válidos para os dois atributos
                num_feats = X_train.shape[1]
                idx_x = min(feat_x, num_feats - 1)
                idx_y = min(feat_y, num_feats - 1)
                if idx_x == idx_y:
                    idx_y = (idx_x + 1) % num_feats

                grafico_fronteira = graficos.gerar_grafico_fronteira_decisao(
                    modelo=modelo_instancia,
                    X_train=X_train,
                    y_train=y_train,
                    feat_idx=(idx_x, idx_y),
                    nomes_atributos=dados_carregados['nomes_atributos']
                )

            elif modelo_tipo == 'mlp':
                grafico_mapa_mlp = graficos.gerar_mapa_calor_mlp(
                    pesos_iniciais=historico_pesos[0],
                    pesos_finais=historico_pesos[-1],
                    camada='camada_0'
                )

            elif modelo_tipo == 'cnn':
                grafico_filtros_cnn = graficos.gerar_grafico_filtros_cnn(
                    filtros_iniciais=modelo_instancia.filtros_iniciais,
                    filtros_finais=modelo_instancia.filtros_finais
                )

            # Estrutura completa de resultado para o template
            resultado = {
                'modelo': modelo_tipo.upper(),
                'base_resumo': dados_carregados['resumo'],
                'acc_treino': f"{acc_treino_final * 100:.2f}%",
                'acc_teste': f"{acc_teste_final * 100:.2f}%",
                'perda_final': f"{perda_final:.4f}",
                'total_epocas': epocas,
                'grafico_perda_acc': grafico_perda_acc,
                'grafico_pesos': grafico_pesos,
                'grafico_norma': grafico_norma,
                'grafico_cm': grafico_cm,
                'tabela_params': tabela_params,
                'grafico_fronteira': grafico_fronteira,
                'grafico_mapa_mlp': grafico_mapa_mlp,
                'grafico_filtros_cnn': grafico_filtros_cnn,
                'nomes_atributos': dados_carregados['nomes_atributos'],
                'tipo_base': dados_carregados['tipo_base'],
                'amostra_padrao': [round(float(v), 4) for v in np.asarray(dados_carregados['X_test_raw'][0]).flatten()],
            }
            fator_escala = 1.0
            if dados_carregados['tipo_base'] == 'imagem':
                max_v = float(np.max(dados_carregados['X_train_raw']))
                fator_escala = max_v if max_v > 1.0 else 1.0

            estado_inferencia = {
                'modelo_instancia': modelo_instancia,
                'scaler': dados_carregados.get('scaler'),
                'nomes_classes': [str(c) for c in dados_carregados['nomes_classes']],
                'nomes_atributos': list(dados_carregados['nomes_atributos']),
                'tipo_base': dados_carregados['tipo_base'],
                'fator_escala': fator_escala,
            }
            ULTIMO_EXPERIMENTO['config'] = dict(config)
            ULTIMO_EXPERIMENTO['resultado'] = resultado
            ULTIMO_EXPERIMENTO['inferencia'] = estado_inferencia

            HISTORICO_SEQ += 1
            HISTORICO_ANALISES.insert(0, {
                'id': HISTORICO_SEQ,
                'hora': datetime.now().strftime('%H:%M:%S'),
                'modelo': modelo_tipo.upper(),
                'base': base_nome.upper(),
                'ativacao': ativacao.upper(),
                'epocas': epocas,
                'taxa_aprendizado': taxa_aprendizado,
                'batch_size': batch_size,
                'semente': semente,
                'acc_treino': resultado['acc_treino'],
                'acc_teste': resultado['acc_teste'],
                'perda_final': resultado['perda_final'],
                'config': dict(config),
                'resultado': resultado,
                'inferencia': estado_inferencia,
            })
            del HISTORICO_ANALISES[15:]
            historico_ativo_id = HISTORICO_SEQ

        except dados.DadosInvalidosError as e:
            erro = str(e)
        except Exception as e:
            traceback.print_exc()
            erro = f"Ocorreu um erro inesperado durante o processamento: {str(e)}"
    else:
        hist_id_str = request.args.get('historico_id')
        if hist_id_str and hist_id_str.isdigit():
            hist_id = int(hist_id_str)
            for item in HISTORICO_ANALISES:
                if item['id'] == hist_id:
                    config = dict(item['config'])
                    resultado = item['resultado']
                    historico_ativo_id = item['id']
                    ULTIMO_EXPERIMENTO['config'] = dict(config)
                    ULTIMO_EXPERIMENTO['resultado'] = resultado
                    ULTIMO_EXPERIMENTO['inferencia'] = item.get('inferencia')
                    break

    return render_template(
        'index.html',
        config=config,
        resultado=resultado,
        erro=erro,
        historico_lista=_resumo_historico(),
        historico_ativo_id=historico_ativo_id
    )


@app.route('/limpar_historico', methods=['GET'])
def limpar_historico():
    """Limpa a lista de histórico de análises da sessão em memória."""
    HISTORICO_ANALISES.clear()
    return redirect(url_for('index'))


@app.route('/download_relatorio', methods=['GET'])
def download_relatorio():
    """Permite download direto do relatório em PDF pelo usuário."""
    caminho_relatorio = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'relatorio_trabalho_integrador.pdf')
    if os.path.exists(caminho_relatorio):
        return send_file(caminho_relatorio, as_attachment=True, download_name='relatorio_trabalho_integrador.pdf')
    return "Relatório PDF ainda não gerado.", 404


@app.route('/download_relatorio_teste', methods=['GET'])
def download_relatorio_teste():
    """Gera e baixa instantaneamente o PDF leve do último teste executado (ou de um item do histórico)."""
    cfg = ULTIMO_EXPERIMENTO.get('config')
    res = ULTIMO_EXPERIMENTO.get('resultado')

    hist_id_str = request.args.get('historico_id')
    if hist_id_str and hist_id_str.isdigit():
        hist_id = int(hist_id_str)
        for item in HISTORICO_ANALISES:
            if item['id'] == hist_id:
                cfg = item['config']
                res = item['resultado']
                break

    if not res or not cfg:
        return "Nenhum experimento foi executado ainda para gerar o relatório do teste.", 404

    pdf_buffer = relatorio_teste_pdf.gerar_pdf_experimento_bytes(cfg, res)
    nome_modelo = str(cfg.get('modelo', 'modelo')).lower()
    nome_base = str(cfg.get('base', 'base')).lower()
    return send_file(
        pdf_buffer,
        as_attachment=True,
        mimetype='application/pdf',
        download_name=f"relatorio_teste_{nome_modelo}_{nome_base}.pdf"
    )


@app.route('/api/atributos', methods=['GET'])
def api_atributos():
    """Endpoint para preencher dinamicamente a lista de atributos da base no frontend."""
    base_nome = request.args.get('base', 'plantas').lower()
    try:
        dados_carregados = dados.carregar_base(nome_base=base_nome, teste_prop=0.25)
        return jsonify({
            'status': 'sucesso',
            'atributos': dados_carregados['nomes_atributos'],
            'tipo': dados_carregados['tipo_base']
        })
    except Exception as e:
        return jsonify({'status': 'erro', 'mensagem': str(e)}), 400


@app.route('/api/upload_csv', methods=['POST'])
def api_upload_csv():
    """Endpoint AJAX para upload direto de CSV com validação e preview de dados no site."""
    if 'arquivo_csv' not in request.files:
        return jsonify({'status': 'erro', 'mensagem': 'Nenhum arquivo enviado.'}), 400

    arquivo = request.files['arquivo_csv']
    if not arquivo or arquivo.filename == '':
        return jsonify({'status': 'erro', 'mensagem': 'Arquivo não selecionado.'}), 400

    if not arquivo.filename.lower().endswith('.csv'):
        return jsonify({'status': 'erro', 'mensagem': 'O arquivo deve possuir formato .csv.'}), 400

    nome_seguro = secure_filename(arquivo.filename)
    caminho = os.path.join(app.config['UPLOAD_FOLDER'], nome_seguro)
    arquivo.save(caminho)

    try:
        import pandas as pd
        df = pd.read_csv(caminho)
        if df.shape[1] < 2:
            return jsonify({'status': 'erro', 'mensagem': 'O CSV deve ter no mínimo 2 colunas (atributos e classe na última coluna).'}), 400
        if df.shape[0] < 5:
            return jsonify({'status': 'erro', 'mensagem': 'O arquivo possui poucas amostras. Mínimo de 5 amostras exigido.'}), 400

        col_classe = str(df.columns[-1])
        col_atributos = [str(c) for c in df.columns[:-1]]
        classes_unicas = [str(c) for c in df[col_classe].dropna().unique()][:10]

        # Amostra das primeiras 3 linhas para preview visual no site
        preview_linhas = []
        for _, row in df.head(3).iterrows():
            preview_linhas.append([str(v) if pd.notnull(v) else '-' for v in row.values])

        return jsonify({
            'status': 'sucesso',
            'nome_arquivo': nome_seguro,
            'caminho': caminho,
            'linhas': int(df.shape[0]),
            'colunas': int(df.shape[1]),
            'atributos': col_atributos,
            'coluna_classe': col_classe,
            'classes': classes_unicas,
            'preview_colunas': list(df.columns),
            'preview_linhas': preview_linhas
        })
    except Exception as e:
        return jsonify({'status': 'erro', 'mensagem': f'Erro ao processar arquivo CSV: {str(e)}'}), 400


@app.route('/api/prever', methods=['POST'])
def api_prever():
    """Executa inferência em tempo real com valores customizados para cada coluna."""
    inf = ULTIMO_EXPERIMENTO.get('inferencia')
    cfg = ULTIMO_EXPERIMENTO.get('config')
    if not inf or not cfg:
        return jsonify({'status': 'erro', 'mensagem': 'Execute um treinamento primeiro para testar uma nova amostra.'}), 400

    try:
        payload = request.get_json(silent=True) or {}
        valores_raw = payload.get('valores', [])
        nomes_atributos = inf['nomes_atributos']

        if len(valores_raw) != len(nomes_atributos):
            return jsonify({
                'status': 'erro',
                'mensagem': f'Informe exatamente {len(nomes_atributos)} valores (um para cada coluna).'
            }), 400

        valores_num = []
        for idx, val in enumerate(valores_raw):
            try:
                v_float = float(str(val).strip().replace(',', '.'))
                if not np.isfinite(v_float):
                    raise ValueError()
                valores_num.append(v_float)
            except ValueError:
                return jsonify({
                    'status': 'erro',
                    'mensagem': f'Valor inválido na coluna "{nomes_atributos[idx]}": "{val}". Informe um número válido.'
                }), 400

        X_in = np.array([valores_num], dtype=np.float32)
        if inf['tipo_base'] == 'imagem':
            X_proc = (X_in / inf['fator_escala']).astype(np.float32)
            if cfg.get('modelo') == 'cnn':
                X_proc_model = X_proc.reshape((-1, 8, 8))
            else:
                X_proc_model = X_proc
        else:
            scaler = inf.get('scaler')
            X_proc = scaler.transform(X_in).astype(np.float32) if scaler is not None else X_in
            X_proc_model = X_proc

        pred_idx = int(inf['modelo_instancia'].predict(X_proc_model)[0])
        nomes_classes = inf['nomes_classes']
        classe_prevista = nomes_classes[pred_idx] if 0 <= pred_idx < len(nomes_classes) else str(pred_idx)

        return jsonify({
            'status': 'sucesso',
            'classe_prevista': classe_prevista,
            'indice_classe': pred_idx,
            'modelo': str(cfg.get('modelo', '')).upper(),
            'valores_originais': [round(float(x), 4) for x in valores_num],
            'valores_padronizados': [round(float(x), 4) for x in X_proc.flatten().tolist()[:12]],
        })
    except Exception as e:
        return jsonify({'status': 'erro', 'mensagem': f'Falha ao classificar amostra: {str(e)}'}), 500


MODELO_DIGITS_CACHE = None


def _obter_modelo_imagem():
    """Retorna o modelo de imagem da sessão atual ou treina/reutiliza uma CNN 8x8 padrão."""
    global MODELO_DIGITS_CACHE
    inf = ULTIMO_EXPERIMENTO.get('inferencia')
    cfg = ULTIMO_EXPERIMENTO.get('config')

    if inf and cfg and inf.get('tipo_base') == 'imagem':
        return inf['modelo_instancia'], cfg.get('modelo', 'cnn').lower(), f"{cfg.get('modelo', 'CNN').upper()} (seu treino atual)"

    if MODELO_DIGITS_CACHE is None:
        d = dados.carregar_base(nome_base='digits', teste_prop=0.20, semente=42)
        cnn = modelos.CNNModel(
            num_filtros=16,
            kernel_size=3,
            taxa_aprendizado=0.01,
            epocas=25,
            batch_size=32,
            ativacao='relu',
            semente=42
        )
        cnn.fit(d['X_train'], d['y_train'], d['X_test'], d['y_test'])
        MODELO_DIGITS_CACHE = cnn

    return MODELO_DIGITS_CACHE, 'cnn', 'CNN 8×8 (pré-treinada)'


@app.route('/api/analisar_imagem', methods=['POST'])
def api_analisar_imagem():
    """Reconhece dígitos manuscritos a partir de uma matriz 8x8 normalizada em [0, 1]."""
    try:
        import torch
        payload = request.get_json(silent=True) or {}
        pixels = payload.get('pixels', [])
        if len(pixels) != 64:
            return jsonify({'status': 'erro', 'mensagem': 'A imagem deve conter exatamente 64 pixels (8×8).'}), 400

        arr = np.clip(np.array([float(p) for p in pixels], dtype=np.float32), 0.0, 1.0)
        if float(np.max(arr)) <= 0.01:
            return jsonify({'status': 'erro', 'mensagem': 'Desenhe um dígito ou envie uma imagem antes de analisar.'}), 400

        modelo_inst, tipo_mod, desc_modelo = _obter_modelo_imagem()

        if tipo_mod == 'cnn':
            X_in = arr.reshape((1, 1, 8, 8))
            modelo_inst.model.eval()
            with torch.no_grad():
                logits = modelo_inst.model(torch.tensor(X_in, dtype=torch.float32))
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        elif tipo_mod == 'mlp':
            X_in = arr.reshape((1, 64))
            modelo_inst.model.eval()
            with torch.no_grad():
                logits = modelo_inst.model(torch.tensor(X_in, dtype=torch.float32))
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        else:
            X_in = arr.reshape((1, 64))
            raw = modelo_inst.predict_raw(X_in)[0]
            exp_r = np.exp(raw - np.max(raw))
            probs = exp_r / np.sum(exp_r)

        top_indices = np.argsort(probs)[::-1][:3]
        digito_previsto = int(top_indices[0])
        confianca_pct = round(float(probs[digito_previsto]) * 100.0, 1)

        top3 = [
            {'digito': int(idx), 'prob_pct': round(float(probs[idx]) * 100.0, 1)}
            for idx in top_indices
        ]

        return jsonify({
            'status': 'sucesso',
            'digito_previsto': digito_previsto,
            'confianca_pct': confianca_pct,
            'modelo_usado': desc_modelo,
            'top3': top3
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({'status': 'erro', 'mensagem': f'Erro ao analisar imagem: {str(e)}'}), 500


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
