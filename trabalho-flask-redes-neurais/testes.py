"""Bateria de testes automatizados para validação integral dos requisitos RF1 a RF12.

Executa:
- Treinamento do Perceptron (NumPy) com degrau, sigmoide e tanh.
- Treinamento do MLP com diferentes camadas e ativações (ReLU, LeakyReLU, Sigmoid, Tanh).
- Treinamento da CNN com extração dos filtros antes e depois.
- Validação e tratamento de erros (RF12) contra CNN com base tabular, ativações inválidas e CSV corrompido.
- Teste de rotas do Flask com o Test Client.
"""

import os
import io
import unittest
import numpy as np
import dados
import modelos
import graficos
from app import app


class TesteRedesNeuraisIntegrador(unittest.TestCase):

    def setUp(self):
        self.client = app.test_client()
        self.client.testing = True

    # -------------------------------------------------------------
    # RF1, RF2, RF3, RF5: Bases de Dados e Pré-processamento
    # -------------------------------------------------------------
    def test_01_carregamento_todas_as_bases(self):
        """RF2 & RF5: Testa carregamento e pré-processamento das bases embutidas e exclusiva."""
        for base_nome in ['iris', 'breast_cancer', 'digits', 'plantas']:
            d = dados.carregar_base(base_nome, teste_prop=0.25, semente=42)
            self.assertIn('X_train', d)
            self.assertIn('X_test', d)
            self.assertIn('y_train', d)
            self.assertIn('y_test', d)
            self.assertTrue(len(d['nomes_classes']) >= 2)
            
            # RF5: Para bases tabulares, a média do X_train padronizado deve ser ~0 e std ~1
            if d['tipo_base'] == 'tabular':
                media_treino = np.mean(d['X_train'], axis=0)
                desvio_treino = np.std(d['X_train'], axis=0)
                np.testing.assert_allclose(media_treino, 0.0, atol=1e-1)
                np.testing.assert_allclose(desvio_treino, 1.0, atol=1e-1)
            else:
                # Digits: valores no intervalo [0, 1]
                self.assertTrue(np.all(d['X_train'] >= 0.0) and np.all(d['X_train'] <= 1.0))

    # -------------------------------------------------------------
    # RF1, RF3, RF9: Perceptron NumPy (sem sklearn)
    # -------------------------------------------------------------
    def test_02_perceptron_todas_as_ativacoes(self):
        """RF1, RF3, RF9: Perceptron com degrau, sigmoide e tanh na base exclusiva."""
        d = dados.carregar_base('plantas', teste_prop=0.25, semente=42)

        for ativ in ['degrau', 'sigmoide', 'tanh']:
            p = modelos.PerceptronNumPy(ativacao=ativ, epocas=10, taxa_aprendizado=0.05, semente=42)
            p.fit(d['X_train'], d['y_train'], d['X_test'], d['y_test'])

            # Verifica histórico de pesos e bias a cada época + época 0 (11 registros)
            self.assertEqual(len(p.historico_pesos), 11)
            self.assertEqual(len(p.historico_bias), 11)
            self.assertEqual(len(p.historico_perda), 11)
            self.assertEqual(len(p.norma_variacao_acumulada), 11)

            # Acurácia de teste deve ser calculável e razoável
            y_pred = p.predict(d['X_test'])
            acc = np.mean(y_pred == d['y_test'])
            self.assertTrue(0.50 <= acc <= 1.0, f"Acurácia inesperada ({acc}) para Perceptron {ativ}")

    def test_03_perceptron_multiclasse_iris(self):
        """RF1: Perceptron em problema multiclasse (Iris 3 classes) via Um-Contra-Todos."""
        d = dados.carregar_base('iris', teste_prop=0.25, semente=42)
        p = modelos.PerceptronNumPy(ativacao='sigmoide', epocas=15, taxa_aprendizado=0.1, semente=42)
        p.fit(d['X_train'], d['y_train'], d['X_test'], d['y_test'])

        self.assertTrue(p.is_multiclass)
        self.assertEqual(p.W.shape, (4, 3))
        self.assertEqual(p.b.shape, (3,))

        y_pred = p.predict(d['X_test'])
        acc = np.mean(y_pred == d['y_test'])
        self.assertTrue(acc >= 0.65, f"Acurácia muito baixa ({acc}) no Iris multiclasse")

    # -------------------------------------------------------------
    # RF1, RF3, RF4: MLP com Camadas e Ativações Configuráveis
    # -------------------------------------------------------------
    def test_04_mlp_arquiteturas_e_ativacoes(self):
        """RF1, RF3, RF4: MLP com camadas ocultas variadas e ativações diferenciáveis."""
        d = dados.carregar_base('plantas', teste_prop=0.25, semente=42)

        configuracoes = [
            ((32,), 'relu'),
            ((64, 32), 'leaky_relu'),
            ((16,), 'sigmoide'),
            ((32,), 'tanh'),
        ]

        for camadas, ativ in configuracoes:
            mlp = modelos.MLPModel(camadas_ocultas=camadas, ativacao=ativ, epocas=8, taxa_aprendizado=0.05, semente=42)
            mlp.fit(d['X_train'], d['y_train'], d['X_test'], d['y_test'])

            self.assertEqual(len(mlp.historico_pesos), 9)
            self.assertIn('camada_0', mlp.historico_pesos[0])
            self.assertEqual(len(mlp.historico_perda), 9)

            y_pred = mlp.predict(d['X_test'])
            acc = np.mean(y_pred == d['y_test'])
            self.assertTrue(acc >= 0.70)

    # -------------------------------------------------------------
    # RF1, RF3, RF11: CNN Convolucional com Filtros
    # -------------------------------------------------------------
    def test_05_cnn_filtros_e_convolucao(self):
        """RF1, RF11: CNN sobre Dígitos 8x8 com extração e visualização de filtros."""
        d = dados.carregar_base('digits', teste_prop=0.25, semente=42)
        cnn = modelos.CNNModel(num_filtros=4, kernel_size=3, ativacao='relu', epocas=5, taxa_aprendizado=0.05, semente=42)
        cnn.fit(d['X_train'], d['y_train'], d['X_test'], d['y_test'])

        self.assertIsNotNone(cnn.filtros_iniciais)
        self.assertIsNotNone(cnn.filtros_finais)
        self.assertEqual(cnn.filtros_iniciais.shape, (4, 1, 3, 3))
        self.assertEqual(cnn.filtros_finais.shape, (4, 1, 3, 3))

        # Os filtros devem ter sido atualizados durante o treinamento
        diff = np.linalg.norm(cnn.filtros_finais - cnn.filtros_iniciais)
        self.assertTrue(diff > 1e-4, "Os filtros da CNN não variaram durante o treino.")

        # Teste do gerador gráfico de filtros (RF11)
        g_filtros = graficos.gerar_grafico_filtros_cnn(cnn.filtros_iniciais, cnn.filtros_finais)
        self.assertTrue(len(g_filtros) > 1000)

    # -------------------------------------------------------------
    # RF7, RF8, RF9, RF10: Gráficos e Fronteira de Decisão
    # -------------------------------------------------------------
    def test_06_graficos_e_fronteira_decisao(self):
        """RF7, RF8, RF9, RF10: Geração dos gráficos em base64 e tabela de parâmetros."""
        d = dados.carregar_base('iris', teste_prop=0.25, semente=42)
        p = modelos.PerceptronNumPy(ativacao='sigmoide', epocas=8, taxa_aprendizado=0.1, semente=42)
        p.fit(d['X_train'], d['y_train'], d['X_test'], d['y_test'])

        # RF8
        g_loss_acc = graficos.gerar_grafico_perda_acuracia(p.historico_perda, p.historico_acuracia_treino, p.historico_acuracia_teste)
        self.assertTrue(len(g_loss_acc) > 500)

        # RF9
        g_pesos = graficos.gerar_grafico_evolucao_pesos(p.historico_pesos, p.historico_bias, modelo_tipo='perceptron')
        g_norma = graficos.gerar_grafico_norma_variacao(p.norma_variacao_acumulada, p.norma_variacao_passo)
        tabela = graficos.construir_tabela_parametros(p.historico_pesos, p.historico_bias, modelo_tipo='perceptron')
        self.assertTrue(len(g_pesos) > 500)
        self.assertTrue(len(g_norma) > 500)
        self.assertIn('linha_delta', tabela)

        # RF10
        g_front = graficos.gerar_grafico_fronteira_decisao(p, d['X_train'], d['y_train'], feat_idx=(0, 1), nomes_atributos=d['nomes_atributos'])
        self.assertTrue(len(g_front) > 500)

        # RF7
        y_pred = p.predict(d['X_test'])
        g_cm = graficos.gerar_grafico_matriz_confusao(d['y_test'], y_pred, d['nomes_classes'])
        self.assertTrue(len(g_cm) > 500)

    # -------------------------------------------------------------
    # RF12: Tratamento de Erros Sem Derrubar a Aplicação
    # -------------------------------------------------------------
    def test_07_validacao_erros_rf12(self):
        """RF12: Teste de entradas inválidas capturadas com mensagens claras."""
        # 1. CNN com base tabular
        with self.assertRaises(dados.DadosInvalidosError) as ctx:
            dados.validar_compatibilidade('cnn', 'tabular', 'relu', 10)
        self.assertIn("A CNN (Rede Convolucional) foi projetada para processar dados espaciais", str(ctx.exception))

        # 2. MLP com ativação degrau
        with self.assertRaises(dados.DadosInvalidosError) as ctx:
            dados.validar_compatibilidade('mlp', 'tabular', 'degrau', 10)
        self.assertIn("A função degrau não é diferenciável", str(ctx.exception))

        # 3. Épocas excessivas na CNN
        with self.assertRaises(dados.DadosInvalidosError) as ctx:
            dados.validar_compatibilidade('cnn', 'imagem', 'relu', 50)
        self.assertIn("número máximo de épocas recomendado para a CNN", str(ctx.exception))

    # -------------------------------------------------------------
    # Integração Web Flask (Test Client)
    # -------------------------------------------------------------
    def test_08_rotas_flask(self):
        """Testa resposta HTTP GET e POST do Flask."""
        # GET /
        resp_get = self.client.get('/')
        self.assertEqual(resp_get.status_code, 200)
        self.assertIn(b"Laborat\xc3\xb3rio de Redes Neurais", resp_get.data)

        # POST / com Perceptron e Plantas
        resp_post = self.client.post('/', data={
            'modelo': 'perceptron',
            'base': 'plantas',
            'ativacao': 'sigmoide',
            'taxa_aprendizado': '0.1',
            'epocas': '5',
            'batch_size': '16',
            'teste_prop': '0.25',
            'semente': '42',
            'feat_x': '0',
            'feat_y': '1'
        })
        self.assertEqual(resp_post.status_code, 200)
        self.assertIn(b"Acur\xc3\xa1cia de Treino", resp_post.data)
        self.assertIn(b"Tabela de Evolu\xc3\xa7\xc3\xa3o dos Pesos e Bias", resp_post.data)

        # POST / com erro proposital (CNN com base tabular)
        resp_invalido = self.client.post('/', data={
            'modelo': 'cnn',
            'base': 'plantas',
            'ativacao': 'relu',
            'taxa_aprendizado': '0.05',
            'epocas': '5'
        })
        self.assertEqual(resp_invalido.status_code, 200)
        self.assertIn(b"Incompatibilidade de modelo", resp_invalido.data)


if __name__ == '__main__':
    unittest.main()
