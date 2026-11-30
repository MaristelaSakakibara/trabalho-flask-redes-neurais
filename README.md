# Trabalho Integrador: Aplicação Flask para Redes Neurais
**Disciplina:** Aprendizado de Máquina (PEPAPRM)  
**Tema:** Perceptron, MLP e CNN com Rastreamento Época a Época de Pesos e Bias  
**Aluno:** Mari  
**Base Exclusiva:** `plantas_tratado.csv` (Cultivo de Plantas em Ambiente Interno - 3.000 amostras, 14 atributos)

---

## 1. Visão Geral do Projeto

Esta aplicação web desenvolvida em **Flask** oferece um ambiente interativo completo para treinamento, diagnóstico e análise detalhada de três famílias fundamentais de Redes Neurais Artificiais:
1. **Perceptron de Camada Única:** Implementado exclusivamente com **NumPy** (sem `sklearn.linear_model.Perceptron`), suportando regras de atualização clássica (Hebb/Rosenblatt para degrau) e Regra Delta baseada em gradiente (Sigmoide e Tangente Hiperbólica), com classificação binária e multiclasse (Um-Contra-Todos).
2. **Perceptron Multicamadas (MLP):** Camadas ocultas e neurônios totalmente configuráveis, suportando ativações diferenciáveis (**Sigmoide, Tanh, ReLU e Leaky ReLU**), com histórico de pesos, bias e mapas de calor de conexões sinápticas.
3. **Rede Neural Convolucional (CNN):** Rede convolucional funcional para dados espaciais (Dígitos 8x8), composta por Convolução 2D, ativação configurável, Max Pooling 2D e Camada Densa Softmax, com inspeção direta dos filtros convolucionais (kernels) antes e depois do treinamento.

A aplicação atende **100% dos requisitos funcionais (RF1 a RF12)** e contempla as exigências das seções 6, 7, 8, 9 e 10 do enunciado oficial.

---

## 2. Estrutura do Repositório

```text
Arquivos-20261109/
├── app.py                            # Rotas Flask (GET /, POST /, /api/atributos, download)
├── modelos.py                        # Perceptron (NumPy), MLP e CNN com histórico de pesos/bias
├── dados.py                          # Carregamento de bases, validações e pré-processamento sem leakage
├── graficos.py                       # Geração de gráficos em base64 e tabelas de parâmetros com delta
├── gerar_relatorio.py                # Execução de experimentos empíricos e compilação do PDF
├── testes.py                         # Bateria de testes unitários e de integração
├── requirements.txt                  # Dependências do projeto
├── README.md                         # Documentação completa de uso e reprodução
├── relatorio_trabalho_integrador.pdf # Relatório técnico oficial de 4 páginas
├── templates/
│   └── index.html                    # Interface web semântica, responsiva e limpa
├── static/
│   ├── css/
│   │   └── style.css                 # Folha de estilos moderna e acadêmica
│   └── js/
│       └── main.js                   # Interatividade, validações dinâmicas e loading
├── uploads/                          # Diretório para armazenamento seguro de CSVs enviados
│   └── .gitkeep
├── plantas.csv                       # Base bruta de plantas
├── plantas_tratado.csv               # Base tratada exclusiva do aluno
└── relatorio_assets/                 # Gráficos em alta resolução dos experimentos empíricos
```

---

## 3. Instruções de Instalação e Execução

### Pré-requisitos
- Python 3.10, 3.11 ou 3.12 instalado.
- Gerenciador de pacotes `pip`.

### Passo a passo para execução em máquina limpa

1. **Clonar ou acessar o diretório do projeto:**
   ```bash
   cd /caminho/para/o/projeto
   ```

2. **(Opcional, porém recomendado) Criar e ativar um ambiente virtual:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # No Linux / macOS
   # venv\Scripts\activate   # No Windows
   ```

3. **Instalar todas as dependências:**
   ```bash
   pip install -r requirements.txt
   ```
   *Nota:* Em ambientes Linux com Python 3.12 (PEP 668), se não utilizar venv, adicione a flag `--break-system-packages`.

4. **Executar a aplicação:**
   ```bash
   python app.py
   ```

5. **Acessar no navegador:**
   Abra `http://localhost:5000` (ou `http://127.0.0.1:5000`).

---

## 4. Execução dos Testes Automatizados

O projeto inclui uma suíte completa de testes unitários que valida modelos, carregamento de dados, pré-processamento, geração de gráficos, tratamento de exceções (RF12) e rotas Flask:

```bash
python testes.py
```

*Resultado esperado:* 8 testes executados com `OK` (100% de sucesso).

---

## 5. Geração e Re-execução do Relatório Técnico em PDF

Para re-executar os experimentos reais na base de plantas e regerar o relatório técnico de 4 páginas em PDF:

```bash
python gerar_relatorio.py
```

O arquivo `relatorio_trabalho_integrador.pdf` será gerado automaticamente na raiz do projeto e também fica disponível para download direto na interface web através do botão **"Baixar Relatório Técnico (PDF)"**.

---

## 6. Verificação dos Requisitos Funcionais (RF1 a RF12)

| Requisito | Descrição | Status | Detalhes da Implementação e Testes |
|---|---|:---:|---|
| **RF1** | Escolha do modelo (Perceptron, MLP, CNN) | **IMPLEMENTADO & TESTADO** | Seletor intuitivo no formulário. Modelos implementados em `modelos.py` e validados em `testes.py`. |
| **RF2** | Escolha da base de dados (embutidas + CSV exclusivo + upload) | **IMPLEMENTADO & TESTADO** | Bases Iris, Breast Cancer, Dígitos 8x8 e Plantas embutidas. Suporte a upload dinâmico de CSV sem reiniciar servidor. |
| **RF3** | Funções de ativação adequadas por modelo | **IMPLEMENTADO & TESTADO** | Perceptron: Degrau, Sigmoide, Tanh. MLP: Sigmoide, Tanh, ReLU, Leaky ReLU. CNN: ReLU, Leaky ReLU, Sigmoide, Tanh. |
| **RF4** | Hiperparâmetros configuráveis | **IMPLEMENTADO & TESTADO** | Taxa de aprendizado, épocas, tamanho de lote, proporção treino/teste, semente aleatória, camadas ocultas (MLP) e filtros/kernel (CNN). |
| **RF5** | Pré-processamento estrito sem vazamento de dados | **IMPLEMENTADO & TESTADO** | `StandardScaler` ajustado **apenas** no treino em `dados.py`. Imagens normalizadas em [0, 1]. |
| **RF6** | Botão para treinar e exibir na própria página | **IMPLEMENTADO & TESTADO** | Botão com feedback visual, spinner assíncrono e renderização na mesma página. |
| **RF7** | Métricas completas de avaliação | **IMPLEMENTADO & TESTADO** | Acurácia de treino, acurácia de teste, perda final e matriz de confusão anotada do conjunto de teste. |
| **RF8** | Gráficos de perda e acurácia por época | **IMPLEMENTADO & TESTADO** | Curvas temporais geradas em Matplotlib e convertidas para Base64 em `graficos.py`. |
| **RF9** | Ajuste dos pesos e bias (Item de maior peso - 2.0 pts) | **IMPLEMENTADO & TESTADO** | Pesos e bias iniciais (época 0) e finais, tabela com linha &Delta; total, gráfico de evolução temporal, norma da variação dos pesos e mapas de calor de pesos do MLP. |
| **RF10** | Fronteira de decisão do Perceptron em épocas selecionadas | **IMPLEMENTADO & TESTADO** | Usuário escolhe 2 atributos. Aplicação traça as retas nas épocas 0, 1, 5 e final sobre os pontos de treino. |
| **RF11** | Visualização de filtros da CNN (Antes vs Depois) | **IMPLEMENTADO & TESTADO** | Exibição em grade dos filtros convolucionais na época inicial e na época final para inspeção dos padrões aprendidos. |
| **RF12** | Tratamento robusto de erros | **IMPLEMENTADO & TESTADO** | Alertas claros na interface para entradas inválidas (ex.: CNN com base tabular, degrau no MLP, épocas excessivas, CSV mal formatado) sem derrubar o servidor. |

---

## 7. Destaques da Análise e Relatório Técnico (Seção 7)

1. **Cálculo Manual (Seção 7.1):** Realizado passo a passo para a primeira amostra da base exclusiva de Plantas. A propagação, o erro linear ($e = 0,65933$), o termo local ($\delta = 0,14809$) e o gradiente resultaram em novos pesos e bias idênticos aos da aplicação (diferença nula de $0,000000$), comprovando a exatidão da implementação.
2. **Ativações no Perceptron:** O degrau oscila na base não-linearmente separável; a sigmoide e a tanh convergem de forma assintótica suave pela Regra Delta.
3. **Perceptron vs MLP:** O Perceptron estabiliza em ~82.3% de acurácia devido à limitação linear; o MLP com camadas ocultas projeta o espaço para dimensões superiores, alcançando 87.2% de acurácia.
4. **Ativações no MLP:** ReLU e Leaky ReLU convergem significativamente mais rápido que Sigmoide e Tanh por evitarem o desvanecimento do gradiente.
5. **Taxa de Aprendizado:** $\eta = 0.001$ converge com lentidão excessiva; $\eta = 0.1$ atinge o equilíbrio ideal; $\eta = 1.0$ gera instabilidade e oscilações na função de custo.
6. **Filtros da CNN:** A transição dos kernels de ruído gaussiano (época 0) para detectores de bordas verticais, horizontais e contrastes diagonais (época 12) evidencia o aprendizado hierárquico espacial sobre dígitos manuscritos.
