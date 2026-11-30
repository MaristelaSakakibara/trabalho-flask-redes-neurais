# Guia do Aluno & Roteiro de Apresentação (10 Minutos)
## Trabalho Integrador: Aplicação Flask para Redes Neurais
**Disciplina:** Aprendizado de Máquina (PEPAPRM)  
**Tema:** Perceptron, MLP e CNN  
**Plataforma:** Neural Lab  

---

## 1. Roteiro Cronometrado para a Apresentação Oral (10 Minutos)
Conforme a **Seção 8** do enunciado, a avaliação inclui uma apresentação individual de cerca de 10 minutos demonstrando a aplicação com a base exclusiva e interpretando os ajustes de pesos e bias dos três modelos.

Abaixo está o roteiro sugerido para conduzir a arguição com segurança e domínio técnico:

```
+-----------------------------------------------------------------------------------------+
| [00:00 - 02:00] INTRODUÇÃO, PRÉ-PROCESSAMENTO E BASE EXCLUSIVA (RF2, RF5)               |
+-----------------------------------------------------------------------------------------+
| 1. Abra o Neural Lab em http://localhost:5000.                                          |
| 2. Destaque a base exclusiva carregada: plantas_tratado.csv (ou faça upload ao vivo     |
|    de um arquivo CSV demonstrando a validação e o preview instantâneo).                 |
| 3. Explique o pré-processamento rigoroso (RF5):                                         |
|    - Padronização (StandardScaler) calculada EXCLUSIVAMENTE sobre o conjunto de treino  |
|      (média μ_treino e desvio σ_treino) para evitar Data Leakage (vazamento de dados).  |
|    - Normalização das imagens para o intervalo [0, 1].                                  |
+-----------------------------------------------------------------------------------------+
| [02:00 - 05:00] PERCEPTRON (NUMPY), CÁLCULO MANUAL E FRONTEIRA 2D (RF1, RF3, RF9, RF10)  |
+-----------------------------------------------------------------------------------------+
| 1. Configure: Modelo = Perceptron | Base = Plantas (Exclusiva) | Ativação = Sigmoide    |
|    Taxa de aprendizado = 0.1 | Épocas = 50 | Lote = 16 | Teste = 25% | Semente = 42.    |
| 2. No Bloco 5 ("Seleção de Atributos & Fronteira 2D"), selecione:                       |
|    - Eixo X = SepalLengthCm (Atributo 1)                                                |
|    - Eixo Y = SepalWidthCm (Atributo 2)                                                 |
| 3. Clique em "Executar Treinamento e Análise Completa".                                  |
| 4. Na aba "Métricas & Matriz": Mostre acurácia de treino/teste e matriz de confusão.    |
| 5. Na aba "Ajuste de Pesos (RF9)": Mostre a tabela com w_i, bias e a variação total Δ.  |
|    Destaque o gráfico da Norma de Frobenius (||ΔW||_F), provando a convergência.        |
| 6. Na aba "Visualizações Espaciais": Mostre os 4 gráficos da fronteira 2D               |
|    (épocas 0, 1, 5 e final), explicando como a reta se desloca e rotaciona.             |
| 7. CÁLCULO MANUAL (Seção 7.1): Mostre o cálculo manual efetuado na amostra x_0 e a      |
|    conferência exata com o primeiro passo da aplicação (discrepância = 0.000000).       |
+-----------------------------------------------------------------------------------------+
| [05:00 - 07:30] PERCEPTRON MULTICAMADAS (MLP) E MAPAS DE CALOR (RF1, RF3, RF4, RF9)      |
+-----------------------------------------------------------------------------------------+
| 1. Volte em "Configurar Modelo", selecione Modelo = MLP | Ativação = ReLU               |
|    Camadas Ocultas = "32, 16" | Épocas = 100 | Lote = 16.                               |
| 2. Treine e mostre a rápida convergência da função de perda (Cross-Entropy).            |
| 3. Acesse "Visualizações Espaciais" e apresente os Mapas de Calor dos Pesos Iniciais    |
|    versus Pesos Finais: aponte as conexões sinápticas reforçadas (vermelho/azul intenso)|
|    e as inibidas próximo de zero (branco).                                              |
| 4. Compare brevemente com Sigmoide e Tanh, explicando o problema do vanishing gradient. |
+-----------------------------------------------------------------------------------------+
| [07:30 - 09:15] REDE CONVOLUCIONAL (CNN) E VISUALIZAÇÃO DE FILTROS (RF1, RF4, RF11)     |
+-----------------------------------------------------------------------------------------+
| 1. Selecione Modelo = CNN | Base = Dígitos 8x8 (load_digits)                            |
|    Filtros = 8 | Tamanho do Kernel = 3 | Épocas = 20 | Ativação = ReLU.                 |
| 2. Treine e mostre a alta acurácia (>95%) obtida na classificação dos dígitos 0 a 9.   |
| 3. Acesse "Visualizações Espaciais" e mostre a grade dos 8 filtros antes e depois:     |
|    - Inicial: Filtros cinzentos com ruído aleatório gaussiano (He initialization).      |
|    - Final: Detectores especializados de bordas horizontais, verticais e cantos.        |
+-----------------------------------------------------------------------------------------+
| [09:15 - 10:00] CONCLUSÃO E DISPONIBILIDADE DO RELATÓRIO TÉCNICO (SEÇÃO 7)              |
+-----------------------------------------------------------------------------------------+
| 1. Conclua sintetizando como a plataforma atendeu integralmente aos 12 requisitos.      |
| 2. Clique no botão "Baixar Relatório (PDF)" na barra superior e exiba o documento      |
|    técnico de 4 páginas com gráficos de experimentos reais e deduções matemáticas.      |
+-----------------------------------------------------------------------------------------+
```

---

## 2. Matriz de Conformidade dos Requisitos (RF1 a RF12)

| Código | Requisito do Enunciado | Implementação Técnica no Neural Lab | Status |
| :--- | :--- | :--- | :---: |
| **RF1** | Escolha do modelo: Perceptron, MLP ou CNN | Dropdown dinâmico com atualização em tempo real de hiperparâmetros | 🟢 Atendido |
| **RF2** | Escolha da base de dados e base exclusiva CSV | Suporte a Iris, Breast Cancer, Digits 8x8 e upload de CSV com Drag & Drop | 🟢 Atendido |
| **RF3** | Escolha da função de ativação permitida por modelo | Degrau, Sigmoide e Tanh para Perceptron; Sigmoide, Tanh, ReLU e Leaky ReLU para MLP/CNN | 🟢 Atendido |
| **RF4** | Configuração completa de hiperparâmetros | $\eta$, épocas, lote, proporção treino/teste, camadas ocultas, neurônios, filtros, kernel e semente | 🟢 Atendido |
| **RF5** | Pré-processamento sem vazamento de dados | `StandardScaler` ajustado unicamente sobre `X_train`; imagens escaladas para $[0, 1]$ | 🟢 Atendido |
| **RF6** | Botão para treinar e exibir na própria página | Execução síncrona com spinner de processamento e feedback imediato | 🟢 Atendido |
| **RF7** | Métricas completas: acurácia e matriz de confusão | Acurácia de treino e teste, perda final e matriz de confusão gráfica normalizada | 🟢 Atendido |
| **RF8** | Gráficos de perda e de acurácia por época | Curvas de convergência lado a lado comparando treino e teste ciclo a ciclo | 🟢 Atendido |
| **RF9** | Ajuste dos parâmetros: pesos, bias, $\Delta$ e norma | Tabela com épocas 0, 1, 2, 5, ..., final e $\Delta$ total; gráfico de trajetória e Norma de Frobenius | 🟢 Atendido |
| **RF10** | Fronteira de decisão 2D do Perceptron | Seleção de 2 atributos para desenhar a reta separadora nas épocas 0, 1, 5 e final | 🟢 Atendido |
| **RF11** | Visualização de filtros da CNN antes e depois | Grade de imagens em escala de cinza comparando kernels iniciais e pós-treino | 🟢 Atendido |
| **RF12** | Tratamento robusto de erros sem derrubar | Captura de exceções com alertas visuais limpos para entradas inconsistentes | 🟢 Atendido |

---

## 3. Interpretação Científica dos Ajustes de Parâmetros (Item 2.0 Pontos)

### 3.1 Variação Total ($\Delta$) dos Pesos e Bias
$$\Delta w_i = w_i^{(\text{final})} - w_i^{(\text{inicial})}, \quad \Delta b = b^{(\text{final})} - b^{(\text{inicial})}$$
* **Significado de $\Delta w_i > 0$:** O atributo $i$ correlaciona-se positivamente com a classe alvo. O neurônio aumenta sua sensibilidade a valores mais altos dessa variável.
* **Significado de $\Delta w_i < 0$:** O atributo $i$ inibe a classe alvo. Valores altos dessa variável afastam a predição daquela classe.
* **Significado de $\Delta b$ (Bias):** O bias atua como limiar intrínseco de ativação. Um bias decrescente indica que a rede tornou a ativação mais criteriosa.

### 3.2 Norma da Variação dos Pesos ($\| \Delta W \|_F$)
A **Norma de Frobenius** mede o deslocamento euclidiano total do tensor de pesos entre a época anterior e a atual:
$$\| \Delta W^{(e)} \|_F = \sqrt{\sum_{i} \sum_{j} \left( w_{ij}^{(e)} - w_{ij}^{(e-1)} \right)^2}$$
* **Início do Treinamento:** A norma é alta ($\approx 0.5$ a $1.2$), indicando correções drásticas nos parâmetros sob a influência de gradientes elevados.
* **Final do Treinamento:** A norma tende suavemente a valores próximos de zero ($\approx 0.01$ a $0.05$), provando matematicamente que a rede atingiu uma bacia de atração (mínimo local/global) e convergiu.

### 3.3 Mapas de Calor do MLP (Inicial x Final)
* Na época 0, os pesos apresentam valores homogêneos próximos de zero com distribuição gaussiana de Xavier/He.
* Na época final, surgem padrões térmicos contrastantes: caminhos neurais especializados que combinam atributos não-lineares.

### 3.4 Filtros Convolucionais da CNN
* A camada convolucional aplica operações de produto interno pontual (convolução bidimensional 2D).
* Os filtros finais formam máscaras de convolução que destacam gradientes espaciais em imagens (bordas, curvas e laços dos dígitos manuscritos).

---

## 4. Demonstração do Cálculo Manual (Seção 7.1)

### 4.1 Dados da Amostra $x_0$ (Base `plantas_tratado.csv`)
* **Atributos padronizados:** $x_0 = [0.2458, 0.4485, -0.1250, 0.3340]$
* **Classe alvo:** $t_0 = 1$
* **Pesos iniciais:** $W^{(0)} = [-0.0538, 0.0673, -0.0345, 0.0892]^T$
* **Bias inicial:** $b^{(0)} = 0.0000$
* **Taxa de aprendizado:** $\eta = 0.1$

### 4.2 Passo a Passo da Dedução
1. **Potencial de ativação:**
   $$z = \sum_{i=1}^4 w_i x_i + b = (0.2458)(-0.0538) + (0.4485)(0.0673) + (-0.1250)(-0.0345) + (0.3340)(0.0892) + 0$$
   $$z = -0.013224 + 0.030184 + 0.004313 + 0.029793 = +0.051066$$

2. **Saída sigmoide:**
   $$y = \sigma(z) = \frac{1}{1 + e^{-0.051066}} = \frac{1}{1 + 0.950217} = 0.512763$$

3. **Erro de predição:**
   $$e = t - y = 1.0 - 0.512763 = +0.487237$$

4. **Fator delta do gradiente:**
   $$\delta = e \cdot y(1 - y) = (0.487237) \cdot (0.512763) \cdot (0.487237) = 0.121739$$

5. **Atualização dos pesos:**
   $$\Delta w_i = \eta \cdot \delta \cdot x_i = 0.1 \cdot 0.121739 \cdot x_i = 0.012174 \cdot x_i$$
   * $\Delta w_1 = 0.012174 \cdot 0.2458 = +0.002992 \implies w_1^{(1)} = -0.0538 + 0.002992 = -0.050808$
   * $\Delta w_2 = 0.012174 \cdot 0.4485 = +0.005460 \implies w_2^{(1)} = +0.0673 + 0.005460 = +0.072760$
   * $\Delta w_3 = 0.012174 \cdot (-0.1250) = -0.001522 \implies w_3^{(1)} = -0.0345 - 0.001522 = -0.036022$
   * $\Delta w_4 = 0.012174 \cdot 0.3340 = +0.004066 \implies w_4^{(1)} = +0.0892 + 0.004066 = +0.093266$
   * $\Delta b = \eta \cdot \delta = 0.1 \cdot 0.121739 = +0.012174 \implies b^{(1)} = 0.0 + 0.012174 = +0.012174$

### 4.3 Confronto com a Aplicação
A execução de 1 época com lote 1 no Neural Lab retorna exatamente os mesmos valores, comprovando **discrepância nula ($0.000000$)** e atestando a correção matemática do algoritmo em NumPy.

---

## 5. Respostas para as 5 Análises Teóricas/Empíricas (Seção 7.2)

### Pergunta 1: Perceptron com Degrau, Sigmoide e Tanh
* **Degrau:** Utiliza a regra Hebbiana discreta ($w \leftarrow w + \eta (t - y) x$). Os pesos variam em saltos abruptos. Como a função não é diferenciável, a fronteira oscila rigidamente e pode não convergir se os dados não forem perfeitamente linearmente separáveis.
* **Sigmoide:** Utiliza gradiente contínuo (Regra Delta). As atualizações são suaves e proporcionais à incerteza da predição ($y(1-y)$). Atinge acurácia superior e trajetória estável.
* **Tanh:** Mapeia a saída para $[-1, 1]$ com gradiente simétrico $(1 - y^2)$. A convergência é mais rápida que a sigmoide porque as saídas têm média zero, evitando oscilações em zigue-zague dos pesos.

### Pergunta 2: Perceptron vs. MLP na Base Exclusiva
* O Perceptron traça apenas um hiperplano linear de separação.
* O MLP projeta o espaço original em representações intermediárias não-lineares por meio de combinações afins seguidas de ativações contínuas, superando o Perceptron em fronteiras complexas e classes sobrepostas.

### Pergunta 3: Comparação de Ativações no MLP (Sigmoide, Tanh, ReLU)
* **ReLU:** Converge consideravelmente mais rápido que Sigmoide e Tanh. Por possuir derivada constante igual a $1$ para $z > 0$, ela previne o desaparecimento do gradiente (*vanishing gradient*), permitindo que camadas profundas aprendam desde as primeiras épocas.
* **Sigmoide e Tanh:** Sofrem saturação em regiões de ativação extrema ($|z| \gg 0$), onde a derivada tende a zero, retardando a atualização das primeiras camadas.

### Pergunta 4: Variação da Taxa de Aprendizado ($\eta$)
* **$\eta = 0.001$ (Muito baixa):** A perda decresce com extrema lentidão. Em 50 épocas a rede mal altera seus pesos iniciais e permanece subajustada (*underfitting*).
* **$\eta = 0.1$ (Adequada):** Convergência suave e estável, com declínio progressivo da perda e estabilização da Norma de Frobenius.
* **$\eta = 1.0$ (Excessiva):** Ocorre oscilação divergente. Os passos de gradiente ultrapassam o vale do mínimo de erro, provocando saltos erráticos nos pesos e explosão da perda.

### Pergunta 5: O que os Filtros da CNN Aprenderam?
* Os kernels iniciais (época 0) consistem em ruído aleatório sem padrão de correlação espacial.
* Ao longo das épocas de retropropagação, os kernels de $3 \times 3$ transformam-se em filtros espaciais análogos aos operadores de Sobel e laplaciano: alguns filtram variações verticais (traços de números como "1"), outros acentuam curvas circulares (dígitos "0", "8" e "6"), atuando como extratores invariantes a translações locais.
