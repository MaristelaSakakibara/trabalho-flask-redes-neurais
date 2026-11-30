"""
Aprendizado de Maquina - IFSP Presidente Epitacio
Laboratorio - Implementacao de um neuronio artificial e comparacao de funcoes de ativacao
***ARQUIVO DO ALUNO***

NOME: ______________________________  PRONTUARIO: ______________  DATA: __/__/____

INSTRUCOES
  - Preencha os trechos marcados com  # TODO
  - Use SEMPRE random_state=SEMENTE (42) e np.random.default_rng(SEMENTE)
  - Os exercicios usam as funcoes e a classe que voce escrever no exercicio 1:
    confira-as bem antes de seguir
  - Nao use bibliotecas de redes neurais (TensorFlow, PyTorch, MLPClassifier):
    o neuronio deve ser seu, em NumPy. O scikit-learn so aparece no exercicio 6
  - Rode o arquivo ate ele executar sem erro:   python lab_neuronio_exercicios.py
  - Responda as perguntas de interpretacao no bloco RELATORIO, no fim do arquivo
  - Entregue este arquivo executado

VALE 10,0 PONTOS
  codigo 40%  |  relatorio 60%
"""
import itertools
import warnings

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEMENTE = 42
pd.set_option("display.width", 110)


def secao(n, titulo):
    print()
    print("=" * 70)
    print(f"EXERCICIO {n} - {titulo}")
    print("=" * 70)


# ============================================================ EXERCICIO 1 (1,5)
secao(1, "O NEURONIO EM NUMPY")

# TODO 1a: escreva as funcoes degrau, identidade, sigmoide, tanh, relu e
#          leaky_relu (alpha=0.01). Todas devem aceitar escalar OU vetor NumPy.
#          Depois monte o dicionario ATIVACOES = {"degrau": degrau, ...}


def degrau(z):
    return np.where(np.asarray(z, dtype=float) >= 0, 1.0, 0.0)


def identidade(z):
    return np.asarray(z, dtype=float)


def sigmoide(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def tanh(z):
    return np.tanh(np.asarray(z, dtype=float))


def relu(z):
    return np.maximum(0.0, np.asarray(z, dtype=float))


def leaky_relu(z, alpha=0.01):
    z = np.asarray(z, dtype=float)
    return np.where(z > 0, z, alpha * z)


ATIVACOES = {
    "degrau": degrau,
    "identidade": identidade,
    "sigmoide": sigmoide,
    "tanh": tanh,
    "relu": relu,
    "leaky_relu": leaky_relu,
}

# TODO 1b: escreva a classe Neuronio(w, b, ativacao) com os metodos
#            z(X)     -> soma ponderada + vies (X pode ser um vetor (d,) ou
#                        um lote (n, d); use X @ w + b)
#            saida(X) -> a ativacao (buscada em ATIVACOES pelo nome) aplicada a z
#          Confira com x = (3; 1; -2), w = (0,2; -0,5; 0,6), b = 0,1:
#          imprima z e a saida de CADA uma das seis ativacoes


class Neuronio:
    def __init__(self, w, b, ativacao="sigmoide"):
        self.w = np.asarray(w, dtype=float)
        self.b = float(b)
        self.ativacao = ativacao

    def z(self, X):
        return np.asarray(X, dtype=float) @ self.w + self.b

    def saida(self, X):
        return ATIVACOES[self.ativacao](self.z(X))


x_conf = np.array([3.0, 1.0, -2.0])
w_conf = np.array([0.2, -0.5, 0.6])
b_conf = 0.1

z_conf = Neuronio(w_conf, b_conf).z(x_conf)
print(f"z = {z_conf:.4f}")
for nome in ATIVACOES:
    y_conf = Neuronio(w_conf, b_conf, nome).saida(x_conf)
    print(f"  {nome:<11} y = {float(y_conf):+.4f}")

# TODO 1c: com o lote abaixo e a ativacao tanh, calcule as saidas de uma vez
#          (lote inteiro) e por um laco, amostra por amostra. Imprima z, y e
#          o resultado de np.allclose(lote, laco)
lote = np.array([[3, 1, -2], [0, 0, 0], [-1, 2, 1], [4, -3, 0.5]], dtype=float)

n_tanh_1c = Neuronio(w_conf, b_conf, "tanh")
z_lote = n_tanh_1c.z(lote)
y_lote = n_tanh_1c.saida(lote)
y_laco = np.array([n_tanh_1c.saida(amostra) for amostra in lote])

print("\nProcessamento em lote com tanh:")
print("  z (lote inteiro):", z_lote)
print("  y (lote inteiro):", y_lote)
print("  np.allclose(y_lote, y_laco):", np.allclose(y_lote, y_laco))

# TODO 1d: confira sigmoide e tanh com os valores de referencia da apostila de
#          conceitos (use np.allclose com atol=5e-4 e imprima True/False)
zs_ref = np.array([-4, -2, -1, 0, 1, 2, 4], dtype=float)
REF_SIGMOIDE = np.array([0.018, 0.119, 0.269, 0.500, 0.731, 0.881, 0.982])
REF_TANH = np.array([-0.999, -0.964, -0.762, 0.000, 0.762, 0.964, 0.999])

confere_sig = np.allclose(sigmoide(zs_ref), REF_SIGMOIDE, atol=5e-4)
confere_tanh = np.allclose(tanh(zs_ref), REF_TANH, atol=5e-4)
print("\nConferencia com valores de referencia da apostila:")
print("  Sigmoide confere:", confere_sig)
print("  Tanh confere:    ", confere_tanh)


# ============================================================ EXERCICIO 2 (1,5)
secao(2, "COMPARANDO AS ATIVACOES NAS MESMAS ENTRADAS")

# TODO 2a: com zs = np.linspace(-6, 6, 13), monte um DataFrame tab2 (indice z,
#          uma coluna por ativacao) e imprima com 3 casas decimais
zs = np.linspace(-6, 6, 13)
tab2 = pd.DataFrame({nome: ATIVACOES[nome](zs) for nome in ATIVACOES}, index=zs)
tab2.index.name = "z"
print("Tabela 2a - Ativacoes em [-6, 6]:")
print(tab2.round(3).to_string())

# TODO 2b: escreva as derivadas d_sigmoide, d_tanh, d_relu, d_leaky_relu,
#          d_degrau (zero) e d_identidade (um) e monte DERIVADAS = {...}.
#          Confira as quatro primeiras contra a derivada NUMERICA
#          (f(z+h) - f(z-h)) / (2h), h = 1e-5, em z_teste (sem o z = 0, onde a
#          ReLU nao tem derivada). Imprima a maior diferenca de cada uma
z_teste = np.array([-3.0, -1.0, -0.5, 0.5, 1.0, 3.0])


def d_degrau(z):
    return np.zeros_like(np.asarray(z, dtype=float))


def d_identidade(z):
    return np.ones_like(np.asarray(z, dtype=float))


def d_sigmoide(z):
    s = sigmoide(z)
    return s * (1.0 - s)


def d_tanh(z):
    return 1.0 - np.tanh(np.asarray(z, dtype=float)) ** 2


def d_relu(z):
    return np.where(np.asarray(z, dtype=float) > 0, 1.0, 0.0)


def d_leaky_relu(z, alpha=0.01):
    return np.where(np.asarray(z, dtype=float) > 0, 1.0, alpha)


DERIVADAS = {
    "degrau": d_degrau,
    "identidade": d_identidade,
    "sigmoide": d_sigmoide,
    "tanh": d_tanh,
    "relu": d_relu,
    "leaky_relu": d_leaky_relu,
}

h = 1e-5
print("\nConferencia contra derivada numerica (maior diferenca absoluta):")
for nome in ["sigmoide", "tanh", "relu", "leaky_relu"]:
    f = ATIVACOES[nome]
    d_num = (f(z_teste + h) - f(z_teste - h)) / (2 * h)
    d_ana = DERIVADAS[nome](z_teste)
    maior_dif = np.max(np.abs(d_num - d_ana))
    print(f"  {nome:<11}: {maior_dif:.2e}")

# TODO 2c: com fina = np.linspace(-10, 10, 2001), monte uma tabela com, para
#          degrau, sigmoide, tanh, relu e leaky_relu: minimo, maximo e media
#          da saida, derivada maxima e a FRACAO de pontos com derivada < 0,01
#          (fracao "saturada"). Imprima com 3 casas
fina = np.linspace(-10, 10, 2001)
linhas_2c = []
for nome in ["degrau", "sigmoide", "tanh", "relu", "leaky_relu"]:
    y_fina = ATIVACOES[nome](fina)
    dy_fina = DERIVADAS[nome](fina)
    linhas_2c.append({
        "ativacao": nome,
        "minimo": np.min(y_fina),
        "maximo": np.max(y_fina),
        "media": np.mean(y_fina),
        "deriv_max": np.max(dy_fina),
        "frac_saturada": np.mean(dy_fina < 0.01),
    })
tab2c = pd.DataFrame(linhas_2c).set_index("ativacao")
print("\nTabela 2c - Estatisticas e saturacao em [-10, 10]:")
print(tab2c.round(3).to_string())


# ============================================================ EXERCICIO 3 (1,5)
secao(3, "PORTAS LOGICAS, BUSCA EM GRADE E ESCALA DOS PESOS")

# TODO 3a: encontre a mao w e b (neuronio de degrau) para tres portas:
#            NOT   (1 entrada: saida 1 quando a entrada e 0)
#            AND3  (3 entradas: 1 so quando as tres sao 1)
#            MAJ3  (3 entradas: 1 quando pelo menos DUAS sao 1)
#          Para cada uma, percorra itertools.product([0, 1], repeat=n), imprima
#          as saidas e confira com a regra em Python (all(...), sum(...) >= 2)

# NOT: x in {0, 1} -> w*x + b >= 0 se x=0; < 0 se x=1
neu_not = Neuronio(w=[-1.0], b=0.5, ativacao="degrau")
print("Porta NOT:")
for x in itertools.product([0, 1], repeat=1):
    y = int(neu_not.saida(x))
    esperado = int(not x[0])
    print(f"  entrada: {x} -> saida: {y} | esperado: {esperado} | confere: {y == esperado}")

# AND3: 3 entradas, 1 se todas forem 1
neu_and3 = Neuronio(w=[1.0, 1.0, 1.0], b=-2.5, ativacao="degrau")
print("\nPorta AND3:")
for x in itertools.product([0, 1], repeat=3):
    y = int(neu_and3.saida(x))
    esperado = int(all(x))
    print(f"  entrada: {x} -> saida: {y} | esperado: {esperado} | confere: {y == esperado}")

# MAJ3: 3 entradas, 1 se pelo menos 2 forem 1
neu_maj3 = Neuronio(w=[1.0, 1.0, 1.0], b=-1.5, ativacao="degrau")
print("\nPorta MAJ3:")
for x in itertools.product([0, 1], repeat=3):
    y = int(neu_maj3.saida(x))
    esperado = int(sum(x) >= 2)
    print(f"  entrada: {x} -> saida: {y} | esperado: {esperado} | confere: {y == esperado}")

# TODO 3b: com grade = np.arange(-2, 2.01, 0.5), teste TODAS as combinacoes
#          (w1, w2, b) com degrau e conte quantas reproduzem AND, OR, XOR e
#          XNOR nas entradas (0,0), (0,1), (1,0), (1,1). Imprima as contagens
grade = np.arange(-2, 2.01, 0.5)
entradas2 = list(itertools.product([0, 1], repeat=2))

alvos = {
    "AND": [0, 0, 0, 1],
    "OR": [0, 1, 1, 1],
    "XOR": [0, 1, 1, 0],
    "XNOR": [1, 0, 0, 1],
}
contagens = {k: 0 for k in alvos}
for w1, w2, b in itertools.product(grade, grade, grade):
    neu = Neuronio([w1, w2], b, ativacao="degrau")
    s = [int(neu.saida(e)) for e in entradas2]
    for k, v in alvos.items():
        if s == v:
            contagens[k] += 1

print(f"\nBusca em grade (total de combinacoes testadas: {len(grade)**3}):")
for k, v in contagens.items():
    print(f"  {k:<5}: {v:>3} solucoes")

# TODO 3c: porta AND com w = (1; 1), b = -1,5 e ativacao SIGMOIDE. Imprima as
#          quatro saidas com os pesos e o vies multiplicados por k = 1 e por
#          k = 10 (4 casas decimais)
w_and = np.array([1.0, 1.0])
b_and = -1.5
print("\nPorta AND com sigmoide e escala dos pesos:")
for k in [1, 10]:
    neu_k = Neuronio(k * w_and, k * b_and, ativacao="sigmoide")
    saidas_k = [neu_k.saida(e) for e in entradas2]
    formatado = [f"{float(s):.4f}" for s in saidas_k]
    print(f"  k = {k:2d}: {formatado}")


# ============================================================ EXERCICIO 4 (1,5)
secao(4, "DUAS CAMADAS: XOR E O COLAPSO SEM NAO LINEARIDADE")


def camada(X, W, b, ativacao):
    """Camada densa: W tem formato (neuronios, entradas); b, (neuronios,)."""
    return ATIVACOES[ativacao](np.asarray(X, dtype=float) @ W.T + b)


E = np.array(entradas2, dtype=float)

# TODO 4a: monte uma rede de duas camadas com degrau que calcule o XOR:
#          oculta com 2 neuronios (um OR e um NAND), saida com 1 neuronio (AND
#          das duas saidas ocultas). Defina W1, b1, W2, b2, imprima a saida da
#          camada oculta e a saida final para as quatro entradas

# Oculta: neuronio 1 = OR (w=[1, 1], b=-0.5); neuronio 2 = NAND (w=[-1, -1], b=1.5)
W1 = np.array([[1.0, 1.0], [-1.0, -1.0]])
b1 = np.array([-0.5, 1.5])
# Saida: neuronio = AND (w=[1, 1], b=-1.5)
W2 = np.array([[1.0, 1.0]])
b2 = np.array([-1.5])

H_4a = camada(E, W1, b1, "degrau")
Y_4a = camada(H_4a, W2, b2, "degrau")

print("4a - XOR com degrau (duas camadas):")
print("  Entradas:           ", E.astype(int).tolist())
print("  Oculta (OR, NAND):  ", H_4a.astype(int).tolist())
print("  Saida final (XOR):  ", Y_4a.ravel().astype(int).tolist())

# TODO 4b: repita o calculo trocando TODAS as ativacoes por "identidade".
#          Imprima as quatro saidas, a rede colapsada W' = W2 @ W1 e
#          b' = W2 @ b1 + b2, e confira com np.allclose que E @ W'.T + b'
#          reproduz as saidas das duas camadas

H_id = camada(E, W1, b1, "identidade")
Y_id = camada(H_id, W2, b2, "identidade")

W_col = W2 @ W1
b_col = W2 @ b1 + b2
Y_col = E @ W_col.T + b_col

print("\n4b - Colapso com identidade nas duas camadas:")
print("  Saidas com identidade: ", Y_id.ravel().tolist())
print("  W' colapsado (W2 @ W1):", W_col.tolist())
print("  b' colapsado (W2@b1+b2):", b_col.tolist())
print("  np.allclose(Y_id, Y_col):", np.allclose(Y_id, Y_col))

# TODO 4c: agora com ReLU na camada oculta e identidade na saida, resolva o XOR
#          com W1 = [[1, 1], [1, 1]], b1 = [0, -1] e escolha W2 (formato (1, 2))
#          e b2 para que a saida seja [0, 1, 1, 0]. Imprima a camada oculta e
#          a saida

W1_relu = np.array([[1.0, 1.0], [1.0, 1.0]])
b1_relu = np.array([0.0, -1.0])
# Com H = [[0, 0], [1, 0], [1, 0], [2, 1]], escolhemos W2=[[1, -2]] e b2=[0]
W2_relu = np.array([[1.0, -2.0]])
b2_relu = np.array([0.0])

H_relu = camada(E, W1_relu, b1_relu, "relu")
Y_relu = camada(H_relu, W2_relu, b2_relu, "identidade")

print("\n4c - XOR com ReLU na camada oculta e identidade na saida:")
print("  Camada oculta (H):     ", H_relu.tolist())
print("  Saida final (Y):       ", Y_relu.ravel().tolist())


# ============================================================ EXERCICIO 5 (1,5)
secao(5, "SATURACAO, GRADIENTE E RELU MORTA")

# TODO 5a: escreva cadeia(x0, w, L, ativacao): L camadas de UM neuronio cada,
#          a_l = phi(w * a_(l-1)) (sem vies), e devolva (a_L, d a_L / d x0),
#          em que a derivada e o produto de w * phi'(z_l) em todas as camadas
#          (use DERIVADAS do exercicio 2)


def cadeia(x0, w, L, ativacao):
    a = float(x0)
    grad = 1.0
    for _ in range(L):
        z = w * a
        grad *= w * float(DERIVADAS[ativacao](z))
        a = float(ATIVACOES[ativacao](z))
    return a, float(grad)


# TODO 5b: com x0 = 0,5, imprima |d a_L / d x0| para L em [1, 5, 10, 20, 50] e
#          para sigmoide, tanh, relu e leaky_relu, duas vezes: com w = 1,0 e
#          com w = 3,0 (use  df.to_string(float_format=lambda v: f"{v:.3g}"))

Ls = [1, 5, 10, 20, 50]
ativs_5b = ["sigmoide", "tanh", "relu", "leaky_relu"]
for w_val in [1.0, 3.0]:
    linhas_5b = []
    for L in Ls:
        linha = {"L": L}
        for ativ in ativs_5b:
            _, grad = cadeia(0.5, w_val, L, ativ)
            linha[ativ] = abs(grad)
        linhas_5b.append(linha)
    df_5b = pd.DataFrame(linhas_5b).set_index("L")
    print(f"\nGradiente |da_L / dx0| atraves de L camadas com w = {w_val:g}:")
    print(df_5b.to_string(float_format=lambda v: f"{v:.3g}"))

# TODO 5c: gere Xu = rng.random((1000, 2)) com rng = np.random.default_rng(SEMENTE).
#          Para o neuronio w = (1; 1) e b em [0, -0,5, -1, -1,5, -2, -3], imprima
#          a fracao de entradas com z > 0 (neuronio ATIVO da ReLU), o gradiente
#          medio da ReLU e o gradiente medio da Leaky ReLU (3 casas)

rng = np.random.default_rng(SEMENTE)
Xu = rng.random((1000, 2))
w_5c = np.array([1.0, 1.0])
bs_5c = [0.0, -0.5, -1.0, -1.5, -2.0, -3.0]

linhas_5c = []
for b_val in bs_5c:
    z_5c = Xu @ w_5c + b_val
    frac_ativo = np.mean(z_5c > 0)
    grad_relu = np.mean(DERIVADAS["relu"](z_5c))
    grad_leaky = np.mean(DERIVADAS["leaky_relu"](z_5c))
    linhas_5c.append({
        "b": b_val,
        "frac_ativo": frac_ativo,
        "grad_medio_relu": grad_relu,
        "grad_medio_leaky": grad_leaky,
    })
df_5c = pd.DataFrame(linhas_5c).set_index("b")
print("\nItem 5c - Fracao ativa e gradiente medio por vies b:")
print(df_5c.round(3).to_string())


# ============================================================ EXERCICIO 6 (1,5)
secao(6, "O NEURONIO NA IRIS: REGRESSAO LOGISTICA E LINEAR")
iris = load_iris()
mascara = iris.target > 0                       # versicolor (0) x virginica (1)
Xi = StandardScaler().fit_transform(iris.data[mascara][:, [2, 3]])   # comprimento e largura da petala
yi = iris.target[mascara] - 1

# TODO 6a: ajuste LogisticRegression(random_state=SEMENTE) em (Xi, yi). Monte um
#          Neuronio com ativacao "sigmoide", w = lr.coef_[0] e b = lr.intercept_[0].
#          Imprima w, b e a MAIOR diferenca absoluta entre a saida do seu
#          neuronio e lr.predict_proba(Xi)[:, 1]

lr = LogisticRegression(random_state=SEMENTE)
lr.fit(Xi, yi)
n_log = Neuronio(w=lr.coef_[0], b=lr.intercept_[0], ativacao="sigmoide")
prob_neu = n_log.saida(Xi)
prob_sk = lr.predict_proba(Xi)[:, 1]
max_dif_log = np.max(np.abs(prob_neu - prob_sk))

print(f"Pesos w (LogisticRegression):    {n_log.w}")
print(f"Vies b (LogisticRegression):     {n_log.b:.4f}")
print(f"Maior diferenca absoluta (neuronio vs lr.predict_proba): {max_dif_log:.2e}")

# TODO 6b: com esses MESMOS w e b, classifique com tres neuronios: sigmoide
#          (classe 1 se y >= 0,5), degrau (y == 1) e tanh (classe 1 se y >= 0).
#          Imprima a acuracia de cada um e em quantas amostras discordam da
#          sigmoide

pred_sig = (prob_neu >= 0.5).astype(int)
n_deg = Neuronio(w=lr.coef_[0], b=lr.intercept_[0], ativacao="degrau")
pred_deg = (n_deg.saida(Xi) == 1.0).astype(int)
n_tanh = Neuronio(w=lr.coef_[0], b=lr.intercept_[0], ativacao="tanh")
pred_tanh = (n_tanh.saida(Xi) >= 0.0).astype(int)

acc_sig = np.mean(pred_sig == yi)
acc_deg = np.mean(pred_deg == yi)
acc_tanh = np.mean(pred_tanh == yi)

disc_deg = np.sum(pred_deg != pred_sig)
disc_tanh = np.sum(pred_tanh != pred_sig)

print(f"\nAcuracia Sigmoide: {acc_sig:.4f}")
print(f"Acuracia Degrau:   {acc_deg:.4f} (discordancias com sigmoide: {disc_deg})")
print(f"Acuracia Tanh:     {acc_tanh:.4f} (discordancias com sigmoide: {disc_tanh})")

# TODO 6c: ajuste LinearRegression() em (Xi, yi) e monte um neuronio de ativacao
#          "identidade" com esses coeficientes. Imprima a acuracia (classe 1 se
#          y >= 0,5), quantas saidas ficam FORA de [0, 1] (e o minimo e o
#          maximo) e quantas saidas da sigmoide ficam fora de [0, 1]

lin = LinearRegression()
lin.fit(Xi, yi)
n_lin = Neuronio(w=lin.coef_, b=lin.intercept_, ativacao="identidade")
saida_lin = n_lin.saida(Xi)
pred_lin = (saida_lin >= 0.5).astype(int)
acc_lin = np.mean(pred_lin == yi)

fora_lin = np.sum((saida_lin < 0.0) | (saida_lin > 1.0))
min_lin = np.min(saida_lin)
max_lin = np.max(saida_lin)

fora_sig = np.sum((prob_neu < 0.0) | (prob_neu > 1.0))

print(f"\nAcuracia LinearRegression (identidade): {acc_lin:.4f}")
print(f"Saidas lineares fora de [0, 1]: {fora_lin} (minimo: {min_lin:.4f}, maximo: {max_lin:.4f})")
print(f"Saidas sigmoide fora de [0, 1]: {fora_sig}")


# ============================================================ EXERCICIO 7 (1,0)
secao(7, "SOFTMAX: ESTABILIDADE E TEMPERATURA")

# TODO 7a: escreva softmax_ingenua(z) = exp(z) / soma e softmax(z, T=1.0), que
#          divide z por T e subtrai o maximo antes do exp. Teste as duas em
#          z = (1000, 1001, 1002) (envolva a ingenua em np.errstate(all="ignore"))
#          e a estavel tambem em (1, 2, 3)


def softmax_ingenua(z):
    e = np.exp(np.asarray(z, dtype=float))
    return e / np.sum(e)


def softmax(z, T=1.0):
    z = np.asarray(z, dtype=float) / T
    e = np.exp(z - np.max(z))
    return e / np.sum(e)


z_grande = np.array([1000.0, 1001.0, 1002.0])
with np.errstate(all="ignore"):
    p_ing = softmax_ingenua(z_grande)
p_est = softmax(z_grande, T=1.0)
p_123 = softmax(np.array([1.0, 2.0, 3.0]), T=1.0)

print("7a - Softmax:")
print(f"  Ingenua em (1000, 1001, 1002): {p_ing}")
print(f"  Estavel em (1000, 1001, 1002): {np.round(p_est, 4).tolist()}")
print(f"  Estavel em (1, 2, 3):          {np.round(p_123, 4).tolist()}")

# TODO 7b: com z0 = (3; 1; 0) e T em [0,5, 1, 2, 10], imprima as probabilidades,
#          a soma e a entropia -sum(p * ln(p)). Imprima tambem ln(3)
z0 = np.array([3.0, 1.0, 0.0])

print("\n7b - Softmax com diferentes temperaturas e entropia:")
for T in [0.5, 1.0, 2.0, 10.0]:
    p = softmax(z0, T=T)
    soma = np.sum(p)
    entropia = -np.sum(p * np.log(p))
    print(f"  T = {T:<4}: p = {np.round(p, 4).tolist()} | soma = {soma:.4f} | entropia = {entropia:.4f}")
print(f"  ln(3) = {np.log(3.0):.4f}")

# TODO 7c: confira numericamente que softmax((2; 0,5))[0] e igual a
#          sigmoide(2 - 0,5)

p_soft = softmax(np.array([2.0, 0.5]))[0]
p_sig = sigmoide(2.0 - 0.5)

print("\n7c - Conferencia softmax vs sigmoide:")
print(f"  softmax([2, 0.5])[0] = {float(p_soft):.6f}")
print(f"  sigmoide(2 - 0.5)    = {float(p_sig):.6f}")
print(f"  Iguais (np.isclose):  {np.isclose(p_soft, p_sig)}")


# ============================================================ RELATORIO
"""
=======================================================================
RELATORIO  (vale 60% da nota desta sessao)
=======================================================================
=======================================================================
"""

print("""
=======================================================================
Arquivo executado. Confira se todos os TODO foram preenchidos e se o
bloco RELATORIO esta respondido antes de entregar.
=======================================================================""")
