import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score


def linear(z):
    """Função de ativação linear (identidade): a saída é o próprio z."""
    return z


df = pd.read_csv("aluguel.csv")
X, y = df.iloc[:, :-1], df.iloc[:, -1]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

# normaliza as entradas e também o preço (média 0, desvio 1)
esc = StandardScaler().fit(Xtr)
y_media, y_desvio = ytr.mean(), ytr.std()

# neurônio único: sem camadas ocultas, ativação linear (identity)
modelo = MLPRegressor(hidden_layer_sizes=(), activation="identity",
                      solver="lbfgs", alpha=0.0, max_iter=2000, random_state=42)
modelo.fit(esc.transform(Xtr), (ytr - y_media) / y_desvio)

pesos = modelo.coefs_[0][:, 0]
bias = modelo.intercepts_[0][0]


def prever_preco(entradas_normalizadas):
    z = bias + entradas_normalizadas @ pesos       # soma ponderada: b + w·x
    saida = linear(z)                              # função de ativação
    return z, saida * y_desvio + y_media           # volta para reais


# avaliação no conjunto de teste
previsto = [prever_preco(x)[1] for x in esc.transform(Xte)]
print(f"Teste: erro médio absoluto = R$ {mean_absolute_error(yte, previsto):,.2f}"
      f" | R² = {r2_score(yte, previsto):.4f}")

# pesos e bias aprendidos pelo neurônio (entradas normalizadas)
print("\nPesos aprendidos:")
for nome, peso in zip(X.columns, pesos):
    print(f"  {nome:20s} {peso:+.4f}")
print(f"  {'bias':20s} {bias:+.4f}")

# novos imóveis informados pelo usuário (ENTER vazio no tamanho = sair)
while True:
    print("\nInforme os dados do imóvel (ENTER vazio para sair):")
    texto = input("Tamanho em m² : ").strip()
    if texto == "":
        break
    tamanho = float(texto.replace(",", "."))
    quartos = float(input("Quantidade de quartos: ").replace(",", "."))
    distancia = float(input("Distância da praia (km): ").replace(",", "."))

    novo = pd.DataFrame([[tamanho, quartos, distancia]], columns=X.columns)
    z, preco = prever_preco(esc.transform(novo)[0])

    print(f"z (soma ponderada) = {z:+.4f}")
    print(f"linear(z) = {linear(z):+.4f}  (preço normalizado)")
    print(f"Aluguel estimado: R$ {max(preco, 0):,.2f}")
