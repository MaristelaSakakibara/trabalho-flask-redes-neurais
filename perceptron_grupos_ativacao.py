import math
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix


def sigmoide(z):
    """Função de ativação sigmoide (logística): converte z em probabilidade (0 a 1)."""
    z = max(-60.0, min(60.0, z))
    return 1.0 / (1.0 + math.exp(-z))


df = pd.read_csv("grupo.csv")
X, y = df.iloc[:, :-1], df.iloc[:, -1]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

esc = StandardScaler().fit(Xtr)

# neurônio único: sem camadas ocultas, ativação logística (sigmoide)
modelo = MLPClassifier(hidden_layer_sizes=(), activation="logistic",
                       max_iter=2000, random_state=42)
modelo.fit(esc.transform(Xtr), ytr)

pesos = modelo.coefs_[0][:, 0]
bias = modelo.intercepts_[0][0]


def calcular(entradas_normalizadas):
    z = bias + entradas_normalizadas @ pesos   # soma ponderada: b + w·x
    prob = sigmoide(z)                         # função de ativação
    return z, prob


# avaliação no conjunto de teste
previsto = [int(calcular(x)[1] >= 0.5) for x in esc.transform(Xte)]
acertos = sum(p == r for p, r in zip(previsto, yte))
vn, fp, fn, vp = confusion_matrix(yte, previsto).ravel()
print(f"Acurácia no teste: {acertos / len(yte):.1%}")
print(f"Matriz de confusão (teste): VP={vp} VN={vn} FP={fp} FN={fn}")

# pesos e bias aprendidos pelo neurônio (entradas normalizadas)
print("\nPesos aprendidos:")
for nome, peso in zip(X.columns, pesos):
    print(f"  {nome:15s} {peso:+.4f}")
print(f"  {'bias':15s} {bias:+.4f}")

# novos clientes informados pelo usuário (ENTER vazio na idade = sair)
while True:
    print("\nInforme os dados do cliente (ENTER vazio para sair):")
    texto = input("Idade: ").strip()
    if texto == "":
        break
    idade = float(texto.replace(",", "."))
    gasto = float(input("Gasto mensal (R$): ").replace(",", "."))
    visitas = float(input("Visitas por mês: ").replace(",", "."))

    novo = pd.DataFrame([[idade, gasto, visitas]], columns=X.columns)
    z, prob = calcular(esc.transform(novo)[0])

    print(f"z (soma ponderada) = {z:+.4f}")
    print(f"sigmoide(z) = {prob:.4f}  (probabilidade de ser do grupo)")
    print("Resultado:", "GRUPO PREMIUM" if prob >= 0.5 else "fora do grupo premium")
