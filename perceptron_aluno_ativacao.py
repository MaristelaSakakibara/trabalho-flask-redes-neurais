import pandas as pd
from sklearn.linear_model import Perceptron
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def degrau(z):
    """Função de ativação degrau: 1 se z >= 0, senão 0."""
    return 1 if z >= 0 else 0


df = pd.read_csv("alunos.csv")
X, y = df.iloc[:, :-1], df.iloc[:, -1]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

esc = StandardScaler().fit(Xtr)
modelo = Perceptron().fit(esc.transform(Xtr), ytr)

print("Acurácia no teste:", modelo.score(esc.transform(Xte), yte))

# pesos e bias aprendidos pelo neurônio (entradas normalizadas)
print("\nPesos aprendidos:")
for nome, peso in zip(X.columns, modelo.coef_[0]):
    print(f"  {nome:15s} {peso:+.4f}")
print(f"  {'bias':15s} {modelo.intercept_[0]:+.4f}")

# novos alunos informados pelo usuário (ENTER vazio na Nota 1 = sair)
while True:
    print("\nInforme os dados do novo aluno (ENTER vazio para sair):")
    texto = input("Nota 1 (0 a 10): ").strip()
    if texto == "":
        break
    nota1 = float(texto.replace(",", "."))
    nota2 = float(input("Nota 2 (0 a 10): ").replace(",", "."))
    trabalhos = float(input("Trabalhos (0 a 10): ").replace(",", "."))
    entregas = float(input("Entregas realizadas (% de 0 a 100): ").replace(",", "."))

    novo = pd.DataFrame([[nota1, nota2, trabalhos, entregas]], columns=X.columns)

    z = modelo.decision_function(esc.transform(novo))[0]  # soma ponderada: b + w·x
    saida = degrau(z)                                      # função de ativação

    print(f"z (soma ponderada) = {z:+.4f}")
    print(f"degrau(z) = {saida}")
    print("Resultado:", "APROVADO" if saida == 1 else "REPROVADO")
