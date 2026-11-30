import pandas as pd
from sklearn.linear_model import Perceptron
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

df = pd.read_csv("alunos.csv")
X, y = df.iloc[:, :-1], df.iloc[:, -1]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

esc = StandardScaler().fit(Xtr)
modelo = Perceptron().fit(esc.transform(Xtr), ytr)

print("Acurácia no teste:", modelo.score(esc.transform(Xte), yte))

# novo aluno informado pelo usuário
print("\nInforme os dados do novo aluno:")
nota1 = float(input("Nota 1 (0 a 10): ").replace(",", "."))
nota2 = float(input("Nota 2 (0 a 10): ").replace(",", "."))
trabalhos = float(input("Trabalhos (0 a 10): ").replace(",", "."))
entregas = float(input("Entregas realizadas (% de 0 a 100): ").replace(",", "."))

novo = pd.DataFrame([[nota1, nota2, trabalhos, entregas]], columns=X.columns)
resultado = modelo.predict(esc.transform(novo))[0]
print("\nResultado:", "APROVADO" if resultado == 1 else "REPROVADO")
