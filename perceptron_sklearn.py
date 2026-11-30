"""Mesmo exercício do perceptron.py, mas usando a biblioteca scikit-learn.

Instalação:   pip install scikit-learn pandas

Uso:
    python perceptron_sklearn.py            -> menu
    python perceptron_sklearn.py alunos     -> Perceptron (degrau)
    python perceptron_sklearn.py grupo      -> MLPClassifier sem camada oculta (sigmoide)
    python perceptron_sklearn.py aluguel    -> MLPRegressor sem camada oculta (linear)

hidden_layer_sizes=() significa "sem camadas ocultas": entradas ligadas direto
a UM neurônio de saída, ou seja, o mesmo neurônio único do perceptron.py.
A função de ativação do neurônio de saída é definida pelo tipo de modelo:
    Perceptron      -> degrau
    MLPClassifier   -> logística (sigmoide)
    MLPRegressor    -> identidade (linear)
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, mean_absolute_error, r2_score
from sklearn.linear_model import Perceptron
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

AQUI = os.path.dirname(os.path.abspath(__file__))

DATASETS = {
    "alunos": dict(
        arquivo="alunos.csv", titulo="Aluno: APROVADO ou REPROVADO", ativacao="degrau",
        rotulos={0: "REPROVADO", 1: "APROVADO"},
        modelo=lambda: Perceptron(max_iter=1000, random_state=42),
    ),
    "grupo": dict(
        arquivo="grupo.csv", titulo="Cliente: pertence ao GRUPO PREMIUM?", ativacao="sigmoide",
        rotulos={0: "fora do grupo premium", 1: "GRUPO PREMIUM"},
        modelo=lambda: MLPClassifier(hidden_layer_sizes=(), activation="logistic",
                                     max_iter=2000, random_state=42),
    ),
    "aluguel": dict(
        arquivo="aluguel.csv", titulo="Imóvel: PREÇO DO ALUGUEL (R$)", ativacao="linear",
        rotulos=None,
        modelo=lambda: MLPRegressor(hidden_layer_sizes=(), activation="identity", solver="lbfgs", alpha=0.0,
                                    max_iter=2000, random_state=42),
    ),
}


def pedir_numero(texto):
    while True:
        s = input(texto).strip().replace(",", ".")
        if s == "":
            return None
        try:
            return float(s)
        except ValueError:
            print("  valor inválido, digite um número.")


def executar(chave):
    d = DATASETS[chave]
    caminho = os.path.join(AQUI, d["arquivo"])
    if not os.path.exists(caminho):
        sys.exit(f"{d['arquivo']} não encontrado. Rode antes: python gerar_bases.py")

    df = pd.read_csv(caminho)
    nomes, alvo = list(df.columns[:-1]), df.columns[-1]
    X, y = df[nomes], df[alvo]
    regressao = d["ativacao"] == "linear"

    print("=" * 60)
    print(d["titulo"])
    print(f"arquivo: {d['arquivo']} | {len(df)} registros | ativação: {d['ativacao']}")
    print("=" * 60)

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

    # o scaler normaliza as entradas; para o preço, também normaliza a saída
    modelo = make_pipeline(StandardScaler(), d["modelo"]())
    if regressao:
        ym, ydp = ytr.mean(), ytr.std()
        modelo.fit(Xtr, (ytr - ym) / ydp)
        prever = lambda X_: modelo.predict(X_) * ydp + ym
    else:
        modelo.fit(Xtr, ytr)
        prever = modelo.predict

    print("\nAvaliação:")
    if regressao:
        for nome, X_, y_ in (("treino", Xtr, ytr), ("teste ", Xte, yte)):
            p = prever(X_)
            print(f"  {nome}: erro médio absoluto = {mean_absolute_error(y_, p):,.2f}"
                  f" | R² = {r2_score(y_, p):.4f}")
    else:
        for nome, X_, y_ in (("treino", Xtr, ytr), ("teste ", Xte, yte)):
            print(f"  {nome}: acurácia = {modelo.score(X_, y_):.1%}")
        vn, fp, fn, vp = confusion_matrix(yte, prever(Xte)).ravel()
        print(f"  matriz de confusão (teste): VP={vp} VN={vn} FP={fp} FN={fn}")

    print("\nInforme um novo registro para analisar (ENTER vazio = sair).")
    while True:
        novo = []
        for n in nomes:
            v = pedir_numero(f"  {n} [{X[n].min():g} a {X[n].max():g}]: ")
            if v is None:
                if not novo:
                    print("Até logo!")
                    return
                print("Registro cancelado.")
                novo = None
                break
            if not X[n].min() <= v <= X[n].max():
                print("  (aviso: fora da faixa vista no treino, resultado menos confiável)")
            novo.append(v)
        if novo is None:
            continue
        linha = pd.DataFrame([novo], columns=nomes)
        if regressao:
            print(f"\n  >>> {alvo} estimado: R$ {max(float(prever(linha)[0]), 0):,.2f}\n")
        elif d["ativacao"] == "degrau":
            print(f"\n  >>> {d['rotulos'][int(prever(linha)[0])]}\n")
        else:
            prob = float(modelo.predict_proba(linha)[0][1])
            print(f"\n  >>> {d['rotulos'][int(prob >= 0.5)]} (probabilidade: {prob:.1%})\n")


def main():
    if len(sys.argv) > 1:
        chave = sys.argv[1]
    else:
        chaves = list(DATASETS)
        print("Escolha a base de dados:")
        for i, k in enumerate(chaves, 1):
            print(f"  {i}) {k:8s} - {DATASETS[k]['titulo']}  [ativação {DATASETS[k]['ativacao']}]")
        op = input("Opção: ").strip()
        chave = chaves[int(op) - 1] if op.isdigit() and 1 <= int(op) <= len(chaves) else op
    if chave not in DATASETS:
        sys.exit("Opção inválida. Use: alunos, grupo ou aluguel")
    executar(chave)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nEncerrado.")
