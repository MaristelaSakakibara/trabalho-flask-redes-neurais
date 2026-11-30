"""Gera as 3 bases de dados (CSV) usadas no exemplo de Perceptron.

    python gerar_bases.py

Cria na mesma pasta: alunos.csv, grupo.csv, aluguel.csv
(Os dados são sintéticos, gerados com semente fixa, então saem sempre iguais.)
"""
import csv
import os
import random

AQUI = os.path.dirname(os.path.abspath(__file__))
random.seed(42)


def salvar(nome, cabecalho, linhas):
    caminho = os.path.join(AQUI, nome)
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cabecalho)
        w.writerows(linhas)
    print(f"{nome}: {len(linhas)} registros")


def limitar(v, lo, hi):
    return max(lo, min(hi, v))


# ---------------------------------------------------------------- 1) ALUNOS
# aprovado (1) se a pontuação ponderada >= 6; descarta casos colados na
# fronteira para a base ser linearmente separável (Perceptron converge).
def gerar_alunos(n=300):
    linhas = []
    while len(linhas) < n:
        n1 = round(limitar(random.gauss(6, 2.2), 0, 10), 1)
        n2 = round(limitar(random.gauss(6, 2.2), 0, 10), 1)
        trab = round(limitar(random.gauss(6.5, 2.0), 0, 10), 1)
        ent = int(limitar(random.gauss(75, 20), 0, 100))  # % de entregas feitas
        pontos = 0.3 * n1 + 0.3 * n2 + 0.2 * trab + 0.2 * (ent / 10)
        if abs(pontos - 6) < 0.3:
            continue
        linhas.append([n1, n2, trab, ent, 1 if pontos >= 6 else 0])
    salvar("alunos.csv", ["nota1", "nota2", "trabalhos", "entregas_pct", "aprovado"], linhas)


# ----------------------------------------------------------------- 2) GRUPO
# Clientes: separar o grupo "premium" (1) dos demais (0).
def gerar_grupo(n=300):
    linhas = []
    for i in range(n):
        premium = i % 2
        if premium:
            idade = random.gauss(35, 8)
            gasto = random.gauss(900, 200)
            visitas = random.gauss(12, 3)
        else:
            idade = random.gauss(40, 9)
            gasto = random.gauss(400, 150)
            visitas = random.gauss(5, 2.5)
        linhas.append([
            int(limitar(idade, 18, 70)),
            round(limitar(gasto, 30, 2000), 2),
            int(limitar(round(visitas), 0, 30)),
            premium,
        ])
    random.shuffle(linhas)
    salvar("grupo.csv", ["idade", "gasto_mensal", "visitas_mes", "grupo_premium"], linhas)


# --------------------------------------------------------------- 3) ALUGUEL
# Preço do aluguel (R$) em função de tamanho, quartos e distância da praia.
def gerar_aluguel(n=300):
    linhas = []
    for _ in range(n):
        m2 = int(limitar(random.gauss(70, 30), 25, 200))
        quartos = int(limitar(round(m2 / 30 + random.gauss(0, 0.6)), 1, 5))
        dist = round(limitar(random.expovariate(1 / 1.2), 0.05, 8), 2)  # km
        preco = 1000 + 28 * m2 + 350 * quartos - 450 * dist + random.gauss(0, 150)
        linhas.append([m2, quartos, dist, round(max(preco, 500), 2)])
    salvar("aluguel.csv", ["tamanho_m2", "quartos", "distancia_praia_km", "preco_aluguel"], linhas)


if __name__ == "__main__":
    gerar_alunos()
    gerar_grupo()
    gerar_aluguel()
