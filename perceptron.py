"""Perceptron / neurônio único para 3 problemas, só com a biblioteca padrão.

Uso:
    python perceptron.py              -> menu interativo
    python perceptron.py alunos       -> aprovado/reprovado   (ativação degrau)
    python perceptron.py grupo        -> pertence ao grupo?   (ativação sigmoide)
    python perceptron.py aluguel      -> preço do aluguel     (ativação linear)
    python perceptron.py arquivo.csv degrau|sigmoide|linear   -> qualquer CSV
                                      (última coluna = saída; demais = entradas)

Depois de treinar, o programa pede os valores de um novo registro e responde.
Digite ENTER vazio na primeira pergunta para sair.

A regra de atualização é a MESMA nos três casos:
        w = w + taxa * (esperado - saida) * x
O que muda é a função de ativação aplicada em  z = b + w1*x1 + w2*x2 + ...
        degrau   -> 0 ou 1          (Perceptron clássico, classificação)
        sigmoide -> probabilidade   (classificação suave)
        linear   -> qualquer número (regressão, ex.: preço)
"""
import csv
import math
import os
import random
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))

DATASETS = {
    "alunos": dict(
        arquivo="alunos.csv", ativacao="degrau",
        titulo="Aluno: APROVADO ou REPROVADO",
        rotulos={0: "REPROVADO", 1: "APROVADO"},
    ),
    "grupo": dict(
        arquivo="grupo.csv", ativacao="sigmoide",
        titulo="Cliente: pertence ao GRUPO PREMIUM?",
        rotulos={0: "fora do grupo premium", 1: "GRUPO PREMIUM"},
    ),
    "aluguel": dict(
        arquivo="aluguel.csv", ativacao="linear",
        titulo="Imóvel: PREÇO DO ALUGUEL (R$)",
        rotulos=None,
    ),
}


# ------------------------------------------------------ funções de ativação
def degrau(z):
    return 1.0 if z >= 0 else 0.0


def sigmoide(z):
    z = max(-60.0, min(60.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def linear(z):
    return z


ATIVACOES = {"degrau": degrau, "sigmoide": sigmoide, "linear": linear}


# ------------------------------------------------------------------ neurônio
class Neuronio:
    def __init__(self, n_entradas, ativacao, taxa):
        self.ativacao = ATIVACOES[ativacao]
        self.nome_ativacao = ativacao
        self.taxa = taxa
        self.w = [random.uniform(-0.1, 0.1) for _ in range(n_entradas)]
        self.b = 0.0

    def prever(self, x):
        z = self.b + sum(wi * xi for wi, xi in zip(self.w, x))
        return self.ativacao(z)

    def treinar(self, X, y, epocas):
        indices = list(range(len(X)))
        passo = max(1, epocas // 10)
        for ep in range(1, epocas + 1):
            random.shuffle(indices)
            erros = 0
            eqm = 0.0
            for i in indices:
                saida = self.prever(X[i])
                erro = y[i] - saida
                if self.nome_ativacao == "degrau":
                    erros += erro != 0
                eqm += erro * erro
                for j in range(len(self.w)):
                    self.w[j] += self.taxa * erro * X[i][j]
                self.b += self.taxa * erro
            eqm /= len(X)
            if self.nome_ativacao == "degrau":
                if ep % passo == 0 or erros == 0:
                    print(f"  época {ep:4d} | erros: {erros}")
                if erros == 0:
                    print("  convergiu (nenhum erro na época).")
                    return
            elif ep % passo == 0 or ep == 1:
                print(f"  época {ep:4d} | erro quadrático médio: {eqm:.5f}")


# --------------------------------------------------------------------- dados
def ler_csv(caminho):
    with open(caminho, newline="", encoding="utf-8-sig") as f:
        primeira = f.readline()
        f.seek(0)
        sep = ";" if primeira.count(";") > primeira.count(",") else ","
        linhas = [l for l in csv.reader(f, delimiter=sep) if l]
    cab = [c.strip() for c in linhas[0]]
    dados = [[float(v.replace(",", ".")) for v in l] for l in linhas[1:]]
    X = [l[:-1] for l in dados]
    y = [l[-1] for l in dados]
    return cab[:-1], cab[-1], X, y


def media_desvio(valores):
    m = sum(valores) / len(valores)
    dp = math.sqrt(sum((v - m) ** 2 for v in valores) / len(valores)) or 1.0
    return m, dp


def pedir_numero(texto):
    while True:
        s = input(texto).strip().replace(",", ".")
        if s == "":
            return None
        try:
            return float(s)
        except ValueError:
            print("  valor inválido, digite um número.")


# ---------------------------------------------------------------- execução
def executar(caminho, ativacao, titulo, rotulos):
    nomes, alvo, X, y = ler_csv(caminho)
    regressao = ativacao == "linear"
    print("=" * 60)
    print(titulo)
    print(f"arquivo: {os.path.basename(caminho)} | {len(X)} registros | ativação: {ativacao}")
    print(f"entradas: {', '.join(nomes)} | saída: {alvo}")
    print("=" * 60)

    # divisão treino/teste (80/20) reprodutível
    random.seed(42)
    idx = list(range(len(X)))
    random.shuffle(idx)
    corte = int(0.8 * len(idx))
    tr, te = idx[:corte], idx[corte:]

    # normalização z-score (calculada só com o treino)
    estat = [media_desvio([X[i][j] for i in tr]) for j in range(len(nomes))]

    def norm(x):
        return [(v - m) / dp for v, (m, dp) in zip(x, estat)]

    Xn = [norm(x) for x in X]
    if regressao:
        ym, ydp = media_desvio([y[i] for i in tr])
        yn = [(v - ym) / ydp for v in y]
    else:
        ym, ydp = 0.0, 1.0
        yn = y

    taxa, epocas = {"degrau": (0.1, 1000), "sigmoide": (0.1, 300), "linear": (0.01, 500)}[ativacao]
    neuronio = Neuronio(len(nomes), ativacao, taxa)
    print(f"\nTreinando com {len(tr)} registros (taxa={taxa}, máx. {epocas} épocas)...")
    neuronio.treinar([Xn[i] for i in tr], [yn[i] for i in tr], epocas)

    def prever_real(xn):
        s = neuronio.prever(xn)
        return s * ydp + ym if regressao else s

    # ------ avaliação
    print("\nPesos aprendidos (entradas normalizadas; maior |peso| = mais influência):")
    for n, w in zip(nomes, neuronio.w):
        print(f"  {n:22s} {w:+.4f}")
    print(f"  {'bias':22s} {neuronio.b:+.4f}")

    print("\nAvaliação:")
    if regressao:
        for nome, conj in (("treino", tr), ("teste ", te)):
            erros = [prever_real(Xn[i]) - y[i] for i in conj]
            mae = sum(abs(e) for e in erros) / len(erros)
            media = sum(y[i] for i in conj) / len(conj)
            ss_res = sum(e * e for e in erros)
            ss_tot = sum((y[i] - media) ** 2 for i in conj)
            print(f"  {nome}: erro médio absoluto = {mae:,.2f} | R² = {1 - ss_res / ss_tot:.4f}")
    else:
        for nome, conj in (("treino", tr), ("teste ", te)):
            certos = sum((prever_real(Xn[i]) >= 0.5) == (y[i] == 1) for i in conj)
            print(f"  {nome}: acurácia = {certos / len(conj):.1%} ({certos}/{len(conj)})")
        vp = sum(prever_real(Xn[i]) >= 0.5 and y[i] == 1 for i in te)
        vn = sum(prever_real(Xn[i]) < 0.5 and y[i] == 0 for i in te)
        fp = sum(prever_real(Xn[i]) >= 0.5 and y[i] == 0 for i in te)
        fn = sum(prever_real(Xn[i]) < 0.5 and y[i] == 1 for i in te)
        print(f"  matriz de confusão (teste): VP={vp} VN={vn} FP={fp} FN={fn}")

    # ------ novos registros
    print("\nInforme um novo registro para analisar (ENTER vazio = sair).")
    faixas = [(min(r[j] for r in X), max(r[j] for r in X)) for j in range(len(nomes))]
    while True:
        novo = []
        for n, (lo, hi) in zip(nomes, faixas):
            v = pedir_numero(f"  {n} [{lo:g} a {hi:g}]: ")
            if v is None:
                if not novo:
                    print("Até logo!")
                    return
                print("Registro cancelado.")
                novo = None
                break
            if not lo <= v <= hi:
                print("  (aviso: fora da faixa vista no treino, resultado menos confiável)")
            novo.append(v)
        if novo is None:
            continue
        saida = prever_real(norm(novo))
        if regressao:
            print(f"\n  >>> {alvo} estimado: R$ {max(saida, 0):,.2f}\n")
        elif ativacao == "degrau":
            print(f"\n  >>> {rotulos[int(saida)]}\n")
        else:
            print(f"\n  >>> {rotulos[int(saida >= 0.5)]} (probabilidade: {saida:.1%})\n")


def menu():
    print("Escolha a base de dados:")
    chaves = list(DATASETS)
    for i, k in enumerate(chaves, 1):
        d = DATASETS[k]
        print(f"  {i}) {k:8s} - {d['titulo']}  [ativação {d['ativacao']}]")
    op = input("Opção: ").strip()
    if op.isdigit() and 1 <= int(op) <= len(chaves):
        return chaves[int(op) - 1]
    return op


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else menu()
    if arg in DATASETS:
        d = DATASETS[arg]
        caminho = os.path.join(AQUI, d["arquivo"])
        if not os.path.exists(caminho):
            sys.exit(f"{d['arquivo']} não encontrado. Rode antes: python gerar_bases.py")
        executar(caminho, d["ativacao"], d["titulo"], d["rotulos"])
    elif arg.lower().endswith(".csv") and os.path.exists(arg):
        ativ = sys.argv[2] if len(sys.argv) > 2 else "degrau"
        if ativ not in ATIVACOES:
            sys.exit("Ativação deve ser: degrau, sigmoide ou linear")
        rot = {0: "classe 0", 1: "classe 1"}
        executar(arg, ativ, f"CSV: {os.path.basename(arg)}", rot)
    else:
        sys.exit("Opção inválida. Use: alunos, grupo, aluguel ou um arquivo .csv")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nEncerrado.")
