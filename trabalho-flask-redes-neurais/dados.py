"""Módulo de carregamento, validação e pré-processamento de bases de dados.

Atende aos requisitos:
- RF2: Bases embutidas (Iris, Breast Cancer, Digits 8x8) e CSV exclusivo/upload.
- RF5: Padronização de atributos tabulares com média e desvio calculados APENAS
       no conjunto de treino (evita data leakage). Imagens escaladas para [0, 1].
- RF12: Validações completas com exceções e mensagens claras.
"""

import os
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, load_breast_cancer, load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

PASTA_BASE = os.path.dirname(os.path.abspath(__file__))


class DadosInvalidosError(Exception):
    """Exceção levantada quando a base ou arquivo CSV não atende aos requisitos."""
    pass


def carregar_base(
    nome_base: str,
    arquivo_upload: str = None,
    teste_prop: float = 0.25,
    semente: int = 42,
    atributos_selecionados: list = None
):
    """Carrega a base especificada, divide em treino/teste e aplica pré-processamento estrito.
    
    Retorna:
        dict contendo:
            X_train, X_test, y_train, y_test: arrays numpy pré-processados.
            X_train_raw, X_test_raw: arrays sem padronização (úteis para plot e inspeção).
            nomes_atributos: lista com o nome de cada feature.
            nomes_classes: lista ou array com rótulos das classes.
            tipo_base: 'tabular' ou 'imagem'.
            num_classes: int.
            shape_original: tupla de shape espacial para imagens, ex. (8, 8).
            scaler: objeto StandardScaler ajustado apenas em X_train (ou None para imagens).
            label_encoder: LabelEncoder usado nas classes.
            resumo: string explicativa da base.
    """
    if teste_prop <= 0 or teste_prop >= 1:
        raise DadosInvalidosError(
            f"Proporção de teste inválida ({teste_prop}). Escolha um valor entre 0.05 e 0.50."
        )

    tipo_base = 'tabular'
    shape_original = None
    scaler = None

    if nome_base == 'iris':
        data = load_iris()
        X = data.data.astype(np.float64)
        y = data.target
        nomes_atributos = list(data.feature_names)
        nomes_classes = [str(c) for c in data.target_names]
        resumo = "Iris Dataset: 150 amostras, 4 atributos contínuos, 3 classes balanceadas."

    elif nome_base == 'breast_cancer':
        data = load_breast_cancer()
        X = data.data.astype(np.float64)
        y = data.target
        nomes_atributos = list(data.feature_names)
        nomes_classes = [str(c) for c in data.target_names]
        resumo = "Breast Cancer Wisconsin: 569 amostras, 30 atributos numéricos, 2 classes (maligno/benigno)."

    elif nome_base == 'digits':
        tipo_base = 'imagem'
        data = load_digits()
        # Shape original de cada imagem: (8, 8)
        X = data.images.astype(np.float64)  # (N, 8, 8)
        y = data.target
        nomes_classes = [str(i) for i in range(10)]
        nomes_atributos = [f"pixel_{r}_{c}" for r in range(8) for c in range(8)]
        shape_original = (8, 8)
        resumo = "Optical Recognition of Handwritten Digits (8x8): 1797 imagens em escala de cinza, 10 classes (0-9)."

    elif nome_base in ['plantas', 'plantas_tratado', 'exclusiva']:
        # Base exclusiva do aluno
        caminho_tratado = os.path.join(PASTA_BASE, 'plantas_tratado.csv')
        caminho_bruto = os.path.join(PASTA_BASE, 'plantas.csv')

        if os.path.exists(caminho_tratado):
            df = pd.read_csv(caminho_tratado)
        elif os.path.exists(caminho_bruto):
            df = _tratar_plantas_bruto(pd.read_csv(caminho_bruto))
        else:
            raise DadosInvalidosError(
                "Arquivo 'plantas_tratado.csv' ou 'plantas.csv' não encontrado no diretório do projeto."
            )

        X, y, nomes_atributos, nomes_classes = _extrair_xy_dataframe(df, "plantas")
        resumo = (
            f"Base Exclusiva de Plantas: {X.shape[0]} amostras, {X.shape[1]} atributos, "
            f"{len(nomes_classes)} classes (ideal_interno: {', '.join(nomes_classes)})."
        )

    elif nome_base == 'upload':
        if not arquivo_upload or not os.path.exists(arquivo_upload):
            raise DadosInvalidosError("Nenhum arquivo CSV foi enviado ou o caminho do arquivo é inválido.")

        try:
            df = pd.read_csv(arquivo_upload)
        except Exception as e:
            raise DadosInvalidosError(f"Falha ao processar o arquivo CSV: {str(e)}")

        X, y, nomes_atributos, nomes_classes = _extrair_xy_dataframe(df, os.path.basename(arquivo_upload))
        resumo = (
            f"Base CSV Enviada ({os.path.basename(arquivo_upload)}): {X.shape[0]} amostras, "
            f"{X.shape[1]} atributos numéricos, {len(nomes_classes)} classes distintas."
        )

    else:
        raise DadosInvalidosError(f"Base de dados desconhecida: '{nome_base}'.")

    # Codificação uniforme dos rótulos para 0, 1, ..., C-1
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    nomes_classes = [str(c) for c in le.classes_]
    num_classes = len(nomes_classes)

    if num_classes < 2:
        raise DadosInvalidosError("A base de dados deve possuir no mínimo duas classes distintas.")

    # Filtragem opcional de atributos escolhidos pelo usuário (bases tabulares)
    if atributos_selecionados is not None and tipo_base != 'imagem':
        indices_validos = []
        for idx in atributos_selecionados:
            if isinstance(idx, int) and 0 <= idx < X.shape[1] and idx not in indices_validos:
                indices_validos.append(idx)
        if not indices_validos:
            raise DadosInvalidosError("Selecione pelo menos 1 atributo válido para avaliar o modelo.")
        X = X[:, indices_validos]
        nomes_atributos = [nomes_atributos[i] for i in indices_validos]

    # Divisão treino e teste com estratificação para manter distribuição
    try:
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X, y_encoded, test_size=teste_prop, random_state=semente, stratify=y_encoded
        )
    except ValueError:
        # Se alguma classe tiver poucas amostras para estratificar
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X, y_encoded, test_size=teste_prop, random_state=semente
        )

    # RF5: Pré-processamento
    if tipo_base == 'imagem':
        # Digits 8x8 tem valores originais no intervalo [0, 16]
        max_val = np.max(X_train_raw)
        fator_escala = max_val if max_val > 1.0 else 1.0
        X_train = (X_train_raw / fator_escala).astype(np.float32)
        X_test = (X_test_raw / fator_escala).astype(np.float32)
    else:
        # Padronização de atributos tabulares: fit EXCLUSIVAMENTE em X_train_raw
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
        X_test = scaler.transform(X_test_raw).astype(np.float32)

    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'X_train_raw': X_train_raw,
        'X_test_raw': X_test_raw,
        'nomes_atributos': nomes_atributos,
        'nomes_classes': nomes_classes,
        'tipo_base': tipo_base,
        'num_classes': num_classes,
        'shape_original': shape_original,
        'scaler': scaler,
        'label_encoder': le,
        'resumo': resumo,
    }


def _extrair_xy_dataframe(df: pd.DataFrame, nome_identificador: str):
    """Valida o DataFrame e separa atributos (todas menos última) e classe (última coluna)."""
    if df.empty:
        raise DadosInvalidosError(f"O arquivo '{nome_identificador}' está vazio.")
    if df.shape[1] < 2:
        raise DadosInvalidosError(
            f"O arquivo '{nome_identificador}' possui apenas {df.shape[1]} coluna(s). "
            "É obrigatório ter pelo menos uma coluna de atributo e a última como classe."
        )
    if df.shape[0] < 10:
        raise DadosInvalidosError(
            f"O arquivo '{nome_identificador}' possui poucas amostras ({df.shape[0]}). Mínimo exigido: 10 amostras."
        )

    coluna_alvo = df.columns[-1]
    y_raw = df[coluna_alvo].values
    df_atributos = df.iloc[:, :-1].copy()

    # Trata colunas categóricas ou texto nos atributos via One-Hot Encoding ou imputação
    colunas_categoricas = df_atributos.select_dtypes(include=['object', 'category']).columns.tolist()
    if colunas_categoricas:
        df_atributos = pd.get_dummies(df_atributos, columns=colunas_categoricas, drop_first=False)

    # Imputa eventuais valores ausentes (NaN) numéricos com a mediana da coluna
    for col in df_atributos.columns:
        if df_atributos[col].isnull().any():
            mediana = df_atributos[col].median()
            df_atributos[col] = df_atributos[col].fillna(mediana)

    # Se ainda houver NaNs no target, remove as linhas correspondentes
    mascara_alvo_valido = ~pd.isnull(y_raw)
    if not np.all(mascara_alvo_valido):
        df_atributos = df_atributos[mascara_alvo_valido]
        y_raw = y_raw[mascara_alvo_valido]

    X = df_atributos.values.astype(np.float64)
    nomes_atributos = list(df_atributos.columns)
    nomes_classes = [str(c) for c in np.unique(y_raw)]

    return X, y_raw, nomes_atributos, nomes_classes


def _tratar_plantas_bruto(df: pd.DataFrame) -> pd.DataFrame:
    """Prepara a base plantas.csv original caso plantas_tratado.csv não exista."""
    df_clean = df.copy()
    if 'tamanho_cm' in df_clean.columns:
        df_clean['tamanho_cm'] = df_clean['tamanho_cm'].fillna(df_clean['tamanho_cm'].median())
    if 'necessidade_luz' in df_clean.columns:
        df_clean['necessidade_luz'] = df_clean['necessidade_luz'].fillna(df_clean['necessidade_luz'].mode()[0])

    col_alvo = df_clean.columns[-1]
    y = df_clean[col_alvo]
    X_df = df_clean.drop(columns=[col_alvo])
    X_encoded = pd.get_dummies(X_df, drop_first=False)
    X_encoded[col_alvo] = y
    return X_encoded


def validar_compatibilidade(modelo: str, tipo_base: str, ativacao: str, epocas: int):
    """Valida se o modelo, base, ativação e épocas são coerentes com as regras do enunciado (RF12)."""
    modelo = modelo.lower()
    ativacao = ativacao.lower()

    if modelo not in ['perceptron', 'mlp', 'cnn']:
        raise DadosInvalidosError(f"Modelo inválido: '{modelo}'. Escolha entre Perceptron, MLP ou CNN.")

    # Restrição CNN: RF12 e Seção 4
    if modelo == 'cnn' and tipo_base != 'imagem':
        raise DadosInvalidosError(
            "Incompatibilidade de modelo: A CNN (Rede Convolucional) foi projetada para processar dados espaciais "
            "bidimensionais (imagens, ex.: Dígitos 8x8). Bases tabulares unidimensionais devem ser treinadas com "
            "Perceptron ou MLP."
        )

    # Restrição Ativações: Seção 5
    if modelo == 'perceptron':
        if ativacao not in ['degrau', 'sigmoide', 'tanh']:
            raise DadosInvalidosError(
                f"Função de ativação '{ativacao}' não permitida para o Perceptron. "
                "Utilize: 'degrau', 'sigmoide' ou 'tanh'."
            )
        if epocas > 200:
            raise DadosInvalidosError("O número máximo de épocas recomendado para o Perceptron é 200.")

    elif modelo == 'mlp':
        if ativacao == 'degrau':
            raise DadosInvalidosError(
                "A função degrau não é diferenciável (sua derivada é nula em quase toda parte), "
                "impedindo a propagação de gradientes no MLP. Utilize: 'sigmoide', 'tanh', 'relu' ou 'leaky_relu'."
            )
        if ativacao not in ['sigmoide', 'tanh', 'relu', 'leaky_relu']:
            raise DadosInvalidosError(
                f"Função de ativação '{ativacao}' inválida para o MLP. "
                "Utilize: 'sigmoide', 'tanh', 'relu' ou 'leaky_relu'."
            )
        if epocas > 200:
            raise DadosInvalidosError("O número máximo de épocas recomendado para o MLP é 200.")

    elif modelo == 'cnn':
        if ativacao == 'degrau':
            raise DadosInvalidosError("A função degrau não pode ser utilizada na CNN por não permitir backpropagation.")
        if ativacao not in ['relu', 'leaky_relu', 'sigmoide', 'tanh']:
            raise DadosInvalidosError(
                f"Função de ativação '{ativacao}' inválida para a CNN. "
                "Utilize: 'relu', 'leaky_relu', 'sigmoide' ou 'tanh'."
            )
        if epocas > 30:
            raise DadosInvalidosError("O número máximo de épocas recomendado para a CNN na requisição web é 30.")

    if epocas < 1:
        raise DadosInvalidosError("O número de épocas deve ser no mínimo 1.")
