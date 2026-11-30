"""Módulo de modelos de Redes Neurais: Perceptron (NumPy), MLP e CNN.

Atende rigorosamente aos requisitos:
- RF1: Escolha do modelo (Perceptron, MLP, CNN).
- RF3: Funções de ativação adequadas a cada arquitetura.
- RF4: Configuração dos hiperparâmetros (taxa de aprendizado, épocas, batch size, etc.).
- RF9: Rastreamento completo dos pesos e bias (época 0 até a final), evolução por neurônio/filtro
       e norma da variação dos pesos por época e camada.
- RF11: Extração dos filtros (kernels) convolucionais antes e depois do treino na CNN.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# =====================================================================
# 1. PERCEPTRON (IMPLEMENTAÇÃO PRÓPRIA COM NUMPY - SEM SCIKIT-LEARN)
# =====================================================================

class PerceptronNumPy:
    """Perceptron de camada única implementado exclusivamente com NumPy.
    
    Suporta:
    - Classificação binária (1 neurônio) e multiclasse (Um contra todos / One-vs-All).
    - Funções de ativação: 'degrau', 'sigmoide' e 'tanh'.
    - Regra clássica de Hebb/Rosenblatt para degrau e Regra Delta (gradiente) para sigmoide e tanh.
    - Mini-lotes (batch size configurável) ou atualização online (batch_size=1).
    - Registro do histórico completo de parâmetros a cada época (incluindo época 0).
    """

    def __init__(
        self,
        taxa_aprendizado: float = 0.1,
        epocas: int = 50,
        batch_size: int = 16,
        ativacao: str = 'sigmoide',
        semente: int = 42
    ):
        self.taxa_aprendizado = taxa_aprendizado
        self.epocas = epocas
        self.batch_size = batch_size
        self.ativacao = ativacao.lower()
        self.semente = semente

        # Parâmetros aprendidos
        self.W = None       # Matriz de pesos (D, C) ou (D, 1)
        self.b = None       # Vetor de bias (C,) ou (1,)
        self.num_classes = 2
        self.is_multiclass = False

        # Históricos para visualização (RF9)
        self.historico_pesos = []          # [W_0, W_1, ..., W_E]
        self.historico_bias = []           # [b_0, b_1, ..., b_E]
        self.historico_perda = []          # Perda por época
        self.historico_acuracia_treino = []
        self.historico_acuracia_teste = []
        self.norma_variacao_acumulada = [] # ||W_t - W_0||
        self.norma_variacao_passo = []     # ||W_t - W_{t-1}||

    def _ativar(self, z):
        if self.ativacao == 'degrau':
            return np.where(z >= 0.0, 1.0, 0.0)
        elif self.ativacao == 'sigmoide':
            # Evita overflow numérico em exp(-z)
            z_clipped = np.clip(z, -30.0, 30.0)
            return 1.0 / (1.0 + np.exp(-z_clipped))
        elif self.ativacao == 'tanh':
            return np.tanh(z)
        else:
            raise ValueError(f"Ativação desconhecida para Perceptron: {self.ativacao}")

    def _derivada_ativacao(self, y_ativado):
        """Calcula f'(z) a partir de y = f(z) para a regra delta."""
        if self.ativacao == 'sigmoide':
            return y_ativado * (1.0 - y_ativado)
        elif self.ativacao == 'tanh':
            return 1.0 - y_ativado ** 2
        elif self.ativacao == 'degrau':
            return np.ones_like(y_ativado)
        return np.ones_like(y_ativado)

    def fit(self, X, y, X_val=None, y_val=None):
        np.random.seed(self.semente)
        N, D = X.shape
        classes_unicas = np.unique(y)
        self.num_classes = len(classes_unicas)
        self.is_multiclass = self.num_classes > 2

        out_dim = self.num_classes if self.is_multiclass else 1

        # Inicialização com valores pequenos aleatórios reprodutíveis
        limite = 1.0 / np.sqrt(D)
        self.W = np.random.uniform(-limite, limite, size=(D, out_dim)).astype(np.float64)
        self.b = np.zeros(out_dim, dtype=np.float64)

        # Preparação dos alvos codificados
        if self.is_multiclass:
            # One-hot encoding
            T = np.zeros((N, self.num_classes), dtype=np.float64)
            for i, c in enumerate(y):
                T[i, int(c)] = 1.0
            if self.ativacao == 'tanh':
                T = 2.0 * T - 1.0  # Mapeia 0/1 para -1/+1
        else:
            T = y.reshape(-1, 1).astype(np.float64)
            if self.ativacao == 'tanh':
                T = np.where(T == 0.0, -1.0, 1.0)

        # Guarda parâmetros iniciais (Época 0)
        W_0 = self.W.copy()
        b_0 = self.b.copy()
        self.historico_pesos = [W_0]
        self.historico_bias = [b_0]
        self.norma_variacao_acumulada = [0.0]
        self.norma_variacao_passo = [0.0]

        # Métricas na época 0
        perda_0 = self._calcular_perda(X, T)
        acc_tr_0 = self._calcular_acuracia(X, y)
        self.historico_perda.append(perda_0)
        self.historico_acuracia_treino.append(acc_tr_0)
        if X_val is not None and y_val is not None:
            self.historico_acuracia_teste.append(self._calcular_acuracia(X_val, y_val))

        # Laço de épocas
        indices = np.arange(N)
        batch_size = min(self.batch_size, N) if self.batch_size > 0 else N

        for epoca in range(1, self.epocas + 1):
            np.random.shuffle(indices)

            for inicio in range(0, N, batch_size):
                fim = min(inicio + batch_size, N)
                batch_idx = indices[inicio:fim]
                X_b = X[batch_idx]
                T_b = T[batch_idx]

                # Forward
                Z_b = np.dot(X_b, self.W) + self.b
                Y_b = self._ativar(Z_b)

                # Erro
                erro = T_b - Y_b

                if self.ativacao == 'degrau':
                    # Regra de Hebb/Rosenblatt clássica
                    grad_W = np.dot(X_b.T, erro) / len(batch_idx)
                    grad_b = np.mean(erro, axis=0)
                else:
                    # Regra Delta: gradiente do erro quadrático
                    # dE/dz = -(t - y) * f'(z)
                    delta = erro * self._derivada_ativacao(Y_b)
                    grad_W = np.dot(X_b.T, delta) / len(batch_idx)
                    grad_b = np.mean(delta, axis=0)

                # Atualização
                self.W += self.taxa_aprendizado * grad_W
                self.b += self.taxa_aprendizado * grad_b

            # Salva parâmetros ao término da época
            W_atual = self.W.copy()
            b_atual = self.b.copy()
            self.historico_pesos.append(W_atual)
            self.historico_bias.append(b_atual)

            # Normas de variação
            delta_acum = np.linalg.norm(W_atual - W_0)
            delta_passo = np.linalg.norm(W_atual - self.historico_pesos[-2])
            self.norma_variacao_acumulada.append(float(delta_acum))
            self.norma_variacao_passo.append(float(delta_passo))

            # Métricas da época
            perda_ep = self._calcular_perda(X, T)
            acc_tr_ep = self._calcular_acuracia(X, y)
            self.historico_perda.append(perda_ep)
            self.historico_acuracia_treino.append(acc_tr_ep)
            if X_val is not None and y_val is not None:
                self.historico_acuracia_teste.append(self._calcular_acuracia(X_val, y_val))

        return self

    def _calcular_perda(self, X, T):
        Z = np.dot(X, self.W) + self.b
        Y = self._ativar(Z)
        return float(np.mean(0.5 * (T - Y) ** 2))

    def _calcular_acuracia(self, X, y_true):
        y_pred = self.predict(X)
        return float(np.mean(y_pred == y_true))

    def predict_raw(self, X):
        return np.dot(X, self.W) + self.b

    def predict(self, X):
        Z = self.predict_raw(X)
        if self.is_multiclass:
            # Maior ativação/potencial de ativação determina a classe
            return np.argmax(Z, axis=1)
        else:
            if self.ativacao == 'tanh':
                return np.where(Z.flatten() >= 0.0, 1, 0)
            else:
                Y = self._ativar(Z).flatten()
                return np.where(Y >= 0.5, 1, 0)


# =====================================================================
# 2. MLP (PERCEPTRON MULTICAMADAS COM ATIVAÇÕES E PESOS RASTREADOS)
# =====================================================================

class _PyTorchMLPModule(nn.Module):
    def __init__(self, in_features, hidden_dims, num_classes, ativacao_nome):
        super().__init__()
        self.layers = nn.ModuleList()

        if ativacao_nome == 'sigmoide':
            act_cls = nn.Sigmoid
        elif ativacao_nome == 'tanh':
            act_cls = nn.Tanh
        elif ativacao_nome == 'relu':
            act_cls = nn.ReLU
        elif ativacao_nome == 'leaky_relu':
            act_cls = lambda: nn.LeakyReLU(negative_slope=0.1)
        else:
            raise ValueError(f"Ativação inválida para MLP: {ativacao_nome}")

        dims = [in_features] + list(hidden_dims)
        for i in range(len(dims) - 1):
            self.layers.append(nn.Linear(dims[i], dims[i+1]))
            self.layers.append(act_cls())

        self.out_layer = nn.Linear(dims[-1], num_classes)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.out_layer(x)


class MLPModel:
    """Perceptron Multicamadas (MLP) com histórico de pesos/bias por época.
    
    Permite:
    - Camadas ocultas configuráveis (ex.: [64], [32, 16]).
    - Neurônios configuráveis.
    - Ativações: Sigmoide, Tanh, ReLU e Leaky ReLU.
    - Acompanhamento época a época dos pesos e bias de cada camada.
    - Mapas de calor dos pesos iniciais e finais.
    """

    def __init__(
        self,
        camadas_ocultas=(32,),
        taxa_aprendizado: float = 0.05,
        epocas: int = 50,
        batch_size: int = 16,
        ativacao: str = 'relu',
        semente: int = 42
    ):
        self.camadas_ocultas = tuple(camadas_ocultas)
        self.taxa_aprendizado = taxa_aprendizado
        self.epocas = epocas
        self.batch_size = batch_size
        self.ativacao = ativacao.lower()
        self.semente = semente

        self.model = None
        self.num_classes = 2

        # Históricos completos
        self.historico_pesos = []          # [ {camada: matriz_numpy}, ... por época ]
        self.historico_bias = []           # [ {camada: vetor_numpy}, ... por época ]
        self.historico_perda = []
        self.historico_acuracia_treino = []
        self.historico_acuracia_teste = []
        self.norma_variacao_acumulada = []
        self.norma_variacao_passo = []

    def _extrair_parametros(self):
        pesos_dict = {}
        bias_dict = {}
        idx = 0
        for m in self.model.modules():
            if isinstance(m, nn.Linear):
                pesos_dict[f"camada_{idx}"] = m.weight.detach().cpu().numpy().copy()
                bias_dict[f"camada_{idx}"] = m.bias.detach().cpu().numpy().copy()
                idx += 1
        return pesos_dict, bias_dict

    def fit(self, X, y, X_val=None, y_val=None):
        torch.manual_seed(self.semente)
        np.random.seed(self.semente)

        N, D = X.shape
        self.num_classes = len(np.unique(y))

        self.model = _PyTorchMLPModule(
            in_features=D,
            hidden_dims=self.camadas_ocultas,
            num_classes=self.num_classes,
            ativacao_nome=self.ativacao
        )

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(self.model.parameters(), lr=self.taxa_aprendizado)

        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.long)
        dataset = TensorDataset(X_t, y_t)
        loader = DataLoader(dataset, batch_size=min(self.batch_size, N), shuffle=True)

        if X_val is not None:
            X_val_t = torch.tensor(X_val, dtype=torch.float32)
            y_val_t = torch.tensor(y_val, dtype=torch.long)

        # Época 0 (parâmetros iniciais)
        p0, b0 = self._extrair_parametros()
        self.historico_pesos = [p0]
        self.historico_bias = [b0]
        self.norma_variacao_acumulada = [0.0]
        self.norma_variacao_passo = [0.0]

        # Métrica época 0
        self.model.eval()
        with torch.no_grad():
            out_0 = self.model(X_t)
            loss_0 = criterion(out_0, y_t).item()
            acc_0 = (out_0.argmax(dim=1) == y_t).float().mean().item()
            self.historico_perda.append(loss_0)
            self.historico_acuracia_treino.append(acc_0)
            if X_val is not None:
                out_val_0 = self.model(X_val_t)
                acc_val_0 = (out_val_0.argmax(dim=1) == y_val_t).float().mean().item()
                self.historico_acuracia_teste.append(acc_val_0)

        # Treinamento por épocas
        for epoca in range(1, self.epocas + 1):
            self.model.train()
            total_loss = 0.0

            for bx, by in loader:
                optimizer.zero_grad()
                out = self.model(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(bx)

            # Rastreamento de parâmetros
            p_atual, b_atual = self._extrair_parametros()
            self.historico_pesos.append(p_atual)
            self.historico_bias.append(b_atual)

            # Norma da variação na camada 0
            w0 = p0["camada_0"]
            w_curr = p_atual["camada_0"]
            w_prev = self.historico_pesos[-2]["camada_0"]

            delta_acum = np.linalg.norm(w_curr - w0)
            delta_passo = np.linalg.norm(w_curr - w_prev)
            self.norma_variacao_acumulada.append(float(delta_acum))
            self.norma_variacao_passo.append(float(delta_passo))

            # Métricas
            self.model.eval()
            with torch.no_grad():
                out_tr = self.model(X_t)
                acc_tr = (out_tr.argmax(dim=1) == y_t).float().mean().item()
                self.historico_perda.append(total_loss / N)
                self.historico_acuracia_treino.append(acc_tr)

                if X_val is not None:
                    out_val = self.model(X_val_t)
                    acc_val = (out_val.argmax(dim=1) == y_val_t).float().mean().item()
                    self.historico_acuracia_teste.append(acc_val)

        return self

    def predict(self, X):
        self.model.eval()
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32)
            out = self.model(X_t)
            return out.argmax(dim=1).cpu().numpy()


# =====================================================================
# 3. CNN (REDE CONVOLUCIONAL COM VISUALIZAÇÃO DE FILTROS)
# =====================================================================

class _PyTorchCNNModule(nn.Module):
    def __init__(self, in_channels, num_filtros, kernel_size, num_classes, ativacao_nome):
        super().__init__()
        padding = kernel_size // 2

        if ativacao_nome == 'relu':
            act_cls = nn.ReLU
        elif ativacao_nome == 'leaky_relu':
            act_cls = lambda: nn.LeakyReLU(negative_slope=0.1)
        elif ativacao_nome == 'sigmoide':
            act_cls = nn.Sigmoid
        elif ativacao_nome == 'tanh':
            act_cls = nn.Tanh
        else:
            raise ValueError(f"Ativação inválida para CNN: {ativacao_nome}")

        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=num_filtros,
            kernel_size=kernel_size,
            padding=padding
        )
        self.act = act_cls()
        self.pool = nn.MaxPool2d(2, 2)  # 8x8 -> 4x4
        self.fc = nn.Linear(num_filtros * 4 * 4, num_classes)

    def forward(self, x):
        # x: (B, 1, 8, 8)
        x = self.conv(x)
        x = self.act(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class CNNModel:
    """Rede Neural Convolucional funcional para classificação de imagens (Digits 8x8).
    
    Atende:
    - Pelo menos 1 camada convolucional com número de filtros e tamanho de kernel configuráveis.
    - Ativação configurável (ReLU, LeakyReLU, Sigmoid, Tanh).
    - Camada de Pooling e Camada Densa final com Softmax/Cross-Entropy.
    - Visualização dos filtros convolucionais iniciais (época 0) e finais (época E).
    - Histórico da evolução dos parâmetros em todas as épocas.
    """

    def __init__(
        self,
        num_filtros: int = 8,
        kernel_size: int = 3,
        taxa_aprendizado: float = 0.05,
        epocas: int = 15,
        batch_size: int = 32,
        ativacao: str = 'relu',
        semente: int = 42
    ):
        self.num_filtros = num_filtros
        self.kernel_size = kernel_size
        self.taxa_aprendizado = taxa_aprendizado
        self.epocas = epocas
        self.batch_size = batch_size
        self.ativacao = ativacao.lower()
        self.semente = semente

        self.model = None
        self.num_classes = 10

        # Filtros para visualização visual (RF11)
        self.filtros_iniciais = None   # shape (num_filtros, 1, K, K)
        self.filtros_finais = None     # shape (num_filtros, 1, K, K)

        # Históricos completos (RF9)
        self.historico_pesos_conv = [] # [ (num_filtros, 1, K, K) ] por época
        self.historico_bias_conv = []  # [ (num_filtros,) ] por época
        self.historico_perda = []
        self.historico_acuracia_treino = []
        self.historico_acuracia_teste = []
        self.norma_variacao_acumulada = []
        self.norma_variacao_passo = []

    def fit(self, X, y, X_val=None, y_val=None):
        torch.manual_seed(self.semente)
        np.random.seed(self.semente)

        # X tem shape (N, 8, 8) -> expande para (N, 1, 8, 8)
        if len(X.shape) == 3:
            X_expand = np.expand_dims(X, axis=1)
        else:
            X_expand = X

        N = X_expand.shape[0]
        self.num_classes = len(np.unique(y))

        self.model = _PyTorchCNNModule(
            in_channels=1,
            num_filtros=self.num_filtros,
            kernel_size=self.kernel_size,
            num_classes=self.num_classes,
            ativacao_nome=self.ativacao
        )

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(self.model.parameters(), lr=self.taxa_aprendizado, momentum=0.9)

        X_t = torch.tensor(X_expand, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.long)
        dataset = TensorDataset(X_t, y_t)
        loader = DataLoader(dataset, batch_size=min(self.batch_size, N), shuffle=True)

        if X_val is not None:
            if len(X_val.shape) == 3:
                X_val_expand = np.expand_dims(X_val, axis=1)
            else:
                X_val_expand = X_val
            X_val_t = torch.tensor(X_val_expand, dtype=torch.float32)
            y_val_t = torch.tensor(y_val, dtype=torch.long)

        # Época 0 (filtros e pesos iniciais)
        w_conv_0 = self.model.conv.weight.detach().cpu().numpy().copy()
        b_conv_0 = self.model.conv.bias.detach().cpu().numpy().copy()

        self.filtros_iniciais = w_conv_0.copy()
        self.historico_pesos_conv = [w_conv_0]
        self.historico_bias_conv = [b_conv_0]
        self.norma_variacao_acumulada = [0.0]
        self.norma_variacao_passo = [0.0]

        # Métrica época 0
        self.model.eval()
        with torch.no_grad():
            out_0 = self.model(X_t)
            loss_0 = criterion(out_0, y_t).item()
            acc_0 = (out_0.argmax(dim=1) == y_t).float().mean().item()
            self.historico_perda.append(loss_0)
            self.historico_acuracia_treino.append(acc_0)
            if X_val is not None:
                out_val_0 = self.model(X_val_t)
                acc_val_0 = (out_val_0.argmax(dim=1) == y_val_t).float().mean().item()
                self.historico_acuracia_teste.append(acc_val_0)

        # Treino por épocas
        for epoca in range(1, self.epocas + 1):
            self.model.train()
            total_loss = 0.0

            for bx, by in loader:
                optimizer.zero_grad()
                out = self.model(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(bx)

            # Rastreia parâmetros da camada convolucional
            w_conv = self.model.conv.weight.detach().cpu().numpy().copy()
            b_conv = self.model.conv.bias.detach().cpu().numpy().copy()

            self.historico_pesos_conv.append(w_conv)
            self.historico_bias_conv.append(b_conv)

            delta_acum = np.linalg.norm(w_conv - w_conv_0)
            delta_passo = np.linalg.norm(w_conv - self.historico_pesos_conv[-2])
            self.norma_variacao_acumulada.append(float(delta_acum))
            self.norma_variacao_passo.append(float(delta_passo))

            # Métricas da época
            self.model.eval()
            with torch.no_grad():
                out_tr = self.model(X_t)
                acc_tr = (out_tr.argmax(dim=1) == y_t).float().mean().item()
                self.historico_perda.append(total_loss / N)
                self.historico_acuracia_treino.append(acc_tr)

                if X_val is not None:
                    out_val = self.model(X_val_t)
                    acc_val = (out_val.argmax(dim=1) == y_val_t).float().mean().item()
                    self.historico_acuracia_teste.append(acc_val)

        self.filtros_finais = self.historico_pesos_conv[-1].copy()
        return self

    def predict(self, X):
        if len(X.shape) == 3:
            X_expand = np.expand_dims(X, axis=1)
        else:
            X_expand = X
        self.model.eval()
        with torch.no_grad():
            X_t = torch.tensor(X_expand, dtype=torch.float32)
            out = self.model(X_t)
            return out.argmax(dim=1).cpu().numpy()
