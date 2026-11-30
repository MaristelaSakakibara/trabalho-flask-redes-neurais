/**
 * Lógica Interativa da Aplicação de Redes Neurais (Flask)
 * Gerencia validações dinâmicas de modelo, ativações, seleção de atributos e carregamento.
 */

// Mapeamento de funções de ativação válidas por modelo (RF3, Seção 5)
const ATIVACOES_POR_MODELO = {
    perceptron: [
        { valor: 'sigmoide', label: 'Sigmoide (Regra Delta - Gradiente)', padrao: true },
        { valor: 'degrau', label: 'Degrau Bipolar/Binário (Regra de Hebb/Rosenblatt Clássica)' },
        { valor: 'tanh', label: 'Tangente Hiperbólica (Regra Delta - [-1, 1])' }
    ],
    mlp: [
        { valor: 'relu', label: 'ReLU (Unidade Linear Retificada)', padrao: true },
        { valor: 'leaky_relu', label: 'Leaky ReLU (Inclinação 0.1)' },
        { valor: 'sigmoide', label: 'Sigmoide (Logística)' },
        { valor: 'tanh', label: 'Tangente Hiperbólica (Tanh)' }
    ],
    cnn: [
        { valor: 'relu', label: 'ReLU (Padrão Convolucional)', padrao: true },
        { valor: 'leaky_relu', label: 'Leaky ReLU' },
        { valor: 'sigmoide', label: 'Sigmoide' },
        { valor: 'tanh', label: 'Tanh' }
    ]
};

function atualizarInterfaceModelo() {
    const modelo = document.getElementById('modelo').value;
    const selectAtivacao = document.getElementById('ativacao');
    const hintAtivacao = document.getElementById('hint-ativacao');
    const secaoPerceptron = document.getElementById('secao-perceptron');
    const secaoMLP = document.getElementById('secao-mlp');
    const secaoCNN = document.getElementById('secao-cnn');
    const selectBase = document.getElementById('base');

    // Atualiza opções do select de ativação
    const opcoes = ATIVACOES_POR_MODELO[modelo] || [];
    selectAtivacao.innerHTML = '';
    
    opcoes.forEach(opt => {
        const optionEl = document.createElement('option');
        optionEl.value = opt.valor;
        optionEl.textContent = opt.label;
        if (opt.valor === CONFIG_INICIAL.ativacao || (opt.padrao && !selectAtivacao.value)) {
            optionEl.selected = true;
        }
        selectAtivacao.appendChild(optionEl);
    });

    // Exibe ou oculta seções específicas de cada modelo
    if (modelo === 'perceptron') {
        secaoPerceptron.style.display = 'block';
        secaoMLP.style.display = 'none';
        secaoCNN.style.display = 'none';
        hintAtivacao.textContent = 'Degrau usa Hebb; Sigmoide e Tanh usam a Regra Delta com derivada.';
    } else if (modelo === 'mlp') {
        secaoPerceptron.style.display = 'none';
        secaoMLP.style.display = 'block';
        secaoCNN.style.display = 'none';
        hintAtivacao.textContent = 'Degrau não é permitido no MLP pois derivada nula impede o gradiente.';
    } else if (modelo === 'cnn') {
        secaoPerceptron.style.display = 'none';
        secaoMLP.style.display = 'none';
        secaoCNN.style.display = 'block';
        hintAtivacao.textContent = 'Camada Conv2D -> Ativação -> Pooling -> Camada Densa Softmax.';
        
        // Se a base não for imagem (digits), sugere ou ajusta para digits
        if (selectBase.value !== 'digits') {
            selectBase.value = 'digits';
            atualizarInterfaceBase();
        }
    }
}

function atualizarInterfaceBase() {
    const base = document.getElementById('base').value;
    const modelo = document.getElementById('modelo').value;
    const grupoUpload = document.getElementById('grupo-upload');

    // Gerencia exibição do campo de upload de arquivo
    if (base === 'upload') {
        grupoUpload.style.display = 'block';
    } else {
        grupoUpload.style.display = 'none';
    }

    // Alerta se usuário tentar usar CNN com base tabular
    if (modelo === 'cnn' && base !== 'digits') {
        alert("Aviso: A rede convolucional (CNN) requer dados com estrutura espacial 2D (imagens, ex.: Dígitos 8x8).");
    }

    // Carrega atributos da base para os seletores de fronteira do Perceptron
    if (base !== 'upload') {
        fetch(`/api/atributos?base=${base}`)
            .then(res => res.json())
            .then(data => {
                if (data.status === 'sucesso') {
                    popularSeletoresAtributos(data.atributos);
                }
            })
            .catch(err => console.error("Erro ao carregar atributos:", err));
    }
}

function popularSeletoresAtributos(atributos) {
    const selX = document.getElementById('feat_x');
    const selY = document.getElementById('feat_y');
    if (!selX || !selY) return;

    const valX = parseInt(selX.value) || 0;
    const valY = parseInt(selY.value) || 1;

    selX.innerHTML = '';
    selY.innerHTML = '';

    atributos.forEach((attr, idx) => {
        const optX = document.createElement('option');
        optX.value = idx;
        optX.textContent = `${idx + 1}. ${attr}`;
        if (idx === valX) optX.selected = true;
        selX.appendChild(optX);

        const optY = document.createElement('option');
        optY.value = idx;
        optY.textContent = `${idx + 1}. ${attr}`;
        if (idx === valY) optY.selected = true;
        selY.appendChild(optY);
    });
}

function trocarAba(evt, idAba) {
    const tabContents = document.querySelectorAll('.tab-content');
    tabContents.forEach(content => content.classList.remove('active'));

    const tabBtns = document.querySelectorAll('.tab-btn');
    tabBtns.forEach(btn => btn.classList.remove('active'));

    const abaAtiva = document.getElementById(idAba);
    if (abaAtiva) {
        abaAtiva.classList.add('active');
    }
    if (evt && evt.currentTarget) {
        evt.currentTarget.classList.add('active');
    }
}

// Intercepta envio do formulário para exibir animação de treino e prevenir envios múltiplos
document.addEventListener('DOMContentLoaded', () => {
    atualizarInterfaceModelo();
    atualizarInterfaceBase();

    const form = document.getElementById('form-treino');
    const btnTreinar = document.getElementById('btn-treinar');
    const overlay = document.getElementById('loading-overlay');
    const btnSpinner = document.getElementById('btn-spinner');
    const btnText = document.querySelector('.btn-text');

    if (form) {
        form.addEventListener('submit', (e) => {
            const base = document.getElementById('base').value;
            const uploadInput = document.getElementById('arquivo_csv');

            if (base === 'upload' && (!uploadInput.files || uploadInput.files.length === 0)) {
                e.preventDefault();
                alert("Por favor, selecione um arquivo CSV para realizar o upload.");
                return;
            }

            // Exibe overlay e estado de carregamento
            if (overlay) overlay.style.display = 'flex';
            if (btnSpinner) btnSpinner.style.display = 'inline-block';
            if (btnText) btnText.textContent = 'Treinando...';
            btnTreinar.disabled = true;
        });
    }
});
