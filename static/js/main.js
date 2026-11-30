/**
 * NEURAL LAB — Lógica Interativa e Experiência do Usuário
 * Plataforma de Experimentação e Análise de Redes Neurais (Flask)
 */

// Mapeamento rigoroso de funções de ativação por modelo (RF3, Seção 5)
const ATIVACOES_POR_MODELO = {
    perceptron: [
        { valor: 'sigmoide', label: 'Sigmoide (Regra Delta — Derivada Contínua)', padrao: true },
        { valor: 'degrau', label: 'Degrau Bipolar (Regra de Hebb/Rosenblatt Clássica)' },
        { valor: 'tanh', label: 'Tangente Hiperbólica (Regra Delta — [-1, +1])' }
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
    const selModelo = document.getElementById('modelo');
    if (!selModelo) return;

    const modelo = selModelo.value;
    const selectAtivacao = document.getElementById('ativacao');
    const hintAtivacao = document.getElementById('hint-ativacao');
    const secaoPerceptron = document.getElementById('secao-perceptron');
    const secaoMLP = document.getElementById('secao-mlp');
    const secaoCNN = document.getElementById('secao-cnn');
    const selectBase = document.getElementById('base');
    const hintModeloDesc = document.getElementById('hint-modelo-desc');

    // Popula opções de ativação válidas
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

    // Alterna visibilidade dos blocos específicos
    if (modelo === 'perceptron') {
        secaoPerceptron.style.display = 'block';
        secaoMLP.style.display = 'none';
        secaoCNN.style.display = 'none';
        hintAtivacao.textContent = 'Degrau usa atualização discreta (Hebb); Sigmoide e Tanh usam a Regra Delta com derivada.';
        hintModeloDesc.textContent = 'Implementação própria exclusivamente em NumPy (sem scikit-learn).';
    } else if (modelo === 'mlp') {
        secaoPerceptron.style.display = 'none';
        secaoMLP.style.display = 'block';
        secaoCNN.style.display = 'none';
        hintAtivacao.textContent = 'O degrau não é permitido no MLP pois sua derivada nula impede a retropropagação (backprop).';
        hintModeloDesc.textContent = 'Perceptron Multicamadas em PyTorch com topologia e neurônios configuráveis.';
    } else if (modelo === 'cnn') {
        secaoPerceptron.style.display = 'none';
        secaoMLP.style.display = 'none';
        secaoCNN.style.display = 'block';
        hintAtivacao.textContent = 'Conv2D -> Ativação -> Pooling -> Camada Densa Softmax.';
        hintModeloDesc.textContent = 'Rede Convolucional funcional para imagens 2D (Dígitos 8x8) com visualização de filtros.';
        
        // Sugere base de imagens se base tabular estiver selecionada
        if (selectBase.value !== 'digits') {
            selectBase.value = 'digits';
            atualizarInterfaceBase();
        }
    }
}

function atualizarInterfaceBase() {
    const selBase = document.getElementById('base');
    const selModelo = document.getElementById('modelo');
    if (!selBase || !selModelo) return;

    const base = selBase.value;
    const modelo = selModelo.value;
    const grupoUpload = document.getElementById('grupo-upload');

    if (base === 'upload') {
        grupoUpload.style.display = 'block';
    } else {
        grupoUpload.style.display = 'none';
    }

    if (modelo === 'cnn' && base !== 'digits') {
        alert("Aviso Científico: A Rede Convolucional (CNN) requer matrizes bidimensionais (imagens, ex.: Dígitos 8x8). Para dados tabulares unidimensionais, utilize o Perceptron ou o MLP.");
    }

    // Carrega dinamicamente a lista de atributos para os seletores 2D da fronteira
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
    const tabPanes = document.querySelectorAll('.tab-pane');
    tabPanes.forEach(pane => pane.classList.remove('active'));

    const tabLinks = document.querySelectorAll('.nl-tab-link');
    tabLinks.forEach(link => link.classList.remove('active'));

    const targetPane = document.getElementById(idAba);
    if (targetPane) {
        targetPane.classList.add('active');
    }

    if (evt && evt.currentTarget) {
        evt.currentTarget.classList.add('active');
    } else {
        // Encontra o botão correspondente se chamado por outro elemento
        tabLinks.forEach(link => {
            if (link.getAttribute('onclick') && link.getAttribute('onclick').includes(idAba)) {
                link.classList.add('active');
            }
        });
    }

    // Rolagem suave até a área de resultados se estiver abaixo
    const resultsSec = document.getElementById('workbench-results');
    if (resultsSec) {
        resultsSec.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
}

function focarConfig(evt) {
    if (evt) evt.preventDefault();
    const configSec = document.getElementById('workbench-config');
    if (configSec) {
        configSec.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
}

// Animação dos Circular Progress Rings (Gauges)
function animarCircularGauges() {
    const gauges = document.querySelectorAll('.gauge-progress');
    const circunferencia = 2 * Math.PI * 38; // r = 38 -> ~238.76

    gauges.forEach(gauge => {
        const percentStr = gauge.getAttribute('data-percent') || '0';
        const valorNumerico = parseFloat(percentStr.replace('%', '')) || 0;
        const offset = circunferencia * (1 - (valorNumerico / 100));

        // Animação com delay sutil para percepção visual refinada
        setTimeout(() => {
            gauge.style.strokeDashoffset = offset;
        }, 150);
    });
}

// Inicialização e Listeners
document.addEventListener('DOMContentLoaded', () => {
    atualizarInterfaceModelo();
    atualizarInterfaceBase();
    animarCircularGauges();

    const form = document.getElementById('form-treino');
    const btnTreinar = document.getElementById('btn-treinar');
    const overlay = document.getElementById('loading-overlay');
    const btnSpinner = document.getElementById('btn-spinner');
    const btnLabel = document.querySelector('.btn-label');
    const btnIcon = document.querySelector('.btn-icon');

    if (form) {
        form.addEventListener('submit', (e) => {
            const base = document.getElementById('base').value;
            const uploadInput = document.getElementById('arquivo_csv');

            if (base === 'upload' && (!uploadInput.files || uploadInput.files.length === 0)) {
                e.preventDefault();
                alert("Por favor, selecione um arquivo CSV no campo de upload.");
                return;
            }

            // Ativa o estado de carregamento
            if (overlay) overlay.style.display = 'flex';
            if (btnSpinner) btnSpinner.style.display = 'inline-block';
            if (btnIcon) btnIcon.style.display = 'none';
            if (btnLabel) btnLabel.textContent = 'Treinando...';
            btnTreinar.disabled = true;
        });
    }
});
