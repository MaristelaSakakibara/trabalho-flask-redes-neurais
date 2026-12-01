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

let _atributosInicializados = false;

function atualizarInterfaceBase() {
    const selBase = document.getElementById('base');
    const selModelo = document.getElementById('modelo');
    if (!selBase || !selModelo) return;

    const base = selBase.value;
    const modelo = selModelo.value;

    if (modelo === 'cnn' && base !== 'digits') {
        alert("Aviso Científico: A Rede Convolucional (CNN) requer matrizes bidimensionais (imagens, ex.: Dígitos 8x8). Para dados tabulares unidimensionais, utilize o Perceptron ou o MLP.");
    }

    // Carrega dinamicamente a lista de atributos para os seletores 2D da fronteira
    if (base === 'upload') {
        if (!_atributosInicializados && CONFIG_INICIAL.atributos_iniciais) {
            popularSeletoresAtributos(CONFIG_INICIAL.atributos_iniciais, true);
            _atributosInicializados = true;
        }
        return;
    }

    fetch(`/api/atributos?base=${encodeURIComponent(base)}`)
        .then(res => res.json())
        .then(data => {
            if (data.status === 'sucesso' && Array.isArray(data.atributos)) {
                const usarConfigInicial = !_atributosInicializados && base === CONFIG_INICIAL.base;
                popularSeletoresAtributos(data.atributos, usarConfigInicial);
                _atributosInicializados = true;
            }
        })
        .catch(err => console.error("Erro ao carregar atributos:", err));
}

function popularSeletoresAtributos(atributos, usarConfigInicial = false) {
    const selX = document.getElementById('feat_x');
    const selY = document.getElementById('feat_y');
    if (!selX || !selY || !Array.isArray(atributos) || atributos.length === 0) return;

    const total = atributos.length;
    let valX = usarConfigInicial ? Number(CONFIG_INICIAL.feat_x) : parseInt(selX.value, 10);
    let valY = usarConfigInicial ? Number(CONFIG_INICIAL.feat_y) : parseInt(selY.value, 10);

    if (Number.isNaN(valX) || valX < 0 || valX >= total) valX = 0;
    if (Number.isNaN(valY) || valY < 0 || valY >= total) valY = total > 1 ? 1 : 0;
    if (total > 1 && valX === valY) {
        valY = valX === 0 ? 1 : 0;
    }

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

// Gerenciador central de estado ativo da Barra Lateral (Sidebar) e das Abas
function sincronizarNavegacao(idAbaOuSecao, elementoClicado) {
    // 1. Remove classe 'active' de TODOS os itens de navegação da sidebar
    const todosNavItems = document.querySelectorAll('.app-sidebar .nav-item');
    todosNavItems.forEach(item => item.classList.remove('active'));

    // 2. Aplica 'active' exclusivamente no item correto
    if (elementoClicado && elementoClicado.classList.contains('nav-item')) {
        elementoClicado.classList.add('active');
    } else {
        const mapaNav = {
            'config': 'nav-config',
            'upload': 'nav-upload',
            'imagens': 'nav-imagens',
            'aba-metricas': 'nav-metricas',
            'aba-pesos': 'nav-pesos',
            'aba-especifica': 'nav-especifica',
            'historico': 'nav-historico',
            'guia': 'nav-guia'
        };
        const targetId = mapaNav[idAbaOuSecao];
        if (targetId) {
            const el = document.getElementById(targetId);
            if (el) el.classList.add('active');
        }
    }

    // 3. Se for uma das abas de diagnóstico de resultados, sincroniza as abas internas
    if (idAbaOuSecao && idAbaOuSecao.startsWith('aba-')) {
        const tabPanes = document.querySelectorAll('.tab-pane');
        tabPanes.forEach(pane => pane.classList.remove('active'));

        const tabLinks = document.querySelectorAll('.nl-tab-link');
        tabLinks.forEach(link => link.classList.remove('active'));

        const targetPane = document.getElementById(idAbaOuSecao);
        if (targetPane) {
            targetPane.classList.add('active');
        }

        tabLinks.forEach(link => {
            const oc = link.getAttribute('onclick') || '';
            if (oc.includes(idAbaOuSecao)) {
                link.classList.add('active');
            }
        });
    }
}

function trocarAba(evt, idAba) {
    if (evt) evt.preventDefault();
    sincronizarNavegacao(idAba, evt ? evt.currentTarget : null);

    // Rolagem suave até a área de resultados
    const resultsSec = document.getElementById('workbench-results');
    if (resultsSec) {
        resultsSec.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
}

function focarConfig(evt) {
    if (evt) evt.preventDefault();
    sincronizarNavegacao('config', evt ? evt.currentTarget : null);
    const configSec = document.getElementById('workbench-config');
    if (configSec) {
        configSec.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
}

function abrirAnalisadorImagens(evt) {
    if (evt) evt.preventDefault();
    sincronizarNavegacao('imagens', document.getElementById('nav-imagens'));

    const sec = document.getElementById('workbench-imagens');
    if (sec) {
        sec.style.display = 'block';
        inicializarCanvasDigito();
        sec.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
}

function fecharAnalisadorImagens() {
    const sec = document.getElementById('workbench-imagens');
    if (sec) {
        sec.style.display = 'none';
    }
}

function abrirHistorico(evt) {
    if (evt) evt.preventDefault();
    sincronizarNavegacao('historico', document.getElementById('nav-historico'));

    const histSec = document.getElementById('workbench-historico');
    if (histSec) {
        histSec.style.display = 'block';
        histSec.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
}

function fecharHistorico() {
    const histSec = document.getElementById('workbench-historico');
    if (histSec) {
        histSec.style.display = 'none';
    }
}

function abrirGuia(evt, subAbaId) {
    if (evt) evt.preventDefault();
    sincronizarNavegacao('guia', document.getElementById('nav-guia'));

    const guiaSec = document.getElementById('workbench-guia');
    if (guiaSec) {
        guiaSec.style.display = 'block';
        guiaSec.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    if (subAbaId) {
        trocarSubAbaGuia(null, subAbaId);
    }
}

function trocarSubAbaGuia(evt, idSubAba) {
    if (evt) evt.preventDefault();
    const subPanes = document.querySelectorAll('.guide-subpane');
    subPanes.forEach(pane => pane.classList.remove('active'));

    const subBtns = document.querySelectorAll('.guide-subtab-btn');
    subBtns.forEach(btn => btn.classList.remove('active'));

    const targetPane = document.getElementById(idSubAba);
    if (targetPane) {
        targetPane.classList.add('active');
    }

    if (evt && evt.currentTarget) {
        evt.currentTarget.classList.add('active');
    } else {
        const btn = document.querySelector(`[data-target="${idSubAba}"]`);
        if (btn) btn.classList.add('active');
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

function alternarModoBase(modo) {
    const btnEmbutida = document.getElementById('btn-modo-embutida');
    const btnUpload = document.getElementById('btn-modo-upload');
    const painelEmbutida = document.getElementById('painel-base-embutida');
    const painelUpload = document.getElementById('painel-base-upload');
    const selectBase = document.getElementById('base');

    if (modo === 'upload') {
        if (btnEmbutida) btnEmbutida.classList.remove('active');
        if (btnUpload) btnUpload.classList.add('active');
        if (painelEmbutida) painelEmbutida.style.display = 'none';
        if (painelUpload) painelUpload.style.display = 'block';
        if (selectBase) {
            selectBase.value = 'upload';
            atualizarInterfaceBase();
        }
    } else {
        if (btnUpload) btnUpload.classList.remove('active');
        if (btnEmbutida) btnEmbutida.classList.add('active');
        if (painelUpload) painelUpload.style.display = 'none';
        if (painelEmbutida) painelEmbutida.style.display = 'block';
        if (selectBase && selectBase.value === 'upload') {
            selectBase.value = 'plantas';
            atualizarInterfaceBase();
        }
    }
}

function focarUploadCSV(evt) {
    if (evt) evt.preventDefault();
    sincronizarNavegacao('upload', evt ? evt.currentTarget : null);
    alternarModoBase('upload');
    const bloco = document.getElementById('bloco-base-dados');
    if (bloco) {
        bloco.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
}

function enviarCsvAjax(arquivo) {
    if (!arquivo) return;

    if (!arquivo.name.toLowerCase().endsWith('.csv')) {
        alert("O arquivo selecionado deve possuir formato .CSV.");
        return;
    }

    const formData = new FormData();
    formData.append('arquivo_csv', arquivo);

    const btnChoose = document.querySelector('.btn-choose-file');
    if (btnChoose) btnChoose.textContent = 'Enviando e validando...';

    fetch('/api/upload_csv', {
        method: 'POST',
        body: formData
    })
    .then(res => res.json())
    .then(data => {
        if (btnChoose) btnChoose.textContent = 'Selecionar Arquivo .CSV';

        if (data.status === 'sucesso') {
            // Guarda o caminho retornado pelo servidor
            const hiddenPath = document.getElementById('caminho_csv_carregado');
            if (hiddenPath) hiddenPath.value = data.caminho;

            // Exibe card informativo do CSV
            const infoCard = document.getElementById('csv-info-card');
            if (infoCard) infoCard.style.display = 'block';

            document.getElementById('csv-filename').textContent = data.nome_arquivo;
            document.getElementById('chip-linhas').innerHTML = `<strong>${data.linhas.toLocaleString('pt-BR')}</strong> amostras`;
            document.getElementById('chip-atributos').innerHTML = `<strong>${data.atributos.length}</strong> atributos`;
            document.getElementById('chip-classe').innerHTML = `Classe: <strong>${data.coluna_classe}</strong> (${data.classes.length} classes)`;

            // Popula tabela de preview
            const thead = document.getElementById('csv-preview-thead');
            const tbody = document.getElementById('csv-preview-tbody');
            if (thead && tbody && data.preview_colunas && data.preview_linhas) {
                thead.innerHTML = '<tr>' + data.preview_colunas.map(c => `<th>${c}</th>`).join('') + '</tr>';
                tbody.innerHTML = data.preview_linhas.map(row => 
                    '<tr>' + row.map(v => `<td>${v}</td>`).join('') + '</tr>'
                ).join('');
            }

            // Atualiza os seletores de atributos para a fronteira do Perceptron
            popularSeletoresAtributos(data.atributos);

            // Garante que a base 'upload' fique ativa
            const selectBase = document.getElementById('base');
            if (selectBase) selectBase.value = 'upload';
        } else {
            alert("Erro ao validar CSV: " + data.mensagem);
        }
    })
    .catch(err => {
        if (btnChoose) btnChoose.textContent = 'Selecionar Arquivo .CSV';
        console.error("Erro na requisição:", err);
        alert("Ocorreu uma falha na comunicação ao enviar o arquivo CSV.");
    });
}

function limparCsvCarregado() {
    const input = document.getElementById('arquivo_csv');
    if (input) input.value = '';
    const hiddenPath = document.getElementById('caminho_csv_carregado');
    if (hiddenPath) hiddenPath.value = '';
    const infoCard = document.getElementById('csv-info-card');
    if (infoCard) infoCard.style.display = 'none';
}

function toggleCsvPreview(evt) {
    if (evt) evt.preventDefault();
    const wrap = document.getElementById('csv-preview-table-wrap');
    const txt = document.getElementById('txt-preview-toggle');
    if (!wrap) return;

    if (wrap.style.display === 'none') {
        wrap.style.display = 'block';
        if (txt) txt.textContent = 'Ocultar Amostra';
    } else {
        wrap.style.display = 'none';
        if (txt) txt.textContent = 'Ver Amostra dos Dados';
    }
}

// Configura Drag & Drop na Dropzone
function configurarDragAndDrop() {
    const dropzone = document.getElementById('nl-dropzone');
    if (!dropzone) return;

    ['dragenter', 'dragover'].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.add('drag-over');
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.remove('drag-over');
        }, false);
    });

    dropzone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files && files.length > 0) {
            enviarCsvAjax(files[0]);
        }
    }, false);
}

// Controle da Barra Lateral (Desktop: recolher/expandir | Mobile: drawer)
function toggleSidebar() {
    const layout = document.getElementById('app-layout');
    if (!layout) return;

    if (window.innerWidth <= 768) {
        layout.classList.toggle('sidebar-open');
    } else {
        const collapsed = layout.classList.toggle('sidebar-collapsed');
        try {
            localStorage.setItem('nl-sidebar-collapsed', collapsed ? '1' : '0');
        } catch (e) {}
    }
}

function fecharSidebarMobile() {
    const layout = document.getElementById('app-layout');
    if (layout) {
        layout.classList.remove('sidebar-open');
    }
}

// Inicialização e Listeners
document.addEventListener('DOMContentLoaded', () => {
    atualizarInterfaceModelo();
    atualizarInterfaceBase();
    animarCircularGauges();
    configurarDragAndDrop();

    // Restaura preferência da barra lateral no desktop
    const layout = document.getElementById('app-layout');
    if (layout && window.innerWidth > 768) {
        try {
            if (localStorage.getItem('nl-sidebar-collapsed') === '1') {
                layout.classList.add('sidebar-collapsed');
            }
        } catch (e) {}
    }

    // Fecha o drawer automaticamente ao clicar em qualquer item no mobile
    document.querySelectorAll('.app-sidebar .nav-item').forEach(item => {
        item.addEventListener('click', () => {
            if (window.innerWidth <= 768) {
                fecharSidebarMobile();
            }
        });
    });

    const form = document.getElementById('form-treino');
    if (document.getElementById('sim-img-draw-canvas')) {
        inicializarCanvasDigito('sim-img-draw-canvas', 'sim-img-preview-8x8');
    }
    const btnTreinar = document.getElementById('btn-treinar');
    const overlay = document.getElementById('loading-overlay');
    const btnSpinner = document.getElementById('btn-spinner');
    const btnLabel = document.querySelector('.btn-label');
    const btnIcon = document.querySelector('.btn-icon');

    if (form) {
        form.addEventListener('submit', (e) => {
            const base = document.getElementById('base').value;
            const uploadInput = document.getElementById('arquivo_csv');
            const hiddenCaminho = document.getElementById('caminho_csv_carregado');

            if (base === 'upload') {
                const temArquivoInput = uploadInput.files && uploadInput.files.length > 0;
                const temArquivoCarregado = hiddenCaminho && hiddenCaminho.value.trim() !== '';

                if (!temArquivoInput && !temArquivoCarregado) {
                    e.preventDefault();
                    alert("Por favor, selecione ou arraste um arquivo CSV na zona de upload.");
                    alternarModoBase('upload');
                    return;
                }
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

function gerarRelatorioTestePDF(evt) {
    if (evt) evt.preventDefault();

    const relatorioContainer = document.getElementById('relatorio-teste-print');
    if (!relatorioContainer) {
        alert("Nenhum experimento foi processado ainda nesta sessão. Configure os parâmetros e execute o treinamento primeiro para gerar o relatório individual deste teste.");
        return;
    }

    // Atualiza data e hora da emissão
    const elData = document.getElementById('print-data-emissao');
    if (elData) {
        const agora = new Date();
        elData.textContent = agora.toLocaleDateString('pt-BR') + ' às ' + agora.toLocaleTimeString('pt-BR');
    }

    // Dispara a caixa de diálogo nativa do navegador para salvar em PDF
    window.print();
}

function restaurarAmostraExemplo() {
    document.querySelectorAll('.sim-input-col').forEach(inp => {
        inp.value = inp.getAttribute('data-default') || '0';
    });
}

function zerarCamposAmostra() {
    document.querySelectorAll('.sim-input-col').forEach(inp => {
        inp.value = '0';
    });
}

function preverNovaAmostra() {
    const inputs = document.querySelectorAll('.sim-input-col');
    const box = document.getElementById('simulador-resultado');
    const btn = document.getElementById('btn-prever-amostra');
    if (!inputs.length || !box) return;

    const valores = Array.from(inputs).map(inp => inp.value.trim());
    if (btn) {
        btn.disabled = true;
        btn.textContent = 'Classificando...';
    }

    fetch('/api/prever', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ valores })
    })
    .then(res => res.json())
    .then(data => {
        box.style.display = 'block';
        if (data.status === 'sucesso') {
            box.className = 'sim-result-box sim-result-ok';
            box.innerHTML = `
                <div class="sim-res-main">
                    <span class="sim-res-label">Classe Prevista (${data.modelo}):</span>
                    <span class="sim-res-class">${data.classe_prevista}</span>
                </div>
                <div class="sim-res-sub">
                    Entradas padronizadas aplicadas ao modelo: <code>[${data.valores_padronizados.join(', ')}${data.valores_originais.length > 12 ? ', ...' : ''}]</code>
                </div>
            `;
        } else {
            box.className = 'sim-result-box sim-result-err';
            box.innerHTML = `<strong>Erro:</strong> ${data.mensagem}`;
        }
    })
    .catch(err => {
        box.style.display = 'block';
        box.className = 'sim-result-box sim-result-err';
        box.innerHTML = '<strong>Erro de comunicação:</strong> não foi possível classificar a amostra.';
        console.error(err);
    })
    .finally(() => {
        if (btn) {
            btn.disabled = false;
            btn.textContent = 'Classificar Amostra';
        }
    });
}

// ==========================================================================
// ANALISADOR DE IMAGENS (DESENHO / UPLOAD -> MATRIZ 8x8 -> RECONHECIMENTO)
// ==========================================================================
const _canvasInits = {};
let _desenhando = false;

function inicializarCanvasDigito(canvasId = 'img-draw-canvas', previewId = 'img-preview-8x8') {
    if (_canvasInits[canvasId]) return;
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    const ctx = canvas.getContext('2d');

    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    const getPos = (e) => {
        const rect = canvas.getBoundingClientRect();
        const clientX = e.touches ? e.touches[0].clientX : e.clientX;
        const clientY = e.touches ? e.touches[0].clientY : e.clientY;
        return {
            x: (clientX - rect.left) * (canvas.width / rect.width),
            y: (clientY - rect.top) * (canvas.height / rect.height)
        };
    };

    const iniciar = (e) => {
        e.preventDefault();
        _desenhando = canvasId;
        const p = getPos(e);
        ctx.beginPath();
        ctx.moveTo(p.x, p.y);
    };

    const mover = (e) => {
        if (_desenhando !== canvasId) return;
        e.preventDefault();
        const p = getPos(e);
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 26;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.lineTo(p.x, p.y);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(p.x, p.y);
        atualizarPreview8x8(canvasId, previewId);
    };

    const parar = () => {
        if (_desenhando === canvasId) {
            _desenhando = false;
            ctx.beginPath();
            atualizarPreview8x8(canvasId, previewId);
        }
    };

    canvas.addEventListener('mousedown', iniciar);
    canvas.addEventListener('mousemove', mover);
    window.addEventListener('mouseup', parar);

    canvas.addEventListener('touchstart', iniciar, { passive: false });
    canvas.addEventListener('touchmove', mover, { passive: false });
    window.addEventListener('touchend', parar);

    _canvasInits[canvasId] = true;
    atualizarPreview8x8(canvasId, previewId);
}

function limparCanvasDigito(canvasId = 'img-draw-canvas', previewId = 'img-preview-8x8', fileId = 'img-upload-file', resBoxId = 'img-resultado-box') {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    const fileInput = document.getElementById(fileId);
    if (fileInput) fileInput.value = '';
    atualizarPreview8x8(canvasId, previewId);
    const resBox = document.getElementById(resBoxId);
    if (resBox) {
        resBox.className = 'img-result-placeholder';
        resBox.innerHTML = 'Desenhe um número de <strong>0 a 9</strong> no quadro preto ao lado (ou envie uma imagem) e clique em <strong>Reconhecer Dígito</strong>.';
    }
}

function atualizarPreview8x8(canvasId = 'img-draw-canvas', previewId = 'img-preview-8x8') {
    const src = document.getElementById(canvasId);
    const dst = document.getElementById(previewId);
    if (!src || !dst) return [];

    const w = src.width;
    const h = src.height;
    const ctxSrc = src.getContext('2d');
    const srcData = ctxSrc.getImageData(0, 0, w, h).data;

    // 1. Encontra o bounding box dos traços desenhados
    let minX = w, minY = h, maxX = -1, maxY = -1;
    const lumGrid = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
            const idx = (y * w + x) * 4;
            const lum = (0.299 * srcData[idx] + 0.587 * srcData[idx + 1] + 0.114 * srcData[idx + 2]) / 255.0;
            lumGrid[y * w + x] = lum;
            if (lum > 0.1) {
                if (x < minX) minX = x;
                if (x > maxX) maxX = x;
                if (y < minY) minY = y;
                if (y > maxY) maxY = y;
            }
        }
    }

    const ctxDst = dst.getContext('2d');
    const outImg = ctxDst.createImageData(8, 8);
    const pixels = new Array(64).fill(0);

    if (maxX >= minX && maxY >= minY) {
        // 2. Preenche as 8 linhas verticais (igual ao load_digits) e centraliza na largura
        const bw = maxX - minX + 1;
        const bh = maxY - minY + 1;
        const sideY = bh * 1.0;
        const sideX = Math.max(bw * 1.25, bh * 0.90);
        const cx = (minX + maxX) / 2.0;
        const cy = (minY + maxY) / 2.0;
        const startX = cx - sideX / 2.0;
        const startY = cy - sideY / 2.0;
        const cellX = sideX / 8.0;
        const cellY = sideY / 8.0;

        // 3. Média por blocos 8x8 (box-filter idêntico ao dataset Digits 8x8)
        let maxBlock = 0;
        for (let gy = 0; gy < 8; gy++) {
            for (let gx = 0; gx < 8; gx++) {
                const x0 = Math.max(0, Math.floor(startX + gx * cellX));
                const x1 = Math.min(w, Math.ceil(startX + (gx + 1) * cellX));
                const y0 = Math.max(0, Math.floor(startY + gy * cellY));
                const y1 = Math.min(h, Math.ceil(startY + (gy + 1) * cellY));
                let sum = 0;
                let count = 0;
                for (let py = y0; py < y1; py++) {
                    for (let px = x0; px < x1; px++) {
                        sum += lumGrid[py * w + px];
                        count++;
                    }
                }
                const avg = count > 0 ? sum / count : 0;
                pixels[gy * 8 + gx] = avg;
                if (avg > maxBlock) maxBlock = avg;
            }
        }

        // 4. Normaliza pico para [0, 1] e desenha miniatura 8x8 real
        const norm = maxBlock > 0 ? maxBlock : 1.0;
        for (let i = 0; i < 64; i++) {
            const v = Math.min(1.0, pixels[i] / norm);
            pixels[i] = Number(v.toFixed(4));
            const byte = Math.round(v * 255);
            outImg.data[i * 4] = byte;
            outImg.data[i * 4 + 1] = byte;
            outImg.data[i * 4 + 2] = byte;
            outImg.data[i * 4 + 3] = 255;
        }
    } else {
        for (let i = 0; i < 64; i++) {
            outImg.data[i * 4 + 3] = 255;
        }
    }

    ctxDst.putImageData(outImg, 0, 0);
    return pixels;
}

function carregarImagemNoCanvas(evt, canvasId = 'img-draw-canvas', previewId = 'img-preview-8x8') {
    const file = evt.target.files && evt.target.files[0];
    if (!file) return;
    inicializarCanvasDigito(canvasId, previewId);

    const reader = new FileReader();
    reader.onload = (e) => {
        const img = new Image();
        img.onload = () => {
            const canvas = document.getElementById(canvasId);
            const ctx = canvas.getContext('2d');
            ctx.fillStyle = '#000000';
            ctx.fillRect(0, 0, canvas.width, canvas.height);
            ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

            // Detecta se a imagem enviada tem fundo claro (papel branco) e inverte para traço branco em fundo preto
            const d = ctx.getImageData(0, 0, canvas.width, canvas.height);
            const cantos = [0, (canvas.width - 1) * 4, ((canvas.height - 1) * canvas.width) * 4];
            let somaBorda = 0;
            cantos.forEach(idx => {
                somaBorda += (d.data[idx] + d.data[idx + 1] + d.data[idx + 2]) / 3;
            });
            if ((somaBorda / cantos.length) > 128) {
                for (let i = 0; i < d.data.length; i += 4) {
                    d.data[i] = 255 - d.data[i];
                    d.data[i + 1] = 255 - d.data[i + 1];
                    d.data[i + 2] = 255 - d.data[i + 2];
                }
                ctx.putImageData(d, 0, 0);
            }
            atualizarPreview8x8(canvasId, previewId);
        };
        img.src = e.target.result;
    };
    reader.readAsDataURL(file);
}

function reconhecerDigito(canvasId = 'img-draw-canvas', previewId = 'img-preview-8x8', resBoxId = 'img-resultado-box', btnId = 'btn-reconhecer-digito') {
    const pixels = atualizarPreview8x8(canvasId, previewId);
    const resBox = document.getElementById(resBoxId);
    const btn = document.getElementById(btnId);
    if (!resBox) return;

    const textoOrig = btn ? btn.textContent : 'Reconhecer Dígito';
    if (btn) {
        btn.disabled = true;
        btn.textContent = 'Analisando...';
    }

    fetch('/api/analisar_imagem', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ pixels })
    })
    .then(r => r.json())
    .then(data => {
        if (data.status === 'sucesso') {
            resBox.className = 'img-result-card';
            const barras = (data.top3 || []).map(item => `
                <div class="img-prob-row">
                    <span class="img-prob-digit">Dígito ${item.digito}</span>
                    <div class="img-prob-track"><div class="img-prob-fill" style="width: ${item.prob_pct}%;"></div></div>
                    <span class="img-prob-pct">${item.prob_pct}%</span>
                </div>
            `).join('');
            resBox.innerHTML = `
                <div class="img-res-header">
                    <div>
                        <span class="img-res-kicker">Número Reconhecido</span>
                        <div class="img-res-model">Modelo: ${data.modelo_usado}</div>
                    </div>
                    <div class="img-res-big-digit">${data.digito_previsto}</div>
                </div>
                <div class="img-prob-list">${barras}</div>
            `;
        } else {
            resBox.className = 'sim-result-box sim-result-err';
            resBox.innerHTML = `<strong>Aviso:</strong> ${data.mensagem}`;
        }
    })
    .catch(err => {
        resBox.className = 'sim-result-box sim-result-err';
        resBox.innerHTML = '<strong>Erro:</strong> falha ao comunicar com o servidor.';
        console.error(err);
    })
    .finally(() => {
        if (btn) {
            btn.disabled = false;
            btn.textContent = textoOrig;
        }
    });
}

function limparCanvasIntegrado() {
    limparCanvasDigito('sim-img-draw-canvas', 'sim-img-preview-8x8', 'sim-img-upload-file', 'sim-img-resultado-box');
}

function carregarImagemCanvasIntegrado(evt) {
    carregarImagemNoCanvas(evt, 'sim-img-draw-canvas', 'sim-img-preview-8x8');
}

function reconhecerDigitoIntegrado() {
    reconhecerDigito('sim-img-draw-canvas', 'sim-img-preview-8x8', 'sim-img-resultado-box', 'btn-sim-reconhecer-digito');
}
