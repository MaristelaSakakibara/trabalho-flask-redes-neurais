"""Gerador leve e instantâneo de Relatório PDF individual para cada experimento.

Utiliza ReportLab em memória (io.BytesIO) reaproveitando os gráficos já
renderizados em base64 na execução do experimento, gerando um PDF vetorial
compacto sem abrir janelas de impressão do sistema operacional.
"""

import io
import base64
from datetime import datetime

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfgen import canvas


class NumberedCanvasTeste(canvas.Canvas):
    """Canvas com rodapé acadêmico e numeração de página."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_footer(num_pages)
            super().showPage()
        super().save()

    def _draw_footer(self, page_count):
        self.saveState()
        self.setFont('Helvetica', 7.5)
        self.setFillColor(colors.HexColor('#64748b'))
        self.drawString(
            1.4 * cm,
            1.0 * cm,
            "Neural Lab • PEPAPRM — Pré-processamento sem vazamento de dados (RF5)"
        )
        self.drawRightString(
            A4[0] - 1.4 * cm,
            1.0 * cm,
            f"Página {self._pageNumber} de {page_count}"
        )
        self.restoreState()


def _b64_to_rl_image(b64_str, max_width_cm, max_height_cm):
    """Converte string PNG base64 em objeto Image do ReportLab mantendo proporção."""
    if not b64_str:
        return None
    raw = base64.b64decode(b64_str)
    bio = io.BytesIO(raw)
    img = Image(bio)
    iw, ih = float(img.imageWidth), float(img.imageHeight)
    if iw <= 0 or ih <= 0:
        return None
    max_w = max_width_cm * cm
    max_h = max_height_cm * cm
    scale = min(max_w / iw, max_h / ih)
    img.drawWidth = iw * scale
    img.drawHeight = ih * scale
    return img


def gerar_pdf_experimento_bytes(config, resultado):
    """Gera o PDF leve do experimento atual e retorna os bytes prontos para download."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=1.4 * cm,
        rightMargin=1.4 * cm,
        topMargin=1.3 * cm,
        bottomMargin=1.6 * cm,
        title=f"Relatório Neural Lab - {resultado.get('modelo', 'Experimento')}"
    )

    styles = getSampleStyleSheet()
    navy = colors.HexColor('#0f2b48')
    petrol = colors.HexColor('#0284c7')
    slate = colors.HexColor('#334155')
    muted = colors.HexColor('#64748b')
    subtle_bg = colors.HexColor('#f8fafc')
    border_c = colors.HexColor('#cbd5e1')

    s_title = ParagraphStyle(
        'NLTitle', parent=styles['Heading1'],
        fontName='Helvetica-Bold', fontSize=14, textColor=navy, spaceAfter=2
    )
    s_sub = ParagraphStyle(
        'NLSub', parent=styles['Normal'],
        fontName='Helvetica', fontSize=8.5, textColor=muted, spaceAfter=6
    )
    s_sec = ParagraphStyle(
        'NLSec', parent=styles['Heading2'],
        fontName='Helvetica-Bold', fontSize=10, textColor=navy,
        spaceBefore=8, spaceAfter=4
    )
    s_cell = ParagraphStyle(
        'NLCell', parent=styles['Normal'],
        fontName='Helvetica', fontSize=8, textColor=slate, leading=10
    )
    s_cell_bold = ParagraphStyle(
        'NLCellBold', parent=styles['Normal'],
        fontName='Helvetica-Bold', fontSize=8, textColor=navy, leading=10
    )

    story = []
    agora_str = datetime.now().strftime('%d/%m/%Y %H:%M:%S')
    usable_w = A4[0] - 2.8 * cm

    # Cabeçalho
    story.append(Paragraph("NEURAL LAB — RELATÓRIO DE EXPERIMENTO INDIVIDUAL", s_title))
    story.append(Paragraph(
        f"Aprendizado de Máquina (PEPAPRM) • Emissão: {agora_str} • Rastreamento Integral de Parâmetros",
        s_sub
    ))
    story.append(HRFlowable(width="100%", thickness=1.5, color=navy, spaceAfter=8))

    # 1. Ficha Técnica
    story.append(Paragraph("1. Ficha Técnica do Experimento", s_sec))

    modelo_cod = config.get('modelo', '').lower()
    especifico_label = "Configuração"
    especifico_val = "-"
    if modelo_cod == 'perceptron':
        especifico_label = "Fronteira 2D (RF10)"
        nomes_attr = resultado.get('nomes_atributos') or []
        fx = int(config.get('feat_x', 0))
        fy = int(config.get('feat_y', 1))
        if fx < len(nomes_attr) and fy < len(nomes_attr):
            especifico_val = f"{nomes_attr[fx]} (X) × {nomes_attr[fy]} (Y)"
        else:
            especifico_val = f"Atributo {fx} × Atributo {fy}"
    elif modelo_cod == 'mlp':
        especifico_label = "Camadas Ocultas"
        especifico_val = f"[{config.get('camadas_ocultas', '32')}]"
    elif modelo_cod == 'cnn':
        especifico_label = "Convolução (CNN)"
        especifico_val = f"{config.get('num_filtros', 8)} filtros • Kernel {config.get('kernel_size', 3)}×{config.get('kernel_size', 3)}"

    ficha_data = [
        [
            Paragraph("<b>Modelo:</b>", s_cell_bold), Paragraph(str(resultado.get('modelo', '-')), s_cell),
            Paragraph("<b>Ativação:</b>", s_cell_bold), Paragraph(str(config.get('ativacao', '-')).upper(), s_cell),
        ],
        [
            Paragraph("<b>Base de Dados:</b>", s_cell_bold), Paragraph(str(resultado.get('base_resumo', '-')), s_cell),
            Paragraph(f"<b>{especifico_label}:</b>", s_cell_bold), Paragraph(especifico_val, s_cell),
        ],
        [
            Paragraph("<b>Taxa de Aprend. (η):</b>", s_cell_bold), Paragraph(str(config.get('taxa_aprendizado', '-')), s_cell),
            Paragraph("<b>Épocas:</b>", s_cell_bold), Paragraph(str(resultado.get('total_epocas', '-')), s_cell),
        ],
        [
            Paragraph("<b>Tamanho do Lote:</b>", s_cell_bold), Paragraph(str(config.get('batch_size', '-')), s_cell),
            Paragraph("<b>Teste / Semente:</b>", s_cell_bold), Paragraph(f"{config.get('teste_prop', '-')} • Seed {config.get('semente', '-')}", s_cell),
        ],
    ]
    t_ficha = Table(ficha_data, colWidths=[3.3 * cm, 5.8 * cm, 3.3 * cm, usable_w - 12.4 * cm])
    t_ficha.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), subtle_bg),
        ('GRID', (0, 0), (-1, -1), 0.5, border_c),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(t_ficha)

    # 2. Métricas
    story.append(Paragraph("2. Métricas de Desempenho e Generalização (RF7)", s_sec))
    kpi_data = [
        [
            Paragraph("<b>Acurácia de Treinamento</b>", s_cell_bold),
            Paragraph("<b>Acurácia de Teste (Generalização)</b>", s_cell_bold),
            Paragraph("<b>Perda Final (Loss)</b>", s_cell_bold),
        ],
        [
            Paragraph(f"<font size='11' color='#0369a1'><b>{resultado.get('acc_treino', '-')}</b></font>", s_cell),
            Paragraph(f"<font size='11' color='#059669'><b>{resultado.get('acc_teste', '-')}</b></font>", s_cell),
            Paragraph(f"<font size='11' color='#0f2b48'><b>{resultado.get('perda_final', '-')}</b></font>", s_cell),
        ],
    ]
    t_kpi = Table(kpi_data, colWidths=[usable_w / 3.0] * 3)
    t_kpi.setStyle(TableStyle([
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('BACKGROUND', (0, 0), (-1, 0), subtle_bg),
        ('GRID', (0, 0), (-1, -1), 0.6, border_c),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
    ]))
    story.append(t_kpi)

    # 3. Curvas & Matriz de Confusão
    img_loss = _b64_to_rl_image(resultado.get('grafico_perda_acc'), 8.8, 5.8)
    img_cm = _b64_to_rl_image(resultado.get('grafico_cm'), 8.8, 5.8)
    if img_loss or img_cm:
        story.append(Paragraph("3. Curvas de Convergência e Matriz de Confusão (RF7, RF8)", s_sec))
        row_imgs = [[img_loss or Paragraph("-", s_cell), img_cm or Paragraph("-", s_cell)]]
        t_imgs1 = Table(row_imgs, colWidths=[usable_w / 2.0] * 2)
        t_imgs1.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ]))
        story.append(KeepTogether([t_imgs1]))

    # 4. Tabela de Ajuste de Pesos e Bias (RF9)
    tabela_params = resultado.get('tabela_params') or {}
    colunas_pesos = tabela_params.get('colunas_pesos') or []
    linhas = tabela_params.get('linhas') or []
    linha_delta = tabela_params.get('linha_delta')

    if linhas:
        story.append(Paragraph("4. Ajuste de Pesos e Bias por Época (RF9)", s_sec))
        header_row = ["Época", "Bias (b)"] + list(colunas_pesos)
        rows_tbl = [header_row]
        for l in linhas:
            rows_tbl.append([str(l.get('epoca', '')), str(l.get('bias', ''))] + [str(p) for p in l.get('pesos', [])])
        if linha_delta:
            rows_tbl.append(
                [str(linha_delta.get('epoca', 'Δ Total')), str(linha_delta.get('bias', ''))]
                + [str(p) for p in linha_delta.get('pesos', [])]
            )

        n_cols = len(header_row)
        col_w = usable_w / max(n_cols, 1)
        t_pesos = Table(rows_tbl, colWidths=[col_w] * n_cols, repeatRows=1)
        tbl_style = [
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 7.2),
            ('BACKGROUND', (0, 0), (-1, 0), navy),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('GRID', (0, 0), (-1, -1), 0.4, border_c),
            ('TOPPADDING', (0, 0), (-1, -1), 3),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
        ]
        if linha_delta:
            tbl_style.extend([
                ('BACKGROUND', (0, -1), (-1, -1), colors.HexColor('#dcfce7')),
                ('FONTNAME', (0, -1), (-1, -1), 'Helvetica-Bold'),
                ('TEXTCOLOR', (0, -1), (-1, -1), colors.HexColor('#166534')),
            ])
        t_pesos.setStyle(TableStyle(tbl_style))
        story.append(t_pesos)
        story.append(Spacer(1, 0.25 * cm))

    # Gráficos de Pesos e Norma de Frobenius
    img_traj = _b64_to_rl_image(resultado.get('grafico_pesos'), 8.8, 5.6)
    img_norma = _b64_to_rl_image(resultado.get('grafico_norma'), 8.8, 5.6)
    if img_traj or img_norma:
        t_imgs2 = Table([[img_traj or Paragraph("-", s_cell), img_norma or Paragraph("-", s_cell)]], colWidths=[usable_w / 2.0] * 2)
        t_imgs2.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ]))
        story.append(KeepTogether([t_imgs2]))

    # 5. Visualização Espacial Específica
    esp_titulo = None
    esp_img = None
    if resultado.get('grafico_fronteira'):
        esp_titulo = "5. Fronteira de Decisão 2D (Épocas 0, 1, 5 e Final — RF10)"
        esp_img = _b64_to_rl_image(resultado.get('grafico_fronteira'), 17.5, 9.0)
    elif resultado.get('grafico_mapa_mlp'):
        esp_titulo = "5. Mapas de Calor dos Pesos do MLP (Inicial vs Final)"
        esp_img = _b64_to_rl_image(resultado.get('grafico_mapa_mlp'), 17.5, 9.0)
    elif resultado.get('grafico_filtros_cnn'):
        esp_titulo = "5. Filtros Convolucionais da CNN (Antes vs Depois — RF11)"
        esp_img = _b64_to_rl_image(resultado.get('grafico_filtros_cnn'), 17.5, 9.0)

    if esp_img:
        story.append(KeepTogether([
            Paragraph(esp_titulo, s_sec),
            esp_img,
        ]))

    doc.build(story, canvasmaker=NumberedCanvasTeste)
    buffer.seek(0)
    return buffer
