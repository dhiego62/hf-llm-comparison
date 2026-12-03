"""Gera a apresentação de 3 slides (.pptx) e exporta para PDF.

Uso:  python tools/make_slides.py

Lê results/resumo.json e os gráficos em results/, produzidos pelo notebook.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

RAIZ = Path(__file__).resolve().parents[1]
RES = RAIZ / "results"
PPTX = RAIZ / "slides.pptx"
PDF = RAIZ / "slides.pdf"

NAVY = RGBColor(0x0E, 0x1B, 0x2D)
AZUL = RGBColor(0x2F, 0x6F, 0xDB)
LARANJA = RGBColor(0xE8, 0x83, 0x3A)
GRAFITE = RGBColor(0x4A, 0x55, 0x68)
CLARO = RGBColor(0xF2, 0xF5, 0xFA)
BRANCO = RGBColor(0xFF, 0xFF, 0xFF)
BORDA = RGBColor(0xD8, 0xDF, 0xEA)

FONTE = "Segoe UI"
MONO = "Consolas"

L = Inches(0.85)
TOPO = Inches(1.05)
LARG = Inches(11.65)


def _paragrafos(partes):
    """Normaliza str | (txt, estilo) | list[(txt, estilo)] em parágrafos de runs."""
    if isinstance(partes, (str, tuple)):
        partes = [partes]
    resultado = []
    for item in partes:
        if isinstance(item, tuple):
            runs = [item]
        elif isinstance(item, str):
            runs = [(item, {})]
        else:
            runs = item
        atual = []
        for trecho, estilo in runs:
            for i, pedaco in enumerate(str(trecho).split("\n")):
                if i > 0:
                    resultado.append(atual)
                    atual = []
                if pedaco:
                    atual.append((pedaco, estilo))
        resultado.append(atual)
    return resultado


def texto(slide, esquerda, topo, largura, altura, partes, *, size=15, cor=GRAFITE,
          negrito=False, fonte=FONTE, alinhamento=PP_ALIGN.LEFT, espaco=1.0,
          ancora=MSO_ANCHOR.TOP, espaco_antes=0):
    caixa = slide.shapes.add_textbox(esquerda, topo, largura, altura)
    tf = caixa.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = ancora
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0

    for i, runs in enumerate(_paragrafos(partes)):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = alinhamento
        p.line_spacing = espaco
        if espaco_antes:
            p.space_before = Pt(espaco_antes)
        for trecho, estilo in runs:
            r = p.add_run()
            r.text = trecho
            r.font.name = estilo.get("fonte", fonte)
            r.font.size = Pt(estilo.get("size", size))
            r.font.bold = estilo.get("negrito", negrito)
            r.font.color.rgb = estilo.get("cor", cor)
    return caixa


def retangulo(slide, esquerda, topo, largura, altura, *, preenchimento=None,
              contorno=None, raio=None, forma=MSO_SHAPE.RECTANGLE):
    shp = slide.shapes.add_shape(forma, esquerda, topo, largura, altura)
    if raio is not None and forma == MSO_SHAPE.ROUNDED_RECTANGLE:
        shp.adjustments[0] = raio
    if preenchimento is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = preenchimento
    if contorno is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = contorno
        shp.line.width = Pt(1)
    shp.shadow.inherit = False
    shp.text_frame.text = ""
    return shp


def cabecalho(slide, kicker, titulo, numero):
    retangulo(slide, Emu(0), Emu(0), Inches(13.333), Inches(0.16), preenchimento=AZUL)
    texto(slide, L, Inches(0.42), LARG, Inches(0.3), kicker, size=10.5, cor=AZUL, negrito=True)
    texto(slide, L, Inches(0.78), LARG, Inches(1.0), titulo, size=30, cor=NAVY, negrito=True)
    texto(slide, Inches(12.2), Inches(6.95), Inches(0.6), Inches(0.3), f"{numero}/3",
          size=9, cor=GRAFITE, alinhamento=PP_ALIGN.RIGHT)


def rodape(slide, texto_rodape):
    retangulo(slide, L, Inches(6.72), LARG, Emu(9525), preenchimento=BORDA)
    texto(slide, L, Inches(6.85), Inches(10.4), Inches(0.3), texto_rodape, size=9, cor=GRAFITE)


def slide_problema(prs, dados):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    cabecalho(s, "ATIVIDADE SEMANA #10 · HUGGINGFACE · COMPARAÇÃO DE MODELOS",
              "Qual LLM aberto eu consigo\nrodar — e vale a pena?", 1)

    texto(s, L, Inches(2.35), Inches(7.35), Inches(3.6), [
        [("O Hub tem ", {}), ("centenas de modelos abertos", {"negrito": True, "cor": NAVY}),
         (", mas escolher um para uma aplicação em português é difícil:", {})],
        [("Benchmarks como MMLU e GSM8K medem modelos grandes, em inglês, rodando em clusters — "
          "não respondem a pergunta de quem tem um notebook.", {})],
        [("Sem medir latência, memória e acerto nas tarefas reais do meu domínio, a escolha vira "
          "achismo (ou marketing).", {})],
    ], size=15.5, espaco=1.35, espaco_antes=14)

    retangulo(s, Inches(8.55), Inches(2.3), Inches(3.95), Inches(3.85),
              preenchimento=CLARO, contorno=BORDA, forma=MSO_SHAPE.ROUNDED_RECTANGLE, raio=0.06)
    texto(s, Inches(8.85), Inches(2.52), Inches(3.35), Inches(0.3), "O RECORTE DO EXPERIMENTO",
          size=9.5, cor=AZUL, negrito=True)

    hw = dados["hardware"]
    linhas = [
        ("Hardware", hw.get("gpu") or "CPU"),
        ("Modelos", "2 LLMs abertos < 1 B"),
        ("Tarefas", f"{dados['n_tarefas']} prompts em pt-BR"),
        ("Categorias", "aritmética, classificação,\nextração, formato"),
        ("Métricas", "acurácia · latência\ntokens/s · memória"),
    ]
    y = Inches(2.88)
    for rotulo, valor in linhas:
        texto(s, Inches(8.85), y, Inches(3.35), Inches(0.25), rotulo, size=8.5, cor=GRAFITE, negrito=True)
        texto(s, Inches(8.85), y + Inches(0.2), Inches(3.35), Inches(0.4), valor, size=10.5, cor=NAVY)
        y += Inches(0.62)

    rodape(s, "Fonte: HuggingFace Hub (huggingface.co/models) · execução local com transformers + PyTorch")


def slide_solucao(prs, dados):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    cabecalho(s, "A SOLUÇÃO", "Um harness reprodutível, sem\njuiz-LLM e sem custo por token", 2)

    etapas = [
        ("1", "HuggingFace Hub", "download dos pesos e do tokenizer"),
        ("2", "transformers + torch", "chat template e generate() em modo guloso"),
        ("3", f"{dados['n_tarefas']} tarefas em pt-BR", "aritmética, classificação, extração, formato"),
        ("4", "corretores determinísticos", "0 ou 1 por tarefa — sem viés de avaliação"),
        ("5", "pandas + matplotlib", "tabela, gráficos e results/resumo.json"),
    ]
    y = Inches(2.3)
    for numero, titulo, desc in etapas:
        retangulo(s, L, y, Inches(0.42), Inches(0.42), preenchimento=AZUL,
                  forma=MSO_SHAPE.ROUNDED_RECTANGLE, raio=0.5)
        texto(s, L, y + Inches(0.07), Inches(0.42), Inches(0.3), numero, size=11,
              cor=BRANCO, negrito=True, alinhamento=PP_ALIGN.CENTER)
        texto(s, L + Inches(0.62), y - Inches(0.02), Inches(4.6), Inches(0.25), titulo,
              size=12.5, cor=NAVY, negrito=True)
        texto(s, L + Inches(0.62), y + Inches(0.21), Inches(4.6), Inches(0.25), desc,
              size=10, cor=GRAFITE)
        if numero != "5":
            texto(s, L + Inches(0.155), y + Inches(0.44), Inches(0.2), Inches(0.2), "│",
                  size=9, cor=BORDA)
        y += Inches(0.78)

    retangulo(s, Inches(6.35), Inches(2.3), Inches(6.15), Inches(2.75), preenchimento=NAVY,
              forma=MSO_SHAPE.ROUNDED_RECTANGLE, raio=0.04)
    texto(s, Inches(6.62), Inches(2.48), Inches(5.6), Inches(0.25), "nucleo do harness",
          size=9, cor=RGBColor(0x9F, 0xB4, 0xD6), fonte=MONO)

    codigo = [
        "tok = AutoTokenizer.from_pretrained(mid)",
        "model = AutoModelForCausalLM.from_pretrained(",
        "    mid, dtype=torch.float32).eval()",
        "",
        "saida = model.generate(**entradas,",
        "    max_new_tokens=160, do_sample=False)",
        "",
        "ok, detalhe = corrigir(caso, resposta)",
    ]
    texto(s, Inches(6.62), Inches(2.78), Inches(5.7), Inches(2.1), codigo, size=10.5,
          cor=RGBColor(0xE6, 0xED, 0xF8), fonte=MONO, espaco=1.12)

    chips = ["acurácia", "latência", "tokens/s", "memória"]
    x = Inches(6.35)
    for chip in chips:
        largura = Inches(1.28)
        retangulo(s, x, Inches(5.3), largura, Inches(0.42), preenchimento=CLARO,
                  contorno=BORDA, forma=MSO_SHAPE.ROUNDED_RECTANGLE, raio=0.3)
        texto(s, x, Inches(5.41), largura, Inches(0.25), chip, size=10, cor=NAVY,
              negrito=True, alinhamento=PP_ALIGN.CENTER)
        x += largura + Inches(0.16)

    texto(s, Inches(6.35), Inches(5.92), Inches(6.15), Inches(0.5),
          "Reprodutível: seed fixa, decodificação gulosa e correção por regras — qualquer pessoa "
          "que rodar o notebook obtém os mesmos números.", size=10, cor=GRAFITE, espaco=1.2)

    rodape(s, "Código completo em notebook.ipynb · ~80 linhas de Python, sem API paga")


def slide_resultados(prs, dados):
    s = prs.slides.add_slide(prs.slide_layouts[6])

    resumo = sorted(dados["resumo"], key=lambda r: r["acuracia"], reverse=True)
    vencedor, vice = resumo[0], resumo[1]
    nome = lambda m: m.split("/")[-1].replace("-Instruct", "")
    titulo = f"{nome(vencedor['modelo'])} acerta {vencedor['acuracia']*100:.0f}% das tarefas\n" \
             f"contra {vice['acuracia']*100:.0f}% do {nome(vice['modelo'])}"
    cabecalho(s, "RESULTADOS", titulo, 3)

    # tabela
    linhas, colunas = len(resumo) + 1, 6
    tabela = s.shapes.add_table(linhas, colunas, L, Inches(2.35), Inches(5.9), Inches(1.0)).table
    larguras = [1.75, 0.72, 0.78, 0.92, 0.83, 0.9]
    for i, w in enumerate(larguras):
        tabela.columns[i].width = Inches(w)

    cabecalhos = ["Modelo", "Params", "Acurácia", "Latência", "Tok/s", "Pesos"]
    for j, titulo_col in enumerate(cabecalhos):
        celula = tabela.cell(0, j)
        celula.text = titulo_col
        celula.fill.solid()
        celula.fill.fore_color.rgb = NAVY
        p = celula.text_frame.paragraphs[0]
        p.font.size = Pt(9)
        p.font.bold = True
        p.font.color.rgb = BRANCO
        p.font.name = FONTE
        celula.margin_left = celula.margin_right = Inches(0.06)
        celula.vertical_anchor = MSO_ANCHOR.MIDDLE

    for i, r in enumerate(resumo, start=1):
        valores = [
            nome(r["modelo"]),
            f"{r['parametros']/1e6:.0f} M",
            f"{r['acuracia']*100:.0f} %",
            f"{r['latencia_media_s']:.2f} s",
            f"{r['tokens_por_s']:.1f}",
            f"{r['pesos_mb']/1024:.1f} GB",
        ]
        for j, valor in enumerate(valores):
            celula = tabela.cell(i, j)
            celula.text = valor
            celula.fill.solid()
            celula.fill.fore_color.rgb = CLARO if i % 2 else BRANCO
            p = celula.text_frame.paragraphs[0]
            p.font.size = Pt(9.5)
            p.font.name = FONTE
            p.font.bold = (j == 0)
            p.font.color.rgb = NAVY if j == 0 else GRAFITE
            celula.margin_left = celula.margin_right = Inches(0.06)
            celula.vertical_anchor = MSO_ANCHOR.MIDDLE

    texto(s, L, Inches(3.55), Inches(5.9), Inches(0.3),
          f"{dados['n_tarefas']} tarefas · {dados['hardware'].get('gpu') or 'CPU'} · "
          f"float32 · decodificação gulosa",
          size=8.5, cor=GRAFITE)

    grafico = RES / "acuracia_por_categoria.png"
    if grafico.exists():
        s.shapes.add_picture(str(grafico), Inches(6.85), Inches(2.28), width=Inches(5.6))

    # faixa de insight, calculada a partir dos resultados por categoria
    pc = dados["por_categoria"]
    m_a, m_b = vencedor["modelo"], vice["modelo"]
    categorias = list(pc[m_a])
    gap_cat = max(categorias, key=lambda c: abs(pc[m_a][c] - pc[m_b][c]))
    empates = [c for c in categorias if pc[m_a][c] == 100 and pc[m_b][c] == 100]

    retangulo(s, Inches(6.85), Inches(4.98), Inches(5.6), Inches(0.95),
              preenchimento=CLARO, contorno=BORDA, forma=MSO_SHAPE.ROUNDED_RECTANGLE, raio=0.06)
    texto(s, Inches(7.08), Inches(5.12), Inches(5.2), Inches(0.8), [
        [("Empate técnico: ", {"negrito": True, "cor": NAVY}),
         (f"{', '.join(c.lower() for c in empates) if empates else 'nenhuma categoria'} — 100% para os dois.",
          {})],
        [("Onde a diferença aparece: ", {"negrito": True, "cor": NAVY}),
         (f"{gap_cat.lower()} ({pc[m_a][gap_cat]:.0f}% vs {pc[m_b][gap_cat]:.0f}%).", {})],
    ], size=10, espaco=1.25)

    texto(s, L, Inches(4.35), Inches(5.95), Inches(2.2), [
        [("O que os números dizem", {"negrito": True, "cor": NAVY, "size": 12})],
        [(f"• Diferença de acurácia: {(vencedor['acuracia']-vice['acuracia'])*100:+.0f} pontos "
          f"percentuais, por {vencedor['parametros']/1e6:.0f} M vs {vice['parametros']/1e6:.0f} M de parâmetros.",
          {})],
        [(f"• Custo: {vencedor['latencia_media_s']:.2f} s vs {vice['latencia_media_s']:.2f} s por resposta; "
          f"{vencedor['tokens_por_s']:.0f} vs {vice['tokens_por_s']:.0f} tokens/s.", {})],
        [("• Erros se concentram em aritmética e formato — onde ajustar o prompt "
          "custa menos que trocar de modelo.", {})],
    ], size=10.5, espaco=1.25, espaco_antes=5)

    retangulo(s, L, Inches(6.05), LARG, Emu(9525), preenchimento=BORDA)
    texto(s, L, Inches(6.16), LARG, Inches(0.5),
          "Limitações: 12 tarefas medem tendência, não superioridade absoluta; corretores por regra "
          "não avaliam fluência; modelos limitados a < 1 B de parâmetros pelo hardware.",
          size=8.5, cor=GRAFITE, espaco=1.15)

    rodape(s, "Referências: huggingface.co · huggingface.co/docs/transformers · SmolLM2 (2024) · Qwen2.5 (2024)")


def montar():
    dados = json.loads((RES / "resumo.json").read_text(encoding="utf-8"))

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    slide_problema(prs, dados)
    slide_solucao(prs, dados)
    slide_resultados(prs, dados)

    prs.save(PPTX)
    print(f"pptx: {PPTX}")
    return dados


def para_pdf():
    import win32com.client  # pywin32

    app = win32com.client.Dispatch("PowerPoint.Application")
    apresentacao = app.Presentations.Open(str(PPTX), WithWindow=False)
    try:
        apresentacao.SaveAs(str(PDF), 32)  # 32 = ppSaveAsPDF
    finally:
        apresentacao.Close()
        app.Quit()
    print(f"pdf:  {PDF}")


if __name__ == "__main__":
    montar()
    try:
        para_pdf()
    except Exception as erro:  # noqa: BLE001
        print(f"[aviso] exportação para PDF falhou: {erro}", file=sys.stderr)
        print("Abra slides.pptx e use Arquivo > Exportar > PDF.", file=sys.stderr)
