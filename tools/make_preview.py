"""Gera docs/preview.png com os 3 slides lado a lado (para o README).

Uso:  python tools/make_preview.py
"""
from pathlib import Path

import pymupdf
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
PDF = RAIZ / "slides.pdf"
SAIDA = RAIZ / "docs" / "preview.png"

MARGEM = 18
LARGURA_FINAL = 1800


def main():
    documento = pymupdf.open(PDF)
    paginas = []
    for pagina in documento:
        pix = pagina.get_pixmap(dpi=110)
        paginas.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))

    largura = paginas[0].width
    altura = paginas[0].height
    total = largura * len(paginas) + MARGEM * (len(paginas) + 1)

    tela = Image.new("RGB", (total, altura + 2 * MARGEM), (233, 236, 241))
    x = MARGEM
    for pagina in paginas:
        tela.paste(pagina, (x, MARGEM))
        x += largura + MARGEM

    proporcao = LARGURA_FINAL / tela.width
    tela = tela.resize((LARGURA_FINAL, round(tela.height * proporcao)), Image.LANCZOS)

    SAIDA.parent.mkdir(exist_ok=True)
    tela.save(SAIDA, optimize=True)
    print(f"preview: {SAIDA} ({SAIDA.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
