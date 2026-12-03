"""Atualiza a seção de resultados do README.md a partir de results/resumo.json.

Uso:  python tools/update_readme.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
README = RAIZ / "README.md"
RESUMO = RAIZ / "results" / "resumo.json"

INICIO = "## 4. Resultados"
FIM = "## 5. Estrutura do repositório"


def nome_curto(model_id: str) -> str:
    return model_id.split("/")[-1].replace("-Instruct", "")


def gerar(dados) -> str:
    resumo = sorted(dados["resumo"], key=lambda r: r["acuracia"], reverse=True)
    topo = resumo[0]
    base = resumo[-1]

    linhas = [
        INICIO,
        "",
        f"Execução em **{dados['hardware'].get('gpu') or 'CPU'}** · PyTorch "
        f"{dados['hardware'].get('torch', '')} · decodificação gulosa · "
        f"{dados['n_tarefas']} tarefas.",
        "",
        "| Modelo | Parâmetros | Pesos | Acurácia | Latência média | Throughput |",
        "|---|---|---|---|---|---|",
    ]
    for r in resumo:
        linhas.append(
            f"| `{nome_curto(r['modelo'])}` | {r['parametros']/1e6:.0f} M | "
            f"{r['pesos_mb']/1024:.1f} GB | **{r['acuracia']*100:.0f}%** | "
            f"{r['latencia_media_s']:.2f} s | {r['tokens_por_s']:.1f} tok/s |"
        )

    linhas += [
        "",
        f"**Leitura dos números.** `{nome_curto(topo['modelo'])}` acertou "
        f"{topo['acuracia']*100:.0f}% das tarefas contra {base['acuracia']*100:.0f}% do "
        f"`{nome_curto(base['modelo'])}` — uma diferença de "
        f"{(topo['acuracia'] - base['acuracia'])*100:+.0f} pontos percentuais, ao custo de "
        f"{topo['latencia_media_s']:.2f} s vs {base['latencia_media_s']:.2f} s por resposta.",
        "",
        "![Acurácia por categoria](results/acuracia_por_categoria.png)",
        "",
        "![Custo computacional](results/custo_computacional.png)",
        "",
        "As falhas se concentram nas categorias de **aritmética** e **formato** — as mais sensíveis a "
        "*prompt*. O detalhamento por tarefa (com a resposta de cada modelo) está em "
        "[`notebook.ipynb`](notebook.ipynb), seção 8.4, e em [`results/detalhado.csv`](results/detalhado.csv).",
        "",
    ]
    return "\n".join(linhas)


def main():
    dados = json.loads(RESUMO.read_text(encoding="utf-8"))
    texto = README.read_text(encoding="utf-8")
    novo = re.sub(
        re.escape(INICIO) + r".*?(?=" + re.escape(FIM) + ")",
        gerar(dados) + "\n",
        texto,
        flags=re.S,
    )
    README.write_text(novo, encoding="utf-8")
    print("README.md atualizado")


if __name__ == "__main__":
    main()
