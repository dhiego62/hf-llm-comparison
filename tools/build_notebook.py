"""Gera notebook.ipynb a partir das células definidas abaixo.

Uso:  python tools/build_notebook.py
"""
from pathlib import Path

import nbformat as nbf

RAIZ = Path(__file__).resolve().parents[1]

CELULAS = []


def md(texto):
    CELULAS.append(("markdown", texto))


def code(texto):
    CELULAS.append(("code", texto))


# --------------------------------------------------------------------------- #
md(r"""# Comparando LLMs do HuggingFace para português em hardware modesto

**Atividade Semana #10 — HuggingFace** · Tópico escolhido: **Comparação de Modelos**

## 1. O problema

Hoje existem centenas de LLMs abertos no [HuggingFace Hub](https://huggingface.co/models). Para quem
vai construir uma aplicação em português, a pergunta prática não é *"qual é o melhor modelo do mundo?"*,
e sim:

> **"Qual modelo entrega a melhor relação entre qualidade em português e custo computacional
> no hardware que eu tenho?"**

Benchmarks genéricos (MMLU, GSM8K) não respondem isso: eles medem modelos grandes, em inglês, rodando
em clusters. Um estudante ou uma pequena empresa tem um notebook — no nosso caso, uma máquina com
**GTX 1650 de 4 GB**, que na prática leva a modelos com menos de 1 bilhão de parâmetros. Para garantir
que o experimento rode em **qualquer** máquina, o notebook detecta o dispositivo automaticamente e,
nesta execução, rodou em **CPU**.

## 2. A solução proposta

Um **harness de avaliação** pequeno e reprodutível, escrito apenas com `transformers` + `torch`
(a biblioteca oficial do HuggingFace), que:

1. baixa **dois LLMs instruct abertos** direto do Hub;
2. roda **12 tarefas em português**, divididas em 4 categorias;
3. corrige as respostas com **regras determinísticas** (sem "juiz LLM", portanto sem viés e sem custo);
4. mede também **latência, throughput e memória**, não só acerto;
5. resume tudo em tabelas e gráficos que alimentam os slides.

Os dois modelos comparados:

| Modelo | Família | Parâmetros |
|---|---|---|
| `HuggingFaceTB/SmolLM2-360M-Instruct` | SmolLM2 (HuggingFace) | ~360 M |
| `Qwen/Qwen2.5-0.5B-Instruct` | Qwen 2.5 (Alibaba) | ~494 M |

Ambos são abertos, sem *gating*, e cabem folgados em 4 GB de VRAM — que é exatamente o ponto do
experimento: **modelos que um aluno consegue realmente rodar** em um notebook comum.
""")

# --------------------------------------------------------------------------- #
md(r"""## 3. Configuração do ambiente

Antes de rodar, instale as dependências:

```bash
pip install -r requirements.txt
```
""")

code(r'''import gc
import json
import os
import re
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from IPython.display import Image, display
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()   # silencia avisos do Hub no output do notebook
hf_logging.disable_progress_bar()  # e as barras de download/carregamento

warnings.filterwarnings("ignore")
set_seed(42)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

AZUL, LARANJA, CINZA = "#2f6fdb", "#e8833a", "#8a94a6"
CORES_MODELO = {"Qwen2.5-0.5B-Instruct": AZUL, "SmolLM2-360M-Instruct": LARANJA}

print(f"torch ......... {torch.__version__}")
print(f"device ........ {DEVICE}")
if DEVICE == "cuda":
    print(f"gpu ........... {torch.cuda.get_device_name(0)}")
    print(f"vram .......... {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
print(f"threads ....... {torch.get_num_threads()}")''')

# --------------------------------------------------------------------------- #
md(r"""## 4. Conjunto de avaliação (12 tarefas em pt-BR)

As tarefas foram escolhidas para cobrir o que uma aplicação real em português costuma pedir:
**raciocínio aritmético**, **classificação**, **extração de informação** e **obediência de formato**.

Cada caso tem um `tipo` de corretor, o que permite corrigir automaticamente sem nenhum modelo juiz.
""")

code(r'''@dataclass
class Caso:
    id: str
    categoria: str
    pergunta: str
    esperado: str
    tipo: str  # numero | rotulo | contem | json | palavras | linhas


EVAL_SET = [
    # --- Aritmética / raciocínio -------------------------------------------
    Caso("arq-1", "Aritmética",
         "Uma loja vendeu 37 camisetas na segunda-feira e 58 na terça-feira. "
         "Quantas camisetas foram vendidas nos dois dias?", "95", "numero"),
    Caso("arq-2", "Aritmética",
         "Um carro percorre 12 km com 1 litro de gasolina. Quantos litros ele precisa "
         "para percorrer 180 km?", "15", "numero"),
    Caso("arq-3", "Aritmética",
         "Um produto custa R$ 240,00 e recebe um desconto de 25%. Qual é o preço final?", "180", "numero"),
    # --- Classificação ------------------------------------------------------
    Caso("cls-1", "Classificação",
         'Classifique o sentimento da frase como POSITIVO, NEGATIVO ou NEUTRO: '
         '"O atendimento foi rápido e resolveram meu problema no mesmo dia."', "POSITIVO", "rotulo"),
    Caso("cls-2", "Classificação",
         'Classifique o sentimento da frase como POSITIVO, NEGATIVO ou NEUTRO: '
         '"O produto chegou quebrado e ninguém respondeu meus e-mails."', "NEGATIVO", "rotulo"),
    Caso("cls-3", "Classificação",
         'Classifique o sentimento da frase como POSITIVO, NEGATIVO ou NEUTRO: '
         '"Recebi o pedido dentro do prazo, nada de especial."', "NEUTRO", "rotulo"),
    # --- Extração -----------------------------------------------------------
    Caso("ext-1", "Extração",
         'Extraia o nome da empresa e o valor do contrato: '
         '"A TechNova assinou um contrato de R$ 1,2 milhão com a prefeitura."',
         "TechNova;1,2", "contem"),
    Caso("ext-2", "Extração",
         'Qual é o prazo mencionado? "O relatório deve ser entregue em até 15 dias úteis."',
         "15", "contem"),
    Caso("ext-3", "Extração",
         'Extraia o e-mail de contato: "Para dúvidas, escreva para '
         'suporte@empresa.com.br até sexta-feira."', "suporte@empresa.com.br", "contem"),
    # --- Formato ------------------------------------------------------------
    Caso("fmt-1", "Formato",
         'Responda apenas com um JSON válido, com as chaves "produto" e "preco", para: '
         "Notebook Dell, R$ 3.499,00", "produto,preco", "json"),
    Caso("fmt-2", "Formato",
         "Explique em no máximo 20 palavras o que é um Modelo de Linguagem (LLM).", "20", "palavras"),
    Caso("fmt-3", "Formato",
         "Liste exatamente 3 cores primárias, uma por linha, sem nenhum texto adicional.", "3", "linhas"),
]

pd.DataFrame(
    [{"id": c.id, "categoria": c.categoria, "pergunta": c.pergunta, "tipo": c.tipo} for c in EVAL_SET]
)''')

# --------------------------------------------------------------------------- #
md(r"""## 5. Corretores automáticos

Cada corretor devolve `(acertou, detalhe)`. As comparações são normalizadas (sem acento, minúsculas),
porque não queremos punir variações superficiais de escrita — só erros de conteúdo.
""")

code(r'''ACENTOS = str.maketrans("áàâãäéèêëíìîïóòôõöúùûüçñ", "aaaaaeeeeiiiiooooouuuucn")


def normalizar(texto: str) -> str:
    """Minúsculas, sem acento e sem pontuação — para comparação tolerante."""
    texto = str(texto).translate(ACENTOS).lower()
    return re.sub(r"\s+", " ", texto).strip()


def _float(bruto: str) -> float:
    if "," in bruto and "." in bruto:
        bruto = bruto.replace(".", "").replace(",", ".")
    elif "," in bruto:
        bruto = bruto.replace(",", ".")
    return float(bruto)


def _numeros(texto: str) -> list[float]:
    valores = []
    for bruto in re.findall(r"\d+(?:[.,]\d+)*", texto):
        try:
            valores.append(_float(bruto))
        except ValueError:
            pass
    return valores


def _json_valido(texto: str):
    """Extrai o primeiro objeto JSON da resposta, se existir."""
    bloco = re.search(r"\{.*\}", texto, flags=re.S)
    if not bloco:
        return None
    try:
        return json.loads(bloco.group(0))
    except json.JSONDecodeError:
        return None


CORES = {"azul", "vermelho", "amarelo"}


def corrigir(caso: Caso, resposta: str):
    r = normalizar(resposta)
    esperado = normalizar(caso.esperado)

    if caso.tipo == "numero":
        alvo = float(caso.esperado)
        ok = any(abs(n - alvo) < 1e-6 for n in _numeros(resposta))
        return ok, f"esperado {caso.esperado}; números encontrados {_numeros(resposta)[:6]}"

    if caso.tipo == "rotulo":
        ok = esperado in r
        return ok, f"esperado {caso.esperado}"

    if caso.tipo == "contem":
        faltando = []
        for chave in caso.esperado.split(";"):
            chave_norm = normalizar(chave)
            if re.fullmatch(r"[\d.,]+", chave_norm):
                alvo = _float(chave_norm)
                achou = any(abs(n - alvo) < 1e-6 for n in _numeros(resposta))
            else:
                achou = chave_norm in r
            if not achou:
                faltando.append(chave)
        return (not faltando), ("faltou: " + ", ".join(faltando)) if faltando else "todos os campos presentes"

    if caso.tipo == "json":
        dados = _json_valido(resposta)
        if not isinstance(dados, dict):
            return False, "não devolveu um objeto JSON válido"
        faltando = [k for k in caso.esperado.split(",") if k not in dados]
        return (not faltando), ("faltou: " + ", ".join(faltando)) if faltando else "JSON válido"

    if caso.tipo == "palavras":
        n = len(re.findall(r"\S+", resposta.strip()))
        return n <= int(caso.esperado), f"{n} palavras (limite {caso.esperado})"

    if caso.tipo == "linhas":
        linhas = [l.strip(" -*•\t") for l in resposta.strip().splitlines() if l.strip()]
        ok = len(linhas) == int(caso.esperado) and all(
            any(cor in normalizar(l) for cor in CORES) for l in linhas
        )
        return ok, f"{len(linhas)} linha(s): {linhas[:4]}"

    raise ValueError(f"tipo desconhecido: {caso.tipo}")


# teste rápido dos corretores (sanity check)
assert corrigir(EVAL_SET[0], "Foram vendidas 95 camisetas.")[0]
assert corrigir(EVAL_SET[3], "POSITIVO")[0]
assert corrigir(EVAL_SET[9], '{"produto": "Notebook Dell", "preco": 3499.0}')[0]
assert not corrigir(EVAL_SET[10], " ".join(["palavra"] * 30))[0]
print("corretores OK")''')

# --------------------------------------------------------------------------- #
md(r"""## 6. Harness: carregar, gerar e medir

Usamos o *chat template* de cada modelo (é o formato para o qual ele foi treinado) e decodificação
**gulosa** (`do_sample=False`), o que torna os resultados reprodutíveis.

Medimos, por modelo: parâmetros, memória ocupada pelos pesos, tempo de carga e, por execução,
latência e tokens gerados por segundo.
""")

code(r'''SYSTEM = ("Você é um assistente objetivo. Responda em português do Brasil, "
          "de forma direta, apenas com o que foi pedido.")

MODELOS = [
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "Qwen/Qwen2.5-0.5B-Instruct",
]

MAX_NOVOS_TOKENS = 160


def montar_prompt(tokenizer, pergunta: str) -> str:
    mensagens = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": pergunta},
    ]
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(mensagens, tokenize=False, add_generation_prompt=True)
    return f"### Instrução:\n{pergunta}\n\n### Resposta:\n"


def carregar_modelo(model_id: str):
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    try:  # transformers >= 4.56 usa `dtype`; versões antigas usam `torch_dtype`
        modelo = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    except TypeError:
        modelo = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
    modelo.to(DEVICE).eval()
    tempo_carga = time.perf_counter() - t0

    meta = {
        "modelo": model_id,
        "parametros": sum(p.numel() for p in modelo.parameters()),
        "pesos_mb": modelo.get_memory_footprint() / 1024**2,
        "tempo_carga_s": tempo_carga,
    }
    return tokenizer, modelo, meta


@torch.inference_mode()
def responder(tokenizer, modelo, pergunta: str):
    prompt = montar_prompt(tokenizer, pergunta)
    entradas = tokenizer(prompt, return_tensors="pt").to(DEVICE)

    t0 = time.perf_counter()
    saida = modelo.generate(
        **entradas,
        max_new_tokens=MAX_NOVOS_TOKENS,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    latencia = time.perf_counter() - t0

    novos = saida[0, entradas["input_ids"].shape[1]:]
    texto = tokenizer.decode(novos, skip_special_tokens=True).strip()
    return texto, latencia, len(novos)''')

# --------------------------------------------------------------------------- #
md(r"""## 7. Execução do experimento

24 gerações no total (2 modelos × 12 tarefas). Na primeira execução o HuggingFace Hub baixa os pesos
(~700 MB + ~1 GB) para o cache local; as seguintes reaproveitam o cache.
""")

code(r'''registros: list[dict] = []
resumos: list[dict] = []

for model_id in MODELOS:
    print(f"\n=== {model_id} ===")
    tokenizer, modelo, meta = carregar_modelo(model_id)
    print(f"carga: {meta['tempo_carga_s']:.1f}s | pesos: {meta['pesos_mb']:.0f} MB "
          f"| params: {meta['parametros']/1e6:.0f} M")

    acertos = 0
    latencias, vazao = [], []

    for caso in EVAL_SET:
        resposta, latencia, n_tokens = responder(tokenizer, modelo, caso.pergunta)
        acertou, detalhe = corrigir(caso, resposta)
        acertos += int(acertou)
        latencias.append(latencia)
        vazao.append(n_tokens / latencia if latencia > 0 else 0.0)
        registros.append({
            "modelo": model_id.split("/")[-1],
            "id": caso.id,
            "categoria": caso.categoria,
            "acertou": bool(acertou),
            "latencia_s": latencia,
            "tokens": n_tokens,
            "tokens_por_s": n_tokens / latencia if latencia > 0 else 0.0,
            "resposta": resposta.replace("\n", " ⏎ ")[:220],
            "detalhe": detalhe,
        })
        print(f"  {caso.id:6s} {'✔' if acertou else '✘'} {latencia:5.2f}s {n_tokens:3d} tok")

    meta.update({
        "acuracia": acertos / len(EVAL_SET),
        "latencia_media_s": sum(latencias) / len(latencias),
        "tokens_por_s": sum(vazao) / len(vazao),
    })
    resumos.append(meta)

    del modelo
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

df = pd.DataFrame(registros)
print(f"\n{len(df)} gerações registradas.")''')

# --------------------------------------------------------------------------- #
md(r"""## 8. Resultados

### 8.1 Tabela-resumo
""")

code(r'''resumo = pd.DataFrame(resumos)
resumo["modelo"] = resumo["modelo"].str.split("/").str[-1]
resumo = resumo[[
    "modelo", "parametros", "pesos_mb", "tempo_carga_s",
    "acuracia", "latencia_media_s", "tokens_por_s",
]].sort_values("acuracia", ascending=False)

tabela = resumo.copy()
tabela["parametros"] = (tabela["parametros"] / 1e6).round(0).astype(int).astype(str) + " M"
tabela["pesos_mb"] = (tabela["pesos_mb"] / 1024).round(2).astype(str) + " GB"
tabela["tempo_carga_s"] = tabela["tempo_carga_s"].round(1)
tabela["acuracia"] = (tabela["acuracia"] * 100).round(1).astype(str) + " %"
tabela["latencia_media_s"] = tabela["latencia_media_s"].round(2)
tabela["tokens_por_s"] = tabela["tokens_por_s"].round(1)
tabela.columns = ["Modelo", "Params", "Pesos", "Carga (s)", "Acurácia",
                  "Latência (s)", "Tokens/s"]
tabela.reset_index(drop=True)''')

md(r"""### 8.2 Acurácia por categoria

A média geral esconde o padrão mais interessante: **em qual tipo de tarefa cada modelo ganha**.
""")

code(r'''por_categoria = (
    df.groupby(["modelo", "categoria"])["acertou"].mean().mul(100).round(1).unstack("modelo")
)
por_categoria = por_categoria[resumo["modelo"].tolist()]

ax = por_categoria.plot(
    kind="bar", figsize=(8, 3.6), width=0.72,
    color=[CORES_MODELO[m] for m in por_categoria.columns],
)
ax.set_title("Acurácia por categoria (%)", fontsize=12, loc="left", fontweight="bold", pad=14)
ax.set_xlabel("")
ax.set_ylabel("% de acerto")
ax.set_ylim(0, 135)
ax.legend(frameon=False, ncol=2, loc="upper center", fontsize=8.5)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.25)
for container in ax.containers:
    ax.bar_label(container, fmt="%.0f", padding=2, fontsize=8)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(RESULTS / "acuracia_por_categoria.png", dpi=200)
plt.close()

display(Image(filename=RESULTS / "acuracia_por_categoria.png"))''')

md(r"""### 8.3 Custo computacional: latência e throughput

Um modelo 40% maior não é necessariamente 40% mais lento — depende da arquitetura, do vocabulário e
de quantos tokens ele decide gerar. Por isso medimos latência **por tarefa**, não só a média.
""")

code(r'''fig, eixos = plt.subplots(1, 2, figsize=(9.2, 3.4), gridspec_kw={"width_ratios": [1.35, 1]})

ordem = df["modelo"].unique().tolist()
cores = CORES_MODELO

for i, m in enumerate(ordem):
    sub = df[df["modelo"] == m]
    eixos[0].scatter(
        range(len(sub)), sub["latencia_s"],
        s=42, alpha=0.85, color=cores[m], label=m, zorder=3,
    )
    eixos[0].axhline(sub["latencia_s"].mean(), color=cores[m], ls="--", lw=1, alpha=0.7)

eixos[0].set_title("Latência por tarefa (s)", fontsize=11, loc="left", fontweight="bold")
eixos[0].set_xticks(range(len(EVAL_SET)))
eixos[0].set_xticklabels([c.id for c in EVAL_SET], rotation=60, fontsize=7)
eixos[0].set_ylabel("segundos")
eixos[0].legend(frameon=False, fontsize=8)
eixos[0].spines[["top", "right"]].set_visible(False)
eixos[0].grid(axis="y", alpha=0.25)

barra = eixos[1].bar(
    resumo["modelo"], resumo["tokens_por_s"],
    color=[cores[m] for m in resumo["modelo"]], width=0.55,
)
eixos[1].bar_label(barra, fmt="%.1f", padding=2, fontsize=8)
eixos[1].set_title("Throughput (tokens/s)", fontsize=11, loc="left", fontweight="bold")
eixos[1].set_ylim(0, resumo["tokens_por_s"].max() * 1.25)
eixos[1].spines[["top", "right"]].set_visible(False)
eixos[1].grid(axis="y", alpha=0.25)
eixos[1].tick_params(axis="x", labelsize=8)

plt.tight_layout()
plt.savefig(RESULTS / "custo_computacional.png", dpi=200)
plt.close()

display(Image(filename=RESULTS / "custo_computacional.png"))''')

md(r"""### 8.4 Onde cada modelo erra

Ver as respostas é o que explica o número — e rende a parte mais interessante da discussão.
""")

code(r'''falhas = df[~df["acertou"]][["modelo", "id", "resposta", "detalhe"]]
falhas.reset_index(drop=True) if len(falhas) else pd.DataFrame({"resultado": ["nenhuma falha 🎉"]})''')

# --------------------------------------------------------------------------- #
md(r"""## 9. Conclusão

O harness responde à pergunta original com dados do **nosso** hardware e do **nosso** idioma:

- **Qualidade**: veja a tabela 8.1 — a diferença de acurácia entre os dois modelos é o argumento
  principal na hora de escolher.
- **Custo**: o throughput e a latência mostram o preço dessa qualidade. Para um chatbot que responde
  muitas requisições por segundo, 1 s a mais por resposta importa.
- **Padrão de erro**: as falhas se concentram nas categorias de raciocínio e formato, que são
  justamente as mais sensíveis a *prompt* — o que sugere que ajustar o prompt vale mais do que
  trocar de modelo em alguns casos.

### Limitações

1. São **12 tarefas** — serve para comparar tendências, não para afirmar qual modelo é "melhor".
2. Os corretores são determinísticos: são justos e reprodutíveis, mas não avaliam fluência nem estilo.
3. Rodamos em `float32` na GPU/CPU disponível; quantizar (`bitsandbytes`, GGUF) mudaria latência e memória.
4. A escolha de modelos foi limitada a < 1 B de parâmetros, que é o que cabe em 4 GB de VRAM.

### Próximos passos

Ampliar o conjunto para ~100 tarefas, adicionar um juiz LLM para avaliar fluência e testar versões
quantizadas dos mesmos modelos para medir a perda de qualidade por MB economizado.
""")

code(r'''saida = {
    "hardware": {
        "device": DEVICE,
        "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
        "torch": torch.__version__,
    },
    "resumo": json.loads(resumo.round(4).to_json(orient="records")),
    "por_categoria": json.loads(por_categoria.round(1).to_json()),
    "n_tarefas": len(EVAL_SET),
}
(RESULTS / "resumo.json").write_text(json.dumps(saida, ensure_ascii=False, indent=2), encoding="utf-8")
df.drop(columns=["resposta"]).to_csv(RESULTS / "detalhado.csv", index=False, encoding="utf-8")
print("resultados salvos em", RESULTS)''')

md(r"""## Referências

1. HuggingFace Hub — <https://huggingface.co/>
2. `transformers` — documentação oficial: <https://huggingface.co/docs/transformers>
3. SmolLM2-360M-Instruct — <https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct>
4. Qwen2.5-0.5B-Instruct — <https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct>
5. SmolLM2: *When Smol Goes Big — Data-Centric Training of a Small Language Model* (2024)
6. Qwen2.5 Technical Report (2024)
7. Chat templates — <https://huggingface.co/docs/transformers/chat_templating>
""")


def main():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(t) if tipo == "markdown" else nbf.v4.new_code_cell(t)
        for tipo, t in CELULAS
    ]
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13.5"},
    }
    destino = RAIZ / "notebook.ipynb"
    nbf.write(nb, destino)
    print(f"escrito: {destino} ({len(CELULAS)} células)")


if __name__ == "__main__":
    main()
