# Comparando LLMs abertos do HuggingFace para português em hardware modesto

Atividade da **Semana #10 — HuggingFace** · Tópico: **Comparação de Modelos**

Um harness de avaliação em Python que baixa dois LLMs *instruct* direto do
[HuggingFace Hub](https://huggingface.co/models), roda 12 tarefas em português e compara
**qualidade × custo computacional** em um notebook comum (execução em CPU, com o orçamento de
4 GB de VRAM como referência de projeto).

| | |
|---|---|
| **Modelos** | `HuggingFaceTB/SmolLM2-360M-Instruct` · `Qwen/Qwen2.5-0.5B-Instruct` |
| **Tarefas** | 12 prompts em pt-BR (aritmética, classificação, extração, formato) |
| **Métricas** | acurácia, latência, tokens/s, memória |
| **Stack** | `transformers`, `torch`, `pandas`, `matplotlib` |
| **Entregáveis** | [`notebook.ipynb`](notebook.ipynb) · [`slides.pdf`](slides.pdf) |

## Integrantes

<!-- TODO: preencher com o nome de todos os integrantes do grupo -->

- Nome completo — RA —
- Nome completo — RA —
- Nome completo — RA —

## 1. O problema

O HuggingFace Hub reúne centenas de modelos abertos, mas a pergunta prática de quem vai
construir uma aplicação em português não é "qual é o melhor modelo do mundo?" e sim:

> **Qual modelo entrega o melhor equilíbrio entre qualidade em português e custo
> computacional no hardware que eu tenho?**

Benchmarks públicos (MMLU, GSM8K) medem modelos grandes, em inglês, em clusters — não ajudam
quem tem um notebook. Sem medir o desempenho **nas tarefas do próprio domínio**, a escolha
vira achismo.

## 2. A solução

Um notebook reprodutível que:

1. baixa dois LLMs abertos (< 1 B de parâmetros) do Hub com `transformers`;
2. monta o prompt com o *chat template* de cada modelo e gera com decodificação gulosa
   (`do_sample=False`), garantindo repetibilidade;
3. corrige as 12 respostas com **regras determinísticas** — sem "juiz LLM", portanto sem
   custo por token e sem viés de avaliação;
4. mede acurácia, latência, throughput e memória;
5. gera as tabelas e os gráficos usados nos slides.

```
HuggingFace Hub  →  transformers + torch  →  12 tarefas pt-BR  →  corretores  →  métricas
```

## 3. Como executar

```bash
git clone <url-do-repositorio>
cd hf-llm-comparison

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

Na primeira execução o Hub baixa ~1,7 GB de pesos para o cache local (`~/.cache/huggingface`).
Tempo total: ~10 min em CPU, ~3 min em GPU. Para regerar os slides:

```bash
python tools/make_slides.py
```

## 4. Resultados

Execução em **CPU** · PyTorch 2.15.0+cpu · decodificação gulosa · 12 tarefas.

| Modelo | Parâmetros | Pesos | Acurácia | Latência média | Throughput |
|---|---|---|---|---|---|
| `Qwen2.5-0.5B` | 494 M | 1.8 GB | **67%** | 2.11 s | 7.3 tok/s |
| `SmolLM2-360M` | 362 M | 1.3 GB | **42%** | 4.33 s | 10.1 tok/s |

**Leitura dos números.** `Qwen2.5-0.5B` acertou 67% das tarefas contra 42% do `SmolLM2-360M` — uma diferença de +25 pontos percentuais, ao custo de 2.11 s vs 4.33 s por resposta.

![Acurácia por categoria](results/acuracia_por_categoria.png)

![Custo computacional](results/custo_computacional.png)

As falhas se concentram nas categorias de **aritmética** e **formato** — as mais sensíveis a *prompt*. O detalhamento por tarefa (com a resposta de cada modelo) está em [`notebook.ipynb`](notebook.ipynb), seção 8.4, e em [`results/detalhado.csv`](results/detalhado.csv).

## 5. Estrutura do repositório

```
.
├── notebook.ipynb          # código + execução + gráficos (entregável principal)
├── slides.pdf              # apresentação de 3 slides
├── slides.pptx             # fonte editável da apresentação
├── results/
│   ├── resumo.json         # métricas agregadas por modelo
│   ├── detalhado.csv       # uma linha por tarefa executada
│   └── *.png               # gráficos gerados pelo notebook
├── tools/
│   ├── build_notebook.py   # gera o notebook a partir das células
│   ├── make_slides.py      # gera o .pptx e exporta o .pdf
│   └── update_readme.py    # atualiza a seção de resultados do README
└── requirements.txt
```

## 6. Limitações

- 12 tarefas medem **tendência**, não superioridade absoluta entre modelos.
- Os corretores são determinísticos: são justos e reprodutíveis, mas não avaliam fluência
  nem estilo.
- Execução em `float32`; quantização (`bitsandbytes`, GGUF) mudaria latência e memória.
- Modelos limitados a < 1 B de parâmetros pelo orçamento de hardware do projeto (4 GB de VRAM,
  execução em CPU).

## 7. Referências

1. HuggingFace Hub — <https://huggingface.co/>
2. Documentação do `transformers` — <https://huggingface.co/docs/transformers>
3. `HuggingFaceTB/SmolLM2-360M-Instruct` — <https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct>
4. `Qwen/Qwen2.5-0.5B-Instruct` — <https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct>
5. ALLAL, L. B. et al. *SmolLM2: When Smol Goes Big — Data-Centric Training of a Small
   Language Model*. 2024. <https://arxiv.org/abs/2502.02737>
6. QWEN TEAM. *Qwen2.5 Technical Report*. 2024. <https://arxiv.org/abs/2412.15115>
7. Chat templating — <https://huggingface.co/docs/transformers/chat_templating>
8. WOLF, T. et al. *Transformers: State-of-the-Art Natural Language Processing*. EMNLP 2020.
