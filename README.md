# Comparando LLMs abertos do HuggingFace para português

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-5.25-FFD21E?logo=huggingface&logoColor=black)
![Status](https://img.shields.io/badge/status-conclu%C3%ADdo-2ea44f)

> **Pergunta do projeto:** qual LLM aberto do HuggingFace entrega o melhor equilíbrio entre
> qualidade em português e custo computacional em um notebook comum?

Um harness de avaliação em Python que baixa dois modelos *instruct* direto do
[HuggingFace Hub](https://huggingface.co/models), roda **12 tarefas em pt-BR**, corrige as
respostas com regras determinísticas e mede **acurácia, latência e throughput**.

**Resultado em uma linha:** o `Qwen2.5-0.5B` acerta **67%** das tarefas contra **42%** do
`SmolLM2-360M`, custando ~2× mais tempo por resposta — mas os dois empatam em 100% na
extração de informação.

📓 [`notebook.ipynb`](notebook.ipynb) · 📊 [`slides.pdf`](slides.pdf) · 📁 [`results/`](results)

![Prévia da apresentação](docs/preview.png)

---

## Sumário

- [1. Sobre o projeto](#1-sobre-o-projeto)
- [2. O problema](#2-o-problema)
- [3. A solução](#3-a-solução)
- [4. Metodologia](#4-metodologia)
- [5. Resultados](#5-resultados)
- [6. Como reproduzir](#6-como-reproduzir)
- [7. Estrutura do repositório](#7-estrutura-do-repositório)
- [8. Limitações e próximos passos](#8-limitações-e-próximos-passos)
- [9. Integrantes](#9-integrantes)
- [10. Referências](#10-referências)

## 1. Sobre o projeto

Trabalho da **Atividade Semana #10 (Sala e Laboratório)** da disciplina de Inteligência
Artificial, cujo tema é a plataforma [HuggingFace](https://huggingface.co/).

O tópico escolhido foi **Comparação de Modelos**. Em vez de comparar "no achismo" ou repetir
benchmarks genéricos, o projeto constrói um pequeno *benchmark harness* — o mesmo tipo de
ferramenta usada na prática para decidir qual modelo colocar em produção — e o aplica a duas
alternativas que cabem em hardware de estudante.

| | |
|---|---|
| **Modelos** | [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [`HuggingFaceTB/SmolLM2-360M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) |
| **Tarefas** | 12 prompts em pt-BR, em 4 categorias |
| **Métricas** | acurácia, latência, tokens/s, memória dos pesos |
| **Stack** | `transformers`, `torch`, `pandas`, `matplotlib` |
| **Hardware da execução** | CPU (notebook com GPU de 4 GB como referência de projeto) |

## 2. O problema

O Hub reúne centenas de modelos abertos, mas a pergunta prática de quem vai construir uma
aplicação em português não é *"qual é o melhor modelo do mundo?"* e sim:

> **Qual modelo entrega o melhor equilíbrio entre qualidade em português e custo
> computacional no hardware que eu tenho?**

Benchmarks públicos como MMLU e GSM8K não respondem isso: medem modelos grandes, em inglês,
rodando em clusters. Quem tem um notebook precisa de outra resposta — e, sem medir o
desempenho **nas tarefas do próprio domínio**, a escolha vira achismo (ou marketing).

Três perguntas guiam o experimento:

1. A diferença de tamanho (362 M vs 494 M de parâmetros) se traduz em diferença de acerto?
2. Qual é o preço dessa diferença em latência e throughput?
3. Em **quais tipos de tarefa** cada modelo ganha ou perde?

## 3. A solução

Um notebook reprodutível que executa o ciclo completo de avaliação:

```mermaid
flowchart LR
    A[HuggingFace Hub] -->|from_pretrained| B[tokenizer + modelo]
    B --> C[12 tarefas em pt-BR]
    C --> D[generate<br/>guloso]
    D --> E[corretores<br/>determinísticos]
    E --> F[métricas]
    F --> G[results/resumo.json]
    F --> H[gráficos]
    H --> I[slides.pdf]
```

Decisões de projeto que tornam o resultado confiável:

- **Sem juiz-LLM.** A correção é feita por regras (`número esperado`, `rótulo presente`,
  `JSON válido`, `limite de palavras`). Isso elimina custo por token, viés de autoavaliação e
  não-determinismo.
- **Decodificação gulosa** (`do_sample=False`) e `seed=42`: qualquer pessoa que rodar o
  notebook obtém os mesmos textos.
- **Chat template nativo** de cada modelo — cada um recebe o prompt no formato para o qual
  foi treinado, sem gambiarra de prompt.
- **Medição separada de qualidade e custo**: acurácia não diz nada se o modelo leva 15 s por
  resposta no hardware alvo.

## 4. Metodologia

**Tarefas (12).** Quatro categorias, três casos cada, cobrindo o que uma aplicação em
português costuma pedir:

| Categoria | O que mede | Como é corrigido |
|---|---|---|
| Aritmética | raciocínio com números | o número esperado aparece na resposta |
| Classificação | sentimento (positivo/negativo/neutro) | o rótulo esperado aparece |
| Extração | entidades e valores em texto | todos os campos esperados aparecem |
| Formato | obediência a instruções | JSON válido / limite de palavras / nº de linhas |

**Métricas coletadas**

| Métrica | Como é obtida |
|---|---|
| Acurácia | proporção de tarefas corrigidas como certas (0–100%) |
| Latência | tempo de `generate()` por tarefa, em segundos |
| Throughput | tokens gerados ÷ tempo de geração (tokens/s) |
| Memória | `get_memory_footprint()` dos pesos, em GB |
| Carga | tempo de `from_pretrained()` até o modelo pronto |

**Ambiente:** `transformers` 5.25, PyTorch 2.15 (build CPU), `float32`, 12 tarefas × 2
modelos = 24 gerações.

### O que está no notebook

| Seção | Conteúdo |
|---|---|
| 1–2 | problema, motivação e modelos escolhidos |
| 3 | setup do ambiente e detecção de dispositivo |
| 4 | os 12 casos de teste (prompt, resposta esperada, tipo de corretor) |
| 5 | corretores determinísticos + testes de sanidade |
| 6 | funções de carga, geração e medição |
| 7 | execução das 24 gerações (log com acerto, latência e tokens) |
| 8 | resultados: tabela-resumo, gráficos e respostas que falharam |
| 9 | conclusão, limitações e próximos passos |

## 5. Resultados

Execução em **CPU** · PyTorch 2.15.0+cpu · decodificação gulosa · 12 tarefas.

| Modelo | Parâmetros | Pesos | Acurácia | Latência média | Throughput |
|---|---|---|---|---|---|
| `Qwen2.5-0.5B` | 494 M | 1.8 GB | **67%** | 2.11 s | 7.3 tok/s |
| `SmolLM2-360M` | 362 M | 1.3 GB | **42%** | 4.33 s | 10.1 tok/s |

**Leitura dos números.** `Qwen2.5-0.5B` acertou 67% das tarefas contra 42% do `SmolLM2-360M` — uma diferença de +25 pontos percentuais, ao custo de 2.11 s vs 4.33 s por resposta.

### Acurácia por categoria

| Categoria | `Qwen2.5-0.5B` | `SmolLM2-360M` |
|---|---|---|
| Aritmética | 33% | 0% |
| Classificação | 67% | 33% |
| Extração | 100% | 100% |
| Formato | 67% | 33% |

**Onde os dois empatam:** extração (100% para os dois). **Onde a diferença aparece:** classificação (67% vs 33%).

![Acurácia por categoria](results/acuracia_por_categoria.png)

![Custo computacional](results/custo_computacional.png)

As falhas se concentram nas categorias de **aritmética** e **formato** — as mais sensíveis a *prompt*. O detalhamento por tarefa (com a resposta de cada modelo) está em [`notebook.ipynb`](notebook.ipynb), seção 8.4, e em [`results/detalhado.csv`](results/detalhado.csv).

## 6. Como reproduzir

```bash
git clone https://github.com/dhiego62/hf-llm-comparison.git
cd hf-llm-comparison

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

Na primeira execução o Hub baixa ~1,7 GB de pesos para `~/.cache/huggingface`.
Tempo total: ~10 min em CPU, ~3 min em GPU. Para regerar a apresentação:

```bash
python tools/make_slides.py     # gera slides.pptx e exporta slides.pdf
```

> **Nota:** o notebook detecta GPU automaticamente (`cuda` se disponível). Os números deste
> README foram obtidos em CPU; em GPU a acurácia é a mesma (decodificação gulosa), mas a
> latência cai bastante.

## 7. Estrutura do repositório

```
.
├── notebook.ipynb          # código + execução + gráficos (entregável principal)
├── slides.pdf              # apresentação de 3 slides
├── slides.pptx             # fonte editável da apresentação
├── results/
│   ├── resumo.json         # métricas agregadas por modelo
│   ├── detalhado.csv       # uma linha por tarefa executada
│   ├── acuracia_por_categoria.png
│   └── custo_computacional.png
├── docs/
│   └── preview.png         # prévia dos 3 slides usada no README
├── tools/
│   ├── build_notebook.py   # gera o notebook a partir das células
│   ├── make_slides.py      # gera o .pptx e exporta o .pdf
│   ├── make_preview.py     # gera a imagem de prévia dos slides
│   └── update_readme.py    # atualiza a seção de resultados deste README
└── requirements.txt
```

## 8. Limitações e próximos passos

**Limitações**

- 12 tarefas medem **tendência**, não superioridade absoluta entre modelos.
- Os corretores são determinísticos: justos e reprodutíveis, mas não avaliam fluência,
  coesão nem estilo.
- Execução em `float32`; quantização (`bitsandbytes`, GGUF) mudaria latência e memória.
- A latência inclui a verbosidade do modelo: quem gera mais tokens demora mais, mesmo com
  throughput maior — o notebook mostra isso explicitamente na seção 8.3.

**Próximos passos**

- Ampliar o conjunto para ~100 tarefas e adicionar intervalo de confiança.
- Comparar as versões quantizadas dos mesmos modelos (perda de qualidade por MB economizado).
- Adicionar um juiz-LLM apenas para fluência, mantendo os corretores determinísticos para
  conteúdo.

## 9. Integrantes

- **Dhiego Ferreira dos Santos** — atividade individual

## 10. Referências

1. HuggingFace Hub — <https://huggingface.co/>
2. Documentação do `transformers` — <https://huggingface.co/docs/transformers>
3. `HuggingFaceTB/SmolLM2-360M-Instruct` — <https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct>
4. `Qwen/Qwen2.5-0.5B-Instruct` — <https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct>
5. ALLAL, L. B. et al. *SmolLM2: When Smol Goes Big — Data-Centric Training of a Small
   Language Model*. 2024. <https://arxiv.org/abs/2502.02737>
6. QWEN TEAM. *Qwen2.5 Technical Report*. 2024. <https://arxiv.org/abs/2412.15115>
7. Chat templating — <https://huggingface.co/docs/transformers/chat_templating>
8. WOLF, T. et al. *Transformers: State-of-the-Art Natural Language Processing*. EMNLP 2020.
