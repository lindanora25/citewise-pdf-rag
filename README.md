# CiteWise: Local LLM PDF Q&A with Page Citations

CiteWise is a **local-first** PDF assistant that lets you **ask questions**, **generate summaries**, and inspect **retrieved evidence + page citations**—without relying on paid hosted LLM APIs.

- **Local LLM inference** via **Ollama** (`llama3.1`)
- **RAG** over PDFs (chunk → embed → retrieve → answer)
- **Page citations** + **retrieved evidence preview** in the UI
- **Evaluation harness** with: **pass@1**, **citation hit-rate**, **latency**, and **unknown_accuracy** (abstention)

> Built as a portfolio-ready, reproducible replacement for hosted lab environments (e.g., Watson labs): measurable, demo-friendly, and easy to run.

---

## Recruiter TL;DR

- **What it is:** A **local-first PDF RAG assistant** (Q&A + summarization) with **page citations** and **retrieved evidence preview**.
- **Why it matters:** Designed to **reduce hallucinations**—includes an evaluation harness + **abstention (“I don’t know”) metric** for unanswerable questions.
- **Proof it works:** Achieved **100% pass@1 + 100% citation hit-rate** on two eval sets, plus **100% unknown_accuracy** on an unanswerable set (see **Results**).

**Run it locally**

````bash
ollama pull llama3.1
pip install -r requirements.txt
GRADIO_SHARE=1 python app.py

---

## Demo

**Q&A with citations + retrieved evidence**
![CiteWise Q&A Demo](docs/demo_qa.gif)

**Summarization with page citations**
![CiteWise Summary Demo](docs/demo_summary.gif)

---

## Tech stack

- **UI:** Gradio
- **RAG:** LangChain (core + community) with lightweight prompt wiring (avoids fragile `langchain.chains` imports)
- **Vector DB:** Chroma (persistent)
- **Embeddings:** sentence-transformers (MiniLM)
- **LLM runtime:** Ollama
- **Model:** `llama3.1`

---

## Architecture

```flowchart LR
  A[PDF Upload] --> B[Load PDF]
  B --> C[Chunk Text]
  C --> D[Embed Chunks]
  D --> E[(Chroma Vector Store)]
  E --> F[Retrieve Top K]
  F --> G[Ollama LLM]
  G --> H[Answer or Summary]
  H --> I[Page Citations]
  F --> J[Evidence Preview]
-> I[Evidence Preview (top chunks)]
````

---

## Repo structure

```
citewise-pdf-rag/
├─ app.py
├─ docs/
│  ├─ demo_qa.gif
│  └─ demo_summary.gif
├─ src/
│  └─ rag.py
├─ scripts/
│  ├─ build_sample_pdf.py
│  └─ evaluate.py
├─ data/
│  ├─ sample_pdfs/
│  │  ├─ acme_handbook_sample.pdf
│  │  └─ Attention_is_all_you_need.pdf
│  └─ eval/
│     ├─ eval_set.jsonl
│     ├─ attention_eval.jsonl
│     └─ unanswerable_transformer.jsonl
├─ requirements.txt
├─ Dockerfile
├─ docker-compose.yml
└─ README.md
```

---

## Quickstart (local)

### 1) Install Ollama + pull a model

Install Ollama, then:

```bash
ollama pull llama3.1
```

### 2) Install Python deps

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install -r requirements.txt
```

### 3) Persist the Chroma index (recommended)

This makes repeat Q&A and evaluation **much faster** (no repeated embedding).

```bash
export CHROMA_PERSIST_DIR=./chroma_store
mkdir -p ./chroma_store
```

### 4) Run the app

```bash
python app.py
```

Gradio will print the local URL.  
If you want a public share link:

```bash
GRADIO_SHARE=1 python app.py
```

**Port notes**

- The app can auto-pick a free port (recommended for Colab).
- To force a port: `PORT=7861 python app.py`

---

## Quickstart (Docker Compose)

This runs **two containers**:

1. `ollama/ollama` on port `11434`
2. the Gradio app on port `7860`

```bash
docker compose up --build
```

First time only (download model into the Ollama container):

```bash
docker exec -it ollama ollama pull llama3.1
```

Open: http://127.0.0.1:7860

---

## Evaluation (recruiter-friendly)

Eval sets are **document-specific**. (Don’t evaluate a research paper using a retail-policy eval set.)

### Retail sample PDF

```bash
python -m scripts.evaluate \
  --pdf data/sample_pdfs/acme_handbook_sample.pdf \
  --eval data/eval/eval_set.jsonl \
  --model llama3.1 \
  --base_url http://127.0.0.1:11434 \
  --temperature 0.0
```

### Research paper (Attention Is All You Need)

```bash
python -m scripts.evaluate \
  --pdf data/sample_pdfs/Attention_is_all_you_need.pdf \
  --eval data/eval/attention_eval.jsonl \
  --model llama3.1 \
  --base_url http://127.0.0.1:11434 \
  --temperature 0.0
```

### Reliability eval (Unknown Accuracy / abstention)

Measures how often the assistant **correctly refuses** (“I don’t know”) when the PDF does **not** contain the answer.

```bash
python -m scripts.evaluate \
  --pdf data/sample_pdfs/Attention_is_all_you_need.pdf \
  --eval data/eval/unanswerable_transformer.jsonl \
  --model llama3.1 \
  --base_url http://127.0.0.1:11434 \
  --temperature 0.0
```

---

## Results

All results below are measured using the included evaluation harness with:

- **cached Chroma index**
- `keep_alive="1h"` and capped generation (`num_predict=128`)

|    Model | Document                      | pass@1 | citation hit-rate | avg latency |
| -------: | ----------------------------- | :----: | :---------------: | :---------: |
| llama3.1 | acme_handbook_sample.pdf      |  100%  |       100%        |    1.43s    |
| llama3.1 | Attention_is_all_you_need.pdf |  100%  |       100%        |    1.12s    |

### Reliability: Unknown Accuracy (Abstention)

**Unanswerable eval set (Transformer paper):**

- **unknown_accuracy:** 100% (2/2)
- **avg latency:** 2.80s

**Metric definitions**

- **pass@1:** conservative keyword-based correctness check against an eval set.
- **citation hit-rate:** whether retrieved pages align with expected pages (no penalty when pages aren’t specified).
- **avg latency:** end-to-end time per query (retrieval + generation).
- **unknown_accuracy:** how often the assistant correctly says “I don’t know” for unanswerable questions.

---

## Google Colab (fresh runtime) — steps I used

> Colab is great for testing (ephemeral sessions). For a long-lived demo, run locally or via Docker.

```bash
# 1) Install deps
pip install -r requirements.txt

# 2) Persist Chroma on Colab local disk (faster than Google Drive)
export CHROMA_PERSIST_DIR=/content/chroma_store
mkdir -p /content/chroma_store

# 3) Install Ollama
curl -fsSL https://ollama.com/install.sh | sh
export PATH="/usr/local/bin:$PATH"
hash -r
ollama --version

# 4) Start Ollama + confirm it responds
nohup ollama serve > ollama.log 2>&1 &
for i in {1..30}; do
  curl -s http://127.0.0.1:11434/api/version && break
  sleep 1
done

# 5) Pull the model
ollama pull llama3.1

# 6) Pre-build index (optional but recommended)
python -c "from src.rag import build_retriever; build_retriever('data/sample_pdfs/Attention_is_all_you_need.pdf'); print('INDEX READY')"

# 7) Warm the LLM (keeps it loaded)
python - <<'PY'
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage

llm = ChatOllama(
    model="llama3.1",
    base_url="http://127.0.0.1:11434",
    temperature=0.0,
    num_predict=16,
    keep_alive="1h",
)
print(llm.invoke([HumanMessage(content="Reply exactly: READY")]).content)
PY

# 8) Run evaluation (example: retail sample)
python -m scripts.evaluate \
  --pdf data/sample_pdfs/acme_handbook_sample.pdf \
  --eval data/eval/eval_set.jsonl \
  --model llama3.1 \
  --base_url http://127.0.0.1:11434 \
  --temperature 0.0

# 9) Run the UI with a public link
GRADIO_SHARE=1 python app.py
```

---

## Engineering highlights (what I learned)

- **Persistent indexing + caching:** Avoided repeated embedding by persisting Chroma per-PDF fingerprint and reloading indexes for fast re-runs.
- **Grounded answers with citations:** Returned answers alongside **page-level citations**, plus an optional **evidence preview** of retrieved chunks.
- **Evaluation beyond “it works”:** Built a lightweight eval harness measuring **pass@1**, **citation hit-rate**, **latency**, and **unknown_accuracy** (abstention reliability).

---

## Limitations

- **Retrieval-based summaries:** summarization uses retrieved chunks (top-k), not guaranteed to cover every section of very long PDFs.
- **Chunking artifacts:** fixed-size chunking can split equations/definitions mid-thought.
- **Hallucinations are still possible:** if retrieval misses the right chunk, the model may guess (prompts are designed to reduce this).
- **No OCR:** scanned/image PDFs won’t work well without an OCR step.
- **Prompt injection risk:** malicious PDFs can attempt to override instructions (classic RAG security issue).

---

## Roadmap

- [ ] Show exact supporting snippets (quote-level evidence) next to citations
- [ ] Add reranking (cross-encoder) for higher retrieval accuracy
- [ ] OCR pipeline for scanned PDFs
- [ ] Multi-document library + metadata filtering
- [ ] Optional API mode (FastAPI) in addition to UI

---

## Troubleshooting (Colab / fast fixes)

If you see import errors like `No module named 'langchain.chains'`, reinstall deps:

```bash
pip install -U pip
pip uninstall -y langchain || true
pip install -r requirements.txt
```

This repo intentionally avoids LangChain's `chains` modules to reduce version friction.
