# Medical Chatbot (RAG + Flask)

End-to-end starter codebase for a medical information chatbot using Retrieval-Augmented Generation (RAG).

## What this project includes

- Flask web app (`/` UI + `/api/chat` endpoint)
- Modular backend (`app/services`, `app/template.py`)
- Document ingestion from `data/*.pdf` and `data/*.txt`
- Hugging Face open-model embeddings and answer generation
- Local FAISS vector index persisted under `.vector_cache\`
- Automated tests with `pytest`

## Project structure

- `run.py` - Flask entrypoint
- `app/__init__.py` - app factory and dependency wiring
- `app/routes.py` - API and UI routes
- `app/template.py` - prompt template used by the generation layer
- `app/services/` - loaders, embedder, vector store, llm, rag chain
- `scripts/demo_cli.py` - tiny CLI runner
- `scripts/evaluate_rag.py` - offline RAG evaluation runner
- `tests/` - basic test harness

## Quick start

1) Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

2) Configure the Hugging Face open models:

```env
EMBEDDING_PROVIDER=hf
HF_EMBED_MODEL=intfloat/e5-small-v2
HF_EMBED_DEVICE=cpu
LLM_PROVIDER=hf_api
HF_LLM_MODEL=microsoft/Phi-3-mini-4k-instruct
HF_API_TOKEN=hf_your_token_here
```

Answer generation uses the hosted Hugging Face Inference API, so the large language model is not downloaded locally. Create a token at `https://huggingface.co/settings/tokens` and put it in `.env`.

3) Optional: copy environment template:

```powershell
Copy-Item .env.example .env
```

3) Add your medical PDFs to the `data/` folder:

```powershell
# Place your Gale Encyclopedia or other medical PDFs here
data/gale_medicine.pdf
data/medical_reference.pdf
```

4) Run the web app (first run indexes PDFs and builds the FAISS index):

```powershell
python run.py
```

5) Open browser and test:

- `http://127.0.0.1:5000`

## Vector store

The project now uses a **local FAISS index** as its persistent vector store.

- Default setting: `VECTOR_STORE=faiss`
- Compatibility aliases still accepted: `VECTOR_STORE=persistent` and `VECTOR_STORE=local`
- Cached artifacts are stored in:
  - `.vector_cache\faiss.index`
  - `.vector_cache\texts.json`

## Filesystem MCP (runtime + consented ingestion)

The app supports an optional filesystem MCP path for two workflows:

- **Runtime MCP retrieval**: include selected file paths during question answering.
- **Consent-gated ingestion**: preview files and ingest approved files into FAISS only after explicit confirmation.

Set environment variables in `.env`:

```env
MCP_FILESYSTEM_ENABLED=true
MCP_ALLOWED_ROOTS=C:\data\medical,C:\knowledge_base
MCP_RUNTIME_MAX_FILES=3
MCP_RUNTIME_MAX_CHARS_PER_FILE=2200
MCP_INGESTION_MAX_FILES=40
MCP_INGESTION_MAX_CHARS_PER_FILE=200000
```

Security boundaries:

- Paths are restricted to `MCP_ALLOWED_ROOTS`.
- Runtime reads are capped by file-count and character limits.
- Ingestion requires explicit confirmation in UI and API (`confirm=true`).

## Indexing behavior

- Documents are indexed once into the local FAISS cache and reused across restarts.
- If cached vectors already exist, app startup skips re-embedding and re-indexing.
- Ingested MCP files append to the existing FAISS index.

### Re-index documents

If you add new PDFs to `data/` or want to rebuild the local FAISS index:

```powershell
python scripts/reindex.py
```

## Retrieval notes

- FAISS stores the local vector index; Hugging Face models generate embeddings and answers.
- Retrieval quality depends on the embedding model configured above.

## Agentic web fallback (Firecrawl)

The chat pipeline supports an agentic fallback path:

1. Retrieve from local FAISS (PDF/TXT corpus).
2. Check top FAISS score.
3. If score is low, call Firecrawl search and merge web evidence with local chunks.

Set environment variables in `.env`:

```env
FIRECRAWL_ENABLED=true
FIRECRAWL_API_KEY=fc-xxxxxxxx
FIRECRAWL_BASE_URL=https://api.firecrawl.dev
FIRECRAWL_TOP_K=3
FIRECRAWL_MAX_CHARS_PER_RESULT=2200
FIRECRAWL_MIN_FAISS_SCORE=0.55
FIRECRAWL_ALLOWED_DOMAINS=who.int,cdc.gov,mayoclinic.org
```

Per request (`/api/chat`):

- `use_web_search` (default `true`): allows fallback
- `force_web_search` (default `false`): always trigger Firecrawl when enabled

## Troubleshooting

### SSL Certificate Verification Error?

**Error message:**
```
[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed
```

**Cause:** Corporate proxy, antivirus, or firewall intercepting HTTPS

**Solutions:**
1. Confirm the Hugging Face model files can be downloaded on the first run
2. Ensure the configured Hugging Face models fit available memory

## Run tests

```powershell
python -m pytest -q
```

## Evaluate RAG quality

Use the built-in evaluator to score retrieval + answer quality on a fixed dataset.

### 1) Prepare an evaluation set

- Starter file: `data/evals/sample_eval_set.jsonl`
- Supported formats: `.jsonl` (one JSON object per line) or `.json` (list of objects)

Each row supports:

```json
{
  "id": "optional-case-id",
  "question": "What are common symptoms of hypertension?",
  "ground_truth": "Common symptoms include headache and dizziness.",
  "must_include": ["headache", "dizziness"],
  "use_web_search": false,
  "force_web_search": false,
  "use_runtime_mcp": false,
  "runtime_paths": []
}
```

### 2) Run evaluation

```powershell
python scripts/evaluate_rag.py --dataset data/evals/sample_eval_set.jsonl
```

Optional thresholds and output path:

```powershell
python scripts/evaluate_rag.py `
  --dataset data/evals/sample_eval_set.jsonl `
  --output data/evals/latest_results.json `
  --min-answer-relevancy 0.75 `
  --min-faithfulness 0.80 `
  --min-context-recall 0.70
```

The script writes a JSON report and exits with non-zero status when thresholds fail (CI friendly).

## Important note

This application is for educational medical information retrieval and not for diagnosis or clinical decision-making.
