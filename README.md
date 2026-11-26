# torchrag — Cloud-native RAG platform on PyTorch

[![CI](https://github.com/ignacioEDiaz/torchrag-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/ignacioEDiaz/torchrag-platform/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)

A production-style **Retrieval-Augmented Generation** service: upload documents,
ask questions, get answers with **source citations**. It is built to show the
whole stack an AI data engineer works with:

| Area | What's inside |
|---|---|
| **Data pipeline** | Async ingestion: object storage → queue → workers → extract / clean / chunk → embed → vector DB. Idempotent, retried, instrumented per stage. |
| **PyTorch** | Custom transformer bi-encoder (mean pooling, length-bucketed batching, AMP), exact `torch.matmul` vector search, cross-encoder re-ranker, **contrastive fine-tuning** (InfoNCE, in-batch negatives) with a hand-written training loop. |
| **LLMs & RAG** | Grounded prompting with citations, streaming answers over **SSE**, pluggable generators: Claude (Anthropic API), a local HF model, or an offline extractive baseline. |
| **Backend & cloud** | FastAPI, Redis + RQ workers, S3 / MinIO, Qdrant, Docker multi-stage image, docker-compose stack, Kubernetes manifests (probes, HPA, non-root). |
| **Good practices** | Typed config (12-factor), Protocol-based ports & adapters, structured JSON logs with request ids, Prometheus metrics, 50+ tests, ruff + mypy, GitHub Actions CI, pre-commit. |

---

## Architecture

```mermaid
flowchart LR
    C[Client] -->|POST /v1/documents| API[FastAPI]
    API -->|raw bytes| S3[(S3 / MinIO)]
    API -->|enqueue job| Q[(Redis queue)]
    Q --> W1[Worker 1]
    Q --> W2[Worker N]
    W1 & W2 -->|download| S3
    W1 & W2 -->|extract · chunk · embed<br/>PyTorch encoder| V[(Qdrant)]
    C -->|POST /v1/query| API
    API -->|embed query + top-k| V
    API -->|optional rerank<br/>cross-encoder| API
    API -->|grounded prompt| LLM[Claude / local LLM]
    API -->|answer + citations<br/>JSON or SSE stream| C
    API -.->|/metrics| P[Prometheus]
```

**Why this design**

- **The API never blocks on ML work.** Uploads are written to object storage and
  handed to a queue; `202 Accepted` comes back in milliseconds. Workers scale
  independently (`docker compose up --scale worker=4`, or KEDA on queue depth).
- **Idempotent ingestion.** Chunk ids are a hash of `(document_id, index)` and
  old vectors are deleted before writing, so a retried job never duplicates data.
- **Ports & adapters.** Business logic depends on small `Protocol`s
  (`Embedder`, `VectorStore`, `ObjectStore`, `JobQueue`, `LLM`). Every backend
  is swapped through config, and tests run the full system with in-memory
  adapters — no Docker, no network, no API keys.

## Project layout

```
src/torchrag/
├── api/            FastAPI app, routes, schemas, middleware (request id, metrics)
├── ingestion/      loaders (txt/md/pdf), recursive chunker, pipeline
├── embeddings/     Transformer bi-encoder (PyTorch), hashing embedder, pooling
├── retrieval/      Torch + Qdrant vector stores, cross-encoder reranker, retriever
├── llm/            Claude adapter, local HF generator, extractive baseline
├── rag/            prompt construction + RAG service (sync and streaming)
├── storage/        S3 / local object stores
├── queueing/       Redis (RQ) and inline job queues, task entry points
├── training/       InfoNCE loss, BiEncoder, training loop, fine-tune CLI
├── evaluation/     recall@k, MRR
├── container.py    composition root (dependency injection)
├── config.py       pydantic-settings, all env-driven
└── worker.py       RQ worker entry point
deploy/k8s/         Deployments, Service, HPA, ConfigMap
tests/              unit + API integration tests
```

## Quickstart

### 1. Zero-infra local mode (30 seconds)

Everything in-process: hashing embedder, in-memory vector store, inline queue.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
uvicorn torchrag.api.main:create_app --factory --reload
```

Open http://localhost:8000/docs for the interactive OpenAPI UI.

### 2. Full cloud-native stack with Docker

```bash
cp .env.example .env            # optionally set ANTHROPIC_API_KEY and TORCHRAG_LLM_BACKEND=anthropic
docker compose up --build --scale worker=2
```

Services: API `:8000`, Qdrant `:6333`, MinIO console `:9001`, Redis.
The stack uses a real transformer encoder (`all-MiniLM-L6-v2`) by default.

### 3. Try it

```bash
# upload (returns 202 + job id)
curl -F "file=@data/sample/cloud_native_rag.md" localhost:8000/v1/documents

# poll the job
curl localhost:8000/v1/jobs/<job_id>

# ask a question
curl -X POST localhost:8000/v1/query -H "content-type: application/json" \
     -d '{"question": "Why does the API return 202 on upload?", "top_k": 4}'

# stream the answer token by token (Server-Sent Events)
curl -N -X POST localhost:8000/v1/query/stream -H "content-type: application/json" \
     -d '{"question": "Where are embeddings stored?"}'
```

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/v1/documents` | Upload `.txt` / `.md` / `.pdf` (multipart). Returns `202` + `job_id`. |
| `GET` | `/v1/jobs/{job_id}` | Ingestion status: `queued`, `started`, `finished`, `failed` (+ result / error). |
| `DELETE` | `/v1/documents/{document_id}` | Remove a document's vectors. |
| `POST` | `/v1/query` | `{question, top_k?, document_id?}` → answer + cited sources. |
| `POST` | `/v1/query/stream` | Same, as SSE: `sources` → `token`* → `done`. |
| `GET` | `/healthz`, `/readyz` | Liveness / readiness (checks vector store + queue). |
| `GET` | `/metrics` | Prometheus metrics (HTTP, ingestion, per-stage latency). |

## Fine-tuning the retriever (PyTorch)

Off-the-shelf embeddings are often weak on domain jargon. `torchrag.training`
fine-tunes any HF encoder on `(query, passage)` pairs with a contrastive
**InfoNCE** loss using in-batch negatives — each batch of *B* pairs gives every
query *B − 1* negatives for free.

The training loop is plain PyTorch (no Trainer abstraction) and includes AdamW
with decoupled weight decay, linear warmup/decay, gradient accumulation and
clipping, CUDA mixed precision with `GradScaler`, seeding, per-epoch
**recall@k / MRR** evaluation and best-checkpoint saving.

```bash
python -m torchrag.training.finetune \
  --train data/sample/train_pairs.jsonl \
  --eval  data/sample/eval_pairs.jsonl \
  --base-model sentence-transformers/all-MiniLM-L6-v2 \
  --output checkpoints/minilm-domain --epochs 3 --batch-size 16

# serve the fine-tuned model — it's saved in HF format
TORCHRAG_EMBEDDING_BACKEND=hf TORCHRAG_EMBEDDING_MODEL=checkpoints/minilm-domain \
  uvicorn torchrag.api.main:create_app --factory
```

## Configuration

All settings live in [`config.py`](src/torchrag/config.py) and are read from
`TORCHRAG_*` environment variables (or `.env`). The main switches:

| Variable | Values | Default |
|---|---|---|
| `TORCHRAG_EMBEDDING_BACKEND` | `hf`, `hashing` | `hashing` |
| `TORCHRAG_EMBEDDING_MODEL` | any HF encoder or local path | `all-MiniLM-L6-v2` |
| `TORCHRAG_VECTOR_BACKEND` | `qdrant`, `memory` | `memory` |
| `TORCHRAG_STORAGE_BACKEND` | `s3`, `local` | `local` |
| `TORCHRAG_QUEUE_BACKEND` | `redis`, `inline` | `inline` |
| `TORCHRAG_LLM_BACKEND` | `anthropic`, `hf_local`, `extractive` | `extractive` |
| `TORCHRAG_RERANKER_MODEL` | e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2` | off |
| `TORCHRAG_DEVICE` | `auto`, `cpu`, `cuda`, `mps` | `auto` |

Secrets (`ANTHROPIC_API_KEY`, AWS credentials) are never stored in config files:
they come from the environment, Kubernetes Secrets, or IAM roles (IRSA).

## Deploying to Kubernetes

```bash
kubectl create secret generic torchrag-secrets --from-literal=ANTHROPIC_API_KEY=...
kubectl apply -f deploy/k8s/
```

The manifests define API and worker Deployments with startup/liveness/readiness
probes, resource requests/limits, non-root security context, a
HorizontalPodAutoscaler for the API, and graceful shutdown for workers.

## Development

```bash
make install     # venv deps + pre-commit hooks
make lint        # ruff check + ruff format --check + mypy
make test        # pytest with coverage
make up          # docker compose stack
```

CI (GitHub Actions) runs lint, type-checking, tests with coverage and a Docker
build on every push and pull request.

## Roadmap

- Hybrid search (BM25 + dense) with reciprocal rank fusion
- RAG answer evaluation (faithfulness / answer relevance) in CI
- OpenTelemetry tracing across API → queue → worker
- Terraform module for AWS (EKS, S3, ElastiCache)

## License

MIT
