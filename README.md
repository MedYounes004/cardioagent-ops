# CardioAgent Ops

[![MLOps CI/CD](https://github.com/MedYounes004/cardioagent-ops/actions/workflows/mlops-ci-cd.yml/badge.svg)](https://github.com/MedYounes004/cardioagent-ops/actions/workflows/mlops-ci-cd.yml)

CardioAgent Ops is a containerized pipeline for phonocardiogram (PCG) analysis. An uploaded WAV recording is validated by the API gateway, processed by the audio engine, and passed to a multi-agent orchestrator that produces a validated clinical analysis report.

> **Important:** This project is for research and engineering use. It is not a medical device and does not replace evaluation by a qualified clinician.

## Architecture

```text
Client
  |
  v
API Gateway (:8000)
  |-- validates WAV uploads and request size
  |-- serves the browser console at /
  |
  +--> Audio Engine (:8001)
  |      |-- extracts audio features
  |      +-- runs PCG inference
  |
  +--> Agent Orchestrator (:8002)
         |-- Analyst -> Cardiologist -> Auditor
         |-- optional LLM integration
         +-- Sentence Transformers -> Qdrant guideline retrieval
  +--> Vector DB (Qdrant :6333)

MLflow Server (:5000) stores experiment metadata and artifacts.
Ollama-compatible LLM (:11434) is optional and requires an exported model.
```

## Quick start

### Prerequisites

- Docker with Docker Compose
- A WAV-format PCG recording for API testing
- Optional: an OpenAI-compatible or Ollama-compatible LLM endpoint for generated clinical assessment

Start the core stack:

```bash
docker compose up --build api-gateway mlflow-server
```

The gateway is available at <http://localhost:8000>. Open that URL for the browser console, or use the API directly. Stop the stack with:

```bash
docker compose down
```

MLflow is available at <http://localhost:5000>.

Qdrant is available at <http://localhost:6333>. The orchestrator uses it for
guideline retrieval when started through Compose; without `QDRANT_URL`, the
existing no-RAG fallback remains active.

## API usage

Submit a PCG recording to the gateway:

```bash
curl -X POST http://localhost:8000/analyze_pcg \
  -F "file=@recording.wav;type=audio/wav" \
  -F "patient_id=patient-001" \
  -F 'metadata={"source":"clinic-a"}'
```

The response contains the request ID, model prediction and probabilities, risk level, analyst summary, clinical assessment, recommendations, audit result, and safety disclaimer. Only WAV files are accepted; uploads are limited to 25 MiB by default.

Readiness and liveness endpoints:

```bash
curl http://localhost:8000/health/live
curl http://localhost:8000/health/ready
```

The readiness endpoint checks the audio engine and agent orchestrator. Each internal service also exposes `GET /health`.

## Configuration

The following environment variables can be set in the shell or a `.env` file before starting Compose:

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_URL` | empty | Optional LLM endpoint used by the agent orchestrator |
| `LLM_MODEL` | `cardio-qwen` | Model name sent to the LLM endpoint |
| `LLM_TIMEOUT_SECONDS` | `60` | Timeout for requests to the optional LLM |
| `MAX_UPLOAD_BYTES` | `26214400` | Gateway upload limit |
| `DOWNSTREAM_TIMEOUT_SECONDS` | `60` | Gateway timeout for internal requests |
| `HEALTH_TIMEOUT_SECONDS` | `5` | Gateway dependency health-check timeout |
| `ALLOWED_ORIGINS` | `*` | Comma-separated CORS origins |
| `SERVICE_VERSION` | `1.0.0` | Version reported by the gateway and orchestrator |
| `QDRANT_URL` | `http://vector-db:6333` | Qdrant endpoint; override to use a different service |
| `QDRANT_COLLECTION` | `esc_guidelines` | Qdrant collection used by the orchestrator and ingest tool |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Sentence Transformers model used for indexing and search |

The gateway's internal service URLs can also be overridden with `AUDIO_ENGINE_URL` and `ORCHESTRATOR_URL`.

To connect the optional Ollama service, set `LLM_URL` before starting the stack:

```bash
LLM_URL=http://llm-server:11434 docker compose up --build api-gateway mlflow-server llm-server
```

The fine-tuned Ollama model is not included in the repository. Add the exported
`model-q4_k_m.gguf` and `Modelfile` under `llm-server/gguf/` before building the
`llm-server` image.

## Model training

The PCG benchmark and training pipeline runs from `audio-engine/`. Install the
training extras and execute the benchmark with a directory containing the PCG
recordings:

```bash
cd audio-engine
pip install -r requirements-train.txt
python -m training.train_benchmark --data-dir /path/to/pcg-data
```

The benchmark caches extracted features, evaluates candidate models with
per-recording metrics, and logs runs to MLflow. Start the MLflow service first
if you want to use the local tracking server:

```bash
docker compose up -d mlflow-server
```

Set `MLFLOW_TRACKING_URI=http://localhost:5000` or pass
`--tracking-uri http://localhost:5000`. See
[`audio-engine/training/README.md`](audio-engine/training/README.md) for fold
sources and additional benchmark options.

## LLM fine-tuning

The optional instruction-tuning pipeline generates a synthetic cardiac dataset,
fine-tunes a Qwen or Llama-compatible model with QLoRA, exports GGUF, and creates
an Ollama `Modelfile`. It requires a GPU-capable environment and does not bundle
licensed clinical data or model weights.

```bash
cd llm_finetuning
pip install -r requirements.txt

python scripts/build_dataset.py --output-dir data
python scripts/train_qlora.py --config configs/training_config.yaml
python scripts/export_gguf.py \
  --model-dir outputs/qwen2.5-7b-cardio-qlora/final \
  --output-dir outputs/gguf \
  --merge-lora
```

Copy `outputs/gguf/model-q4_k_m.gguf` and `outputs/gguf/Modelfile` into
`llm-server/gguf/`, then build and start the local LLM:

```bash
LLM_URL=http://llm-server:11434 docker compose up --build llm-server agent-orchestrator
```

Review all synthetic and external training material with qualified clinicians
before using it beyond research and engineering evaluation.

## Guideline RAG

The `agent-orchestrator/rag_engine` package extracts PDF pages and reads UTF-8
Markdown/text files, chunks them with overlap, embeds them with Sentence
Transformers, and upserts the vectors and source metadata into Qdrant. Supply
ESC guideline documents that you are authorized to use; the repository does
not bundle ESC source material. Scanned PDFs without an embedded text layer
require OCR before ingestion.

After starting the stack, install the RAG dependencies and index your source
files from the orchestrator directory:

```bash
docker compose up -d vector-db
cd agent-orchestrator
pip install -r requirements-rag.txt
python -m rag_engine.ingest "C:\path\to\esc-guidelines" --url http://localhost:6333
```

Ingestion accepts `.pdf`, `.md`, and `.txt` files. Set `QDRANT_COLLECTION` or
`EMBEDDING_MODEL` to use non-default values; use the same embedding model for
both indexing and retrieval.

The RAG CI job runs unit tests and reports hit-rate@1 using a small synthetic
topic corpus (not clinical guidance), requiring at least 80% of evaluation
queries to return a passage from an expected source. To run that evaluation
locally, start Qdrant, ingest the fixtures, then run:

```bash
cd agent-orchestrator
python -m rag_engine.ingest rag_engine/evaluation/corpus --url http://localhost:6333 --collection cardioagent-rag-ci
python -m rag_engine.evaluate --queries rag_engine/evaluation/queries.json --url http://localhost:6333 --collection cardioagent-rag-ci --k 1
```

## Development and testing

Run unit tests for an individual service from its directory after installing its requirements:

```bash
cd api-gateway
pip install -r requirements-dev.txt
pytest
```

Repeat for `audio-engine` and `agent-orchestrator`. The integration tests require the Docker stack:

```bash
docker compose up --build -d
pytest integration_tests
docker compose down
```

Set `GATEWAY_URL` when the gateway is running at a non-default address:

```bash
GATEWAY_URL=http://localhost:8000 pytest integration_tests
```

## Repository layout

```text
api-gateway/         Public FastAPI API and browser console
audio-engine/        WAV validation, feature extraction, and inference
agent-orchestrator/  Analyst, Cardiologist, and Auditor workflow
mlflow-server/       Local MLflow tracking and artifact service
integration_tests/   End-to-end pipeline tests
llm-server/          Optional Ollama model server
llm_finetuning/      QLoRA dataset, training, and GGUF export pipeline
docker-compose.yml   Local multi-service deployment
```
