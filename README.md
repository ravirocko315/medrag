# MedRAG

Safety-gated, fail-closed Medical Retrieval-Augmented Generation service for consumer health information.

## Architecture

Every request to `POST /v1/answer` passes through:

1. **Trusted Policy Headers** (`X-Internal-Token`, `X-Tenant-Id`, optional `X-Emergency-Number`, `X-Allow-Dosing`, `X-Min-Evidence-Tier`). Policy is never accepted from the JSON body.
2. **Deterministic Pre-Screen** (`medrag/nlp/safety.py`): Emergency and self-harm regex floor across the current message and last 2 user turns. Overrides everything.
3. **Query Analyzer** (`medrag/nlp/analyzer.py`): Intent classification, medical synonym expansion, clarification detection, and secondary emergency/self-harm `OR`-gate.
4. **Hybrid Retrieval + Calibration** (`medrag/retrieval/search.py`): MedCPT dense (768-dim) + BM25 sparse prefetch in Qdrant, RRF fusion, MedCPT cross-encoder reranking, and calibrated abstain gate (`medrag/eval/calibration.json`).
5. **Grounded Draft Generator** (`medrag/gen/generator.py`): Generates cited blocks (`summary`, `possible_causes`, `what_to_do` for safe home-care/relief, `red_flags`) strictly from retrieved sources. Medicine recommendations/dosages are blocked by default.
6. **Deterministic + Cross-Family Verifier** (`medrag/verify/verifier.py`): Checks numbers, dosing policy, and age boundaries, then verifies each block with a judge from a different model family. Any unverified block is dropped (fail-closed).

## Quickstart

1. **Start Qdrant:**
   ```powershell
   docker compose up -d
   ```
2. **Ingest MedlinePlus KB (if not already indexed):**
   ```powershell
   .venv\Scripts\python.exe -m medrag.ingest.run --collection med_kb_v1 --promote
   ```
3. **Ensure Ollama models are available:**
   ```powershell
   ollama pull qwen2.5:7b
   ollama pull llama3.1:8b
   ```
4. **Configure environment and start the API:**
   ```powershell
   copy .env.example .env
   .venv\Scripts\uvicorn.exe medrag.api.app:app --host 127.0.0.1 --port 8000
   ```

## Endpoints

| Endpoint | Purpose |
| :--- | :--- |
| `GET /healthz` | Liveness check |
| `GET /readyz` | Readiness check (models loaded + Qdrant zero/NaN vector check) |
| `POST /v1/screen` | Deterministic emergency/self-harm pre-screen only |
| `POST /v1/retrieve` | Pre-screen + hybrid retrieval + calibrated abstain (evidence only) |
| `POST /v1/answer` | Full end-to-end safety-gated RAG pipeline returning `RagResponse` |

## Testing

```powershell
# Full automated test suite
.venv\Scripts\pytest.exe

# Live end-to-end smoke demo (requires Qdrant + Ollama)
.venv\Scripts\python.exe -m scripts.answer_demo
```
