# AI Driven MAS for End-to-End Data Analytics

Local CSV analytics application using FastAPI, LangGraph, Ollama, and React.

The application runs six analytics agents in a fixed sequence over shared state. The default local language model is `qwen3:4b`; deterministic fallbacks are used when Ollama or the model is unavailable.

## Project Layout

```text
backend/
  app/
    agents/          # Six analytics agents and graph runner
    api/             # FastAPI routes
    core/            # Settings and shared helpers
    llm/             # Ollama client
    dataset_store.py # Local CSV storage and profiling
    main.py          # FastAPI app
  requirements.txt
frontend/
  src/
    components/
    services/
    App.jsx
  package.json
scripts/
  check_ollama.ps1  # Ollama availability check
```

## Demo Video

[Watch the project demo video on Google Drive](https://drive.google.com/drive/folders/154fllbEHOgP_k8KJYde2BVuvkPQKTRtB?usp=drive_link)

## Quick Start

### First-time setup

Install Python, Node.js, and Ollama. From the project root, prepare the local environments:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cd ..\frontend
npm ci
ollama pull qwen3:4b
```

The launcher serves Ollama on `127.0.0.1:11435`. It uses Ollama's configured model directory by default. Set `MAS_OLLAMA_MODELS_DIR` before launching only if you need a custom directory.

### One-Click Launch

On Windows, start Ollama, FastAPI, and the React frontend together by double-clicking:

```text
start_project.bat
```

The launcher requires the prepared `backend/.venv` and `frontend/node_modules` folders. It opens service windows and the dashboard:

- Ollama on `127.0.0.1:11435`
- FastAPI on `127.0.0.1:8000`
- React UI on `http://localhost:5173`

### Backend

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --port 8000
```

### Frontend

```powershell
cd frontend
npm run dev
```

Open the Vite URL printed by npm, usually `http://localhost:5173`.

## Implemented Workflow

The compiled LangGraph executes these six nodes in order:

1. **Data Preprocessing** profiles the uploaded CSV and prepares a bounded sample for modeling.
2. **Model Selection and Training** infers the task, prepares features, and selects among fixed candidate models using validation data.
3. **Model Evaluation** presents the computed model metrics.
4. **Visualization** creates data and model plots and provides chart recommendations.
5. **Insight** produces rule-based findings from the computed profile and model results.
6. **Report Generation** drafts a report with Ollama when available, otherwise uses deterministic fallback text.

The agents are sequential nodes, not independent services running in parallel. They read and update shared in-memory state. The `/stream` endpoint emits one progress event per completed agent, followed by the final state. The graph does not implement persistent checkpointing, conditional routing, or graph-level retries; bounded retries are limited to LLM calls.

## API

- `GET /health` checks whether the backend is responding.
- `GET /api/ollama/status` reports local Ollama and model availability.
- `POST /api/analytics/upload` uploads a CSV and returns its dataset identifier.
- `POST /api/analytics/run` runs the full workflow and returns the final state.
- `GET /api/analytics/stream` streams agent progress using Server-Sent Events. Supply the question and, after upload, the dataset identifier as query parameters.

## Tests

From the project root, after installing the backend dependencies:

```powershell
backend\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

The latest full-suite run completed with 14 tests passing. On the restricted execution environment, Python's Windows asyncio event-loop setup stalled before an async test began; the same tests passed in a normal PowerShell process. No firewall or security settings were changed.

## Benchmark Snapshot

The matched benchmark uses five datasets, five seeds, and four methods (100 completed method/split rows). It uses the same outer splits and final training rows across methods. The selector and FLAML use different estimator pools. FLAML's 8 s and 60 s budgets apply to search only; its explicit final refit is timed separately. All 30 Logistic Regression fits converged, although each emitted an `OptimizeWarning` about the `iprint` solver option. Results are descriptive and do not establish statistical significance. Values below are the primary test metric, mean +/- sample standard deviation over five runs. Accuracy is shown for classification datasets and R^2 for regression datasets.

| Dataset | Metric | Dummy | Proposed selector | FLAML (8 s) | FLAML (60 s) |
|---|---|---:|---:|---:|---:|
| WDBC | Accuracy | 0.6035 +/- 0.0325 | 0.9825 +/- 0.0062 | 0.9596 +/- 0.0147 | 0.9632 +/- 0.0157 |
| Wine | Accuracy | 0.3389 +/- 0.0865 | 0.9778 +/- 0.0232 | 0.9500 +/- 0.0569 | 0.9389 +/- 0.0745 |
| Iris | Accuracy | 0.2232 +/- 0.0604 | 0.9277 +/- 0.0538 | 0.9013 +/- 0.0524 | 0.9013 +/- 0.0524 |
| Diabetes | R^2 | -0.0124 +/- 0.0094 | 0.4687 +/- 0.0853 | 0.3551 +/- 0.0697 | 0.3645 +/- 0.0696 |
| California Housing | R^2 | -0.0006 +/- 0.0009 | 0.8093 +/- 0.0047 | 0.8517 +/- 0.0082 | 0.8592 +/- 0.0071 |

The selector has the higher mean primary score than FLAML on WDBC, Wine, Iris, and Diabetes; FLAML has the higher mean on California Housing. The final run files, detailed metrics, error-bar chart, validation summary, and old-versus-new comparison are stored under `revision/results/run_camera_ready_matched_20261129/`. One Iris/seed-17/FLAML-60-second attempt failed with an `OverflowError`; a same-protocol recovery completed and is used in the final files. The cause of the original error is not verified.

## Ollama Model

The target model is:

```text
qwen3:4b
```

You can postpone downloading it. The backend still starts and exposes:

- `GET /health`
- `GET /api/ollama/status`
- `POST /api/analytics/upload`
- `POST /api/analytics/run`
- `GET /api/analytics/stream`

When you are ready:

```powershell
ollama pull qwen3:4b
```

## Notes

- Ollama prompts are capped to keep the local model stable.
- The server uses SSE streaming so the UI receives agent progress live.
- If Ollama or the configured model is unavailable, agents use local fallback summaries instead of failing the whole workflow.
- Uploaded datasets, generated charts, and local environment files are ignored by Git. Revision experiment outputs may contain large or sensitive artifacts; review them before committing or sharing.
