# Offline Chatbot

A local dataset chatbot that lets you query CSV files with natural language.

## What this project contains

- `main.py` — FastAPI backend and SSE chat pipeline
- `config.py` — runtime settings and paths
- `requirements.txt` — Python dependencies
- `models/` — Pydantic request/response schemas
- `core/` — backend business logic
  - `session.py` — manages sessions and rolling history
  - `dataset.py` — loads CSVs, builds typed schema, registers DuckDB
  - `rag.py` — column relevance retrieval powered by embeddings
  - `intent.py` — decides whether the query needs SQL or pure LLM response
  - `sql_generator.py` — converts questions to DuckDB SQL
  - `sql_validator.py` — enforces read-only SQL safety
  - `sql_executor.py` — runs DuckDB and summarizes results
  - `llm.py` — Ollama HTTP client for chat and embeddings
- `prompts/builder.py` — builds the final prompt sent to Ollama
- `frontend/` — static UI shell, styling, and client-side chat flow
- `uploads/` — place CSV datasets here

## How it works

1. The frontend loads available CSV filenames from the backend.
2. The user selects a dataset and asks a question.
3. The backend loads the CSV into DuckDB and builds a column index.
4. The question is classified as `general`, `data_query`, or `analytical`.
5. If needed, relevant columns are retrieved and SQL is generated.
6. Queries are validated and executed against DuckDB.
7. Results are summarized and sent to the LLM prompt.
8. The answer is streamed back to the frontend over SSE.

## Requirements

- Python 3.11+ recommended
- Ollama running locally at `http://localhost:11434`
- CSV datasets placed in `uploads/`

## Quick start

Follow the steps in `setup.md` to install dependencies, run the backend, and open the frontend.
