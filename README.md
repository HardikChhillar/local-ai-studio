# Local AI Studio

A local-first AI app: chat and agents on your own machine, document search, and a construction BOQ assistant.

## What it does
- Chat and agent mode with DeepSeek-R1 through Ollama and LangChain
- Answers from your PDFs and text files (retrieval-augmented generation)
- BOQ quantities and costs worked out by plain code, not by the model
- Image (Qwen-Image via ComfyUI) and video (MiniMax, off by default) adapters

## How it fits together
    Streamlit UI -> FastAPI -> model router -> Ollama / ComfyUI / MiniMax
                            -> tools (calculator, units, BOQ)
                            -> retrieval (chunks, embeddings, vector search)

## Quick start (Python 3.12, plus Ollama for chat)
    python3.12 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    ollama pull deepseek-r1:1.5b
    cp .env.example .env
    uvicorn app.main:app --port 8000          # terminal 1
    streamlit run app/ui/streamlit_app.py     # terminal 2, then open http://localhost:8501

The BOQ tab works without Ollama. All rates in it are made-up samples.

![Chat tab](docs/screenshots/chat.png)

## Why this stack
| Choice | Reason |
|---|---|
| Ollama | Chat runs locally and free |
| FastAPI + Streamlit | A testable API with a quick UI on top |
| Deterministic BOQ tools | Costs must not be guessed by a model |

## Tests and limitations
`pytest -q`: 66 passed on 29 December 2026 with Ollama running (without it, the 2 Ollama tests are skipped).

- Python 3.11 does not work: the pinned NumPy needs 3.12.
- Image and video generation are untested; the MiniMax request fields are unverified.
- Small local models answer some questions wrongly.
- Use it on your own computer; there is no sign-in.

Full setup: [docs/DETAILS.md](docs/DETAILS.md)
