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

## Why this stack
| Choice | Reason |
|---|---|
| Ollama | Chat runs locally and free |
| FastAPI + Streamlit | A testable API with a quick UI on top |
| Deterministic BOQ tools | Costs must not be guessed by a model |

## Status
Tests on 29 December 2026: 63 passed, 1 failed (`test_boq_endpoints`), 2 skipped (they need Ollama). Image and video generation are untested; the MiniMax request fields are unverified.

Full setup: [docs/DETAILS.md](docs/DETAILS.md)
