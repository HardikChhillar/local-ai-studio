# Local AI Studio

A local-first AI app with three separate model integrations, a model router, a FastAPI backend and a Streamlit UI.

| Task | Model | Runs how | Cost class |
|---|---|---|---|
| **Chat / reasoning / agents** | DeepSeek-R1 (distilled) through **Ollama** + LangChain | Locally on your Mac | Free and locally executable |
| **Image** | Qwen-Image / Qwen-Image-Edit through **your own ComfyUI** | Local, but needs a big machine | Open-weight, hardware-intensive |
| **Video** | MiniMax-H3 (Hailuo 3.0) | **OFF by default** | Paid hosted API (local weights exist but are huge and license-restricted) |

Plus: Deep Agents mode (planning, sandboxed files, a researcher subagent), RAG over your PDFs/text files, and a demo construction **BOQ** assistant with deterministic quantity/cost formulas.

> **Be realistic about an M1 MacBook with 30 GB free disk.** Chat, agents, RAG and BOQ work well. Image generation (Qwen-Image is a 20B model) and video generation (MiniMax-H3 is a 33B model) are **not realistic on this machine**. Those two sections of the app are built as real, separate integrations that report *unavailable* with a clear reason until a suitable backend exists. They never fake an output.

---

## 1. What was and wasn't tested (read this first)

Tested in a Linux sandbox with Python 3.12.3 (**62 tests pass, 2 skipped**):

- All deterministic tools (calculator, unit conversion, BOQ formulas, matching, CSV/Excel export, validation).
- RAG: chunking, PDF/text extraction, de-duplication, vector search, "not enough information" behaviour (using a test-only hashing embedder).
- Every API endpoint through FastAPI's test client, plus a real `uvicorn` start-up smoke test with default settings (Ollama absent, so the error paths were exercised for real).
- LangChain agent and Deep Agent **tool execution and planning**, driven by a scripted fake model (real agents, real tools, fake brain).
- Deep Agent safety: a shell command is refused, `../` path escapes and `/etc/passwd` are blocked, writes stay inside the workspace folder.
- The Streamlit page renders (Streamlit's `AppTest`) against a live backend.

**NOT tested (no network access to these in my sandbox) - you are the first to run them:**

- A real Ollama + DeepSeek-R1 conversation. The 2 skipped tests (`tests/test_ollama_integration.py`) run automatically on your Mac once Ollama has the model. **A skipped test is not a pass.**
- Whether `deepseek-r1:1.5b` or `:8b` actually produces *valid tool calls*. Ollama lists the model family as tool-capable, but small distilled reasoning models are often unreliable at it. The app has a button/endpoint to test this honestly (step 9) and a clearly labelled deterministic fallback.
- Downloading and running `sentence-transformers` (first use needs internet, ~90 MB).
- ComfyUI/Qwen-Image and the MiniMax API. The MiniMax request/response field names are **assumptions from third-party docs and unverified** (see section 10).

---

## 2. Quick start on macOS (Apple Silicon)

Open **Terminal**. Each block is a separate step.

### Step 1 - check your machine
```bash
sw_vers
uname -m                                   # expect: arm64
system_profiler SPHardwareDataType | grep -E "Chip|Memory"
df -h ~ | tail -1                          # free disk
```
**Memory decides the model.** 8 GB -> `deepseek-r1:1.5b` (1.1 GB). 16 GB -> you can try `deepseek-r1:8b` (5.2 GB).

### Step 2 - Python 3.11 or 3.12
macOS's built-in `python3` is usually too old for this stack.
```bash
python3 --version
# if lower than 3.11:
brew install python@3.12        # needs Homebrew: https://brew.sh
python3.12 --version
```

### Step 3 - install Ollama and download the chat model
Install from https://ollama.com/download (or `brew install ollama`), then open the Ollama app (or run `ollama serve` in its own terminal).
```bash
ollama --version
ollama pull deepseek-r1:1.5b              # 8 GB Macs. Use deepseek-r1:8b on 16 GB.
curl http://127.0.0.1:11434/api/tags      # should list your model
ollama run deepseek-r1:1.5b "Say hello in five words"
```
**Never pull `deepseek-r1:cloud`** (or any `*-cloud` tag): it runs on Ollama's servers and is billed. The app refuses to use such tags.

### Step 3b - what your 30 GB of disk goes to
| Item | Approx size |
|---|---|
| `deepseek-r1:1.5b` (or `8b`) | 1.1 GB (or 5.2 GB) |
| Python packages incl. PyTorch (for embeddings) | 2-3 GB |
| Embedding model `all-MiniLM-L6-v2` | ~0.1 GB |
| **Total (chat + RAG + BOQ)** | **~4-9 GB** - comfortable |
| Qwen-Image (GGUF Q4 + text encoder + VAE) | ~21+ GB, plus 32 GB+ RAM needed - **not recommended** |

### Step 4 - create the project environment
```bash
cd ~/Projects                  # or wherever you want
# unzip ai-studio.zip here, then:
cd ai-studio
python3.12 -m venv venv
source venv/bin/activate       # your prompt now starts with (venv)
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```
Edit `.env` if you pulled a different model (`CHAT_MODEL=deepseek-r1:8b`).

### Step 5 - verify the setup
```bash
python scripts/check_setup.py
```
It tells you what is ready and the exact fix for what isn't.

### Step 6 - run the automated tests
```bash
python -m pytest -q -rs
```
Expect everything to pass. The Ollama integration tests run for real once your model is installed (they show as skipped if Ollama isn't up).

### Step 7 - start the backend (Terminal window A)
```bash
cd ai-studio && source venv/bin/activate
uvicorn app.main:app --port 8000
```
The log prints a status line per model integration. Swagger UI: http://127.0.0.1:8000/docs

### Step 8 - start the UI (Terminal window B)
```bash
cd ai-studio && source venv/bin/activate
streamlit run app/ui/streamlit_app.py
```
Your browser opens http://localhost:8501.

### Step 9 - first things to try
1. Sidebar: click **Test tool-calling of this model**. Read the verdict. If it says the model can't produce valid tool calls, agent modes still work via the labelled deterministic fallback (simple maths, unit conversions, `boq ...` searches).
2. Chat, *Basic Chat*: "Explain what a bill of quantities is in 3 sentences."
3. Chat, *LangChain Agent*: "What is 17.5 * 4.2?" and open **Tool calls** under the answer. It shows whether the *model* called the tool or the *fallback* did.
4. Chat, *Deep Agent*: "Plan the steps to estimate a 5 m x 4 m slab, 150 mm thick, then compute the volume." (Small models may struggle with this mode; that is expected.)
5. **Documents**: upload `data/sample_docs/site_note.txt`, ask "How often is rebar spacing checked?". Ask something unrelated and see the honest "not enough information" answer.
6. **BOQ**: match "concrete for slab", compute a quantity, export CSV/Excel.

---

## 3. Architecture

```mermaid
flowchart LR
  UI[Streamlit UI<br/>app/ui] -->|HTTP only| API[FastAPI<br/>app/api]
  API --> CS[chat_service<br/>memory + modes]
  API --> DS[document_service<br/>RAG]
  API --> BOQ[tools/boq<br/>formulas]
  API --> R[ModelRouter<br/>app/models/router.py]
  CS --> AG[LangChain agent / Deep Agent<br/>app/agent]
  AG --> TOOLS[Python tools<br/>calc, units, BOQ, doc search]
  CS --> R
  R -->|chat| DS1[DeepSeek-R1<br/>Ollama, local]
  R -->|image| QW[Qwen-Image<br/>ComfyUI, local if you have the hardware]
  R -->|video| MM[MiniMax-H3<br/>OFF by default, paid API]
  DS --> EMB[Sentence Transformers<br/>local embeddings]
  DS --> DB[(SQLite<br/>chats, docs, vectors)]
  CS --> DB
```

**How a chat message flows:** UI -> `POST /chat` -> `chat_service` loads history from SQLite -> picks Basic / LangChain agent / Deep Agent -> model (via Ollama) decides whether to call Python tools -> tool results come back -> final answer + an honest trace of tool calls -> saved to SQLite -> UI.

**The router** (`app/models/router.py`) maps *task -> provider*: chat -> DeepSeek, image -> Qwen-Image, video -> MiniMax. The task is chosen by the caller (the UI tab or API route), **not** guessed by the chat model, so a casual chat message can never trigger a paid or heavy GPU job. `POST /router/suggest` offers a keyword *hint* only. Each provider lives in its own file behind the same small interface (`info()`, `generate()`/`chat()`), so you can swap one without touching the others.

**Chat model vs embedding model:** the chat model (DeepSeek) *writes text*. The embedding model (`all-MiniLM-L6-v2`) *turns text into numbers* so we can find passages with similar meaning. They are different models; neither needs an API key.

---

## 4. Costs and licensing (checked on 2026-11-10 against Ollama, Hugging Face and third-party articles, mostly NOT primary license texts; re-check before relying on them)

| Class | Meaning | In this app |
|---|---|---|
| **Free and locally executable** | Runs on your machine, no per-use cost | DeepSeek-R1 small tags, embeddings, BOQ, RAG |
| **Open-weight but hardware-intensive** | Free to download, needs a big GPU / lots of memory | Qwen-Image (20B), MiniMax-H3 weights (33B) |
| **Free-tier hosted service** | Someone else's server, limited free quota | MiniMax Hub reportedly gives a few free H3 generations. **Not integrated.** |
| **Paid hosted API** | You pay per use | MiniMax-H3 API (one source reported about $0.13 per second of 2K video, pre-launch; check MiniMax's pricing page) |

*Open weights does not mean a free API.* The MiniMax API is paid even though weights are downloadable.

- **DeepSeek-R1:** weights MIT-licensed. The small Ollama tags are *distilled* into Qwen/Llama models and also inherit those base licenses. The 8b tag is a Qwen3-8B distill. Check the Ollama page for the exact tag you use.
- **Qwen-Image / Qwen-Image-Edit:** Apache 2.0 on the official Hugging Face repos. Third-party GGUF/FP8 repackages may carry their own terms.
- **MiniMax-H3:** weights released 3 Aug 2026 under the **MiniMax H3 Community License**. Reports say it **excludes the US, EU, UK and South Korea** (without MiniMax's authorization), requires attribution for commercial use, forbids using outputs to distill other models, and the open weights are capped at 768p (the 2K module is API-only). I could not read the primary license text; **read it yourself** before downloading weights.

---

## 5. Models in detail

### Chat: DeepSeek-R1 via Ollama
- Tags: `1.5b` (1.1 GB), `7b` (4.7 GB), `8b` (5.2 GB, = `latest`), `14b` (9 GB), `32b` (20 GB). Ollama labels the family *tools* + *thinking*.
- `CHAT_REASONING=false` (default) skips the long "thinking" phase so a small Mac answers faster. Set `true` for step-by-step reasoning (slower). Any `<think>` text is stripped from replies either way.
- **Honesty about tool calling:** the app never claims the model called a tool unless a real tool call appears in the model's output. If it can't, the response says `tool_mode: "deterministic_fallback"` and warns you.

### Image: Qwen-Image through ComfyUI (optional, advanced)
Qwen-Image is 20B parameters. Guides report ~16 GB FP8 or ~12 GB GGUF Q4 for the main model, ~9 GB for its text encoder, and **a 32 GB+ Mac for GGUF** (ComfyUI doesn't run FP8 on Apple's Metal). Your M1 is below that. If you later have a suitable machine, or run ComfyUI on another computer on your network (`COMFYUI_URL=http://that-machine:8188`):
1. Install ComfyUI and download the Qwen-Image files via its template.
2. Follow `workflows/README.md` to export an API-format workflow with `{{prompt}}`, `{{seed}}`... placeholders. (I couldn't verify a ComfyUI workflow here, so I don't ship a guess.)
3. The app then shows the image provider as *ready*; text-to-image uses `/image/generate`, editing uses `/image/edit`. Images are saved to `data/runtime/images/`.

### Video: MiniMax-H3 / Hailuo 3.0 (OFF by default)
- Exact name: **MiniMax-H3** (Hailuo 3.0 is the same model).
- Open weights exist (33B, two checkpoints: FL2VA for text/keyframes-to-video, Ref2VA for reference-based). Community FP8 files are ~31 GB, and reported working setups use RTX 5090-class or larger GPUs. **Not for an M1 MacBook**, and no local inference code is included.
- API mode needs *all* of: `MINIMAX_API_KEY`, `MINIMAX_API_BASE_URL`, `MINIMAX_SUBMIT_PATH`, `MINIMAX_QUERY_PATH` (use `{task_id}` in the query path), and `MINIMAX_ALLOW_PAID_CALLS=true`. **Even then**, each request must include `confirm_paid_call=true` (a checkbox in the UI) and the app shows an estimated cost first.
- **Unverified:** I could not confirm MiniMax's official endpoint paths or response field names. The code assumes `task_id`, `status` and `file_url`. Compare with MiniMax's official API reference before enabling, and expect to adjust `app/models/video_minimax.py`. Missing credentials, quota errors and failures all produce clear messages instead of silent failure.
- Videos save to `data/runtime/videos/`.

---

## 6. API reference (full interactive docs at `/docs`)

| Method & path | Purpose |
|---|---|
| `GET /health` | Backend + Ollama reachability |
| `GET /models` | Installed Ollama models and the status/mode/cost class of all three providers |
| `POST /models/probe-tools` | Test whether the chat model really produces a valid tool call |
| `POST /router/suggest` | Keyword hint: chat / image / video (never triggers anything) |
| `POST /chat` | `{message, conversation_id?, mode: basic|langchain|deep, model?}` -> reply, `tool_mode`, `tool_calls`, `plan`, `warnings` |
| `GET /conversations`, `GET /conversations/{id}` | Stored history |
| `POST /tools/calculate` | `{expression}` -> safe arithmetic |
| `POST /documents/upload` | Multipart `.pdf/.txt/.md` (<= `MAX_UPLOAD_MB`) |
| `GET /documents`, `DELETE /documents/{id}` | List / remove |
| `POST /documents/search` | `{query, top_k, answer}`; `answer:true` returns a grounded answer + sources |
| `POST /boq/match` | `{query, top_k, expected_unit?}` -> ranked activities with scores and `unit_mismatch` flags |
| `GET /boq/formulas` | Available quantity formulas |
| `POST /boq/calculate` | `{activity_code, formula, dimensions, wastage_percent}` -> quantity and cost |
| `POST /boq/export` | `{lines, format: csv|xlsx}` -> file download |
| `POST /image/generate`, `POST /image/edit` | Qwen-Image via ComfyUI (503 with reason if unavailable) |
| `POST /video/generate` | MiniMax (503 unless fully configured; 402-style consent error without `confirm_paid_call`) |
| `GET /outputs/{images|videos}/{file}` | Download generated files (path-traversal safe) |

Status codes: 422 invalid input, 413 file too large, 404 unknown model/doc, 503 a backend (Ollama, embeddings, ComfyUI, video) is unavailable.

Example:
```bash
curl -s -X POST http://127.0.0.1:8000/boq/calculate -H 'content-type: application/json' -d '{
  "activity_code":"SAMPLE-005","formula":"volume_box",
  "dimensions":{"length":5,"width":4,"height":0.15},"wastage_percent":10}'
```

### BOQ formulas (dimensions in metres)
`area_rect` (length x width -> m2), `wall_area` (length x height - openings_area -> m2), `volume_box` (L x W x H -> m3), `cylinder_volume` (pi x (d/2)^2 x h -> m3), `linear` (-> m), `count` (-> nos). The formula's unit must match the activity's unit or you get a clear mismatch error. **All rates in `data/sample_boq.csv` are artificial demo numbers, not real prices.** Replace the CSV with your own (same columns: `activity_code, description, unit, rate, quantity_factor, note`).

---

## 7. Configuration (`.env`)

See `.env.example`, every setting is commented. Key ones: `CHAT_MODEL`, `CHAT_TEMPERATURE`, `CHAT_MAX_TOKENS`, `REQUEST_TIMEOUT`, `EMBEDDING_MODEL`, `RETRIEVAL_TOP_K`, `RETRIEVAL_MIN_SCORE`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `MAX_UPLOAD_MB`, `DEEPAGENT_BACKEND` (`workspace` or in-memory `state`).

---

## 8. Project map (what each file is for)

```
app/
  config.py              All settings in one place; blocks ":cloud" Ollama tags
  main.py                Starts FastAPI, prints a status line per model at startup
  logging_setup.py       Standard logging (never logs request bodies or keys)
  api/
    schemas.py           Pydantic request/response shapes + size limits
    routes.py            All HTTP endpoints; turns internal errors into friendly status codes
  models/                THREE independent integrations
    base.py              Shared status/cost vocabulary + error types
    chat_deepseek.py     DeepSeek via Ollama/LangChain, tool-call probe, error mapping
    image_qwen.py        Qwen-Image via ComfyUI HTTP API (workflow placeholders)
    video_minimax.py     MiniMax-H3: off by default, consent + cost gate
    router.py            task -> provider
  agent/
    prompts.py           System prompts
    lc_tools.py          LangChain tool wrappers around plain Python functions
    runner.py            Builds LangChain agent / Deep Agent, extracts the real tool-call trace
    fallback.py          Deterministic tools when the model can't call tools (always labelled)
  tools/
    calc.py              Safe arithmetic (AST-based, no eval)
    units.py             Unit conversion
    boq.py               BOQ dataset, matching, formulas, estimate, export
  rag/
    loader.py            Safe PDF/text extraction, filename sanitising
    chunking.py          Paragraph-aware chunking with overlap
    embeddings.py        Sentence-Transformers wrapper (+ test-only hashing embedder)
    store.py             SQLite vector store + cosine search
  services/
    container.py        Shared objects created once
    chat_service.py     Memory + mode selection + fallbacks
    document_service.py Ingest (dedupe by SHA-256) and grounded answers
  database/db.py         SQLite schema and queries
  ui/streamlit_app.py    The web interface (HTTP calls only)
data/sample_boq.csv      Demo BOQ (SAMPLE rates)
data/sample_docs/        A small text file for trying RAG
workflows/README.md      How to create your ComfyUI workflow
scripts/check_setup.py   Setup diagnosis
tests/                   Unit, API, agent-safety and (skippable) Ollama tests
```

---

## 9. Security notes

- Uploads: only `.pdf/.txt/.md`, size-limited, PDF magic-bytes checked, page-limited, filenames sanitised, files are **not** stored under user-supplied names. Only extracted text and vectors are kept.
- The calculator parses a safe arithmetic grammar; it never calls `eval`.
- **Deep Agent:** `FilesystemBackend(virtual_mode=True)` confined to `data/runtime/agent_workspace/`. Tests prove it can't run shell commands, can't read `/etc/passwd`, can't use `../`. **Caveat:** Deep Agents' own documentation advises against `FilesystemBackend` for web servers and says it follows a "trust the LLM" model, so boundaries must live in the tools. This is a local single-user app and the folder holds nothing sensitive. Set `DEEPAGENT_BACKEND=state` for in-memory-only files if you prefer.
- The backend listens on `127.0.0.1` only by default. Don't expose it to a network without adding authentication.
- No secrets in the repo; the only secret is the optional `MINIMAX_API_KEY` in `.env` (git-ignored).

---

## 10. Limitations

- Small distilled models (1.5B-8B) are weak at multi-step reasoning, tool use and following the Deep Agent protocol. Expect stalls and wrong tool arguments; use the Tool calls panel to see what really happened.
- Local inference on an 8 GB M1 is slow, and long documents + long chats can exceed the context window (`CHAT_NUM_CTX=4096`).
- RAG: no OCR (scanned PDFs are rejected), brute-force search (fine up to tens of thousands of chunks), one shared document pool.
- BOQ: demo data and simple formulas; not a substitute for a quantity surveyor.
- Image and video: see section 5. Qwen-Image needs your own ComfyUI workflow; the MiniMax API schema is unverified.
- `requirements.txt` pins what I tested on Python 3.12/Linux; `sentence-transformers` is unpinned because I couldn't install it. After your first successful install run `pip freeze | grep -i sentence` and pin it.

---

## 11. Troubleshooting

| Symptom | Fix |
|---|---|
| `Cannot reach Ollama` | Open the Ollama app or run `ollama serve`; check `curl http://127.0.0.1:11434/api/tags` |
| `Model '...' is not installed` | `ollama pull <name>`; make sure `CHAT_MODEL` in `.env` matches `ollama list` exactly |
| Replies are extremely slow or the Mac freezes | Use `deepseek-r1:1.5b`, close other apps, lower `CHAT_MAX_TOKENS`, keep `CHAT_REASONING=false` |
| `does not support tools` warning | That model has no tool support in Ollama; the labelled fallback handles simple cases |
| Agent answers without using tools | The small model ignored the tools. Rephrase, try a larger model, or call the tool endpoints directly |
| Upload returns 503 about sentence-transformers | `pip install sentence-transformers`, make sure you have internet for the first model download |
| BOQ results say `lexical-keywords` | Embeddings weren't available; install sentence-transformers for semantic matching |
| `pip install` fails / syntax errors on import | You're on an old Python; redo step 2 with 3.12 and recreate the venv |
| Streamlit shows "Backend not reachable" | Start `uvicorn` (step 7); check `BACKEND_URL` |
| Port already in use | `uvicorn app.main:app --port 8001` and `BACKEND_URL=http://127.0.0.1:8001 streamlit run ...` |

---

## 12. Feature checklist

| Feature | Implemented | Verified how |
|---|---|---|
| Chat with local DeepSeek via Ollama | yes | **Not yet verified with a real model** (integration test ready) |
| Multi-turn memory in SQLite | yes | Tested (fake model) |
| Empty input / Ollama down / model missing handling | yes | Tested + live smoke test |
| LangChain tool-calling agent, trace logging | yes | Tested with scripted model (real tools) |
| Deterministic labelled fallback | yes | Tested |
| Deep Agent: planning, researcher subagent, sandboxed files, no shell | yes | Tested with scripted model |
| RAG: PDF/txt, chunking, local embeddings, sources, "not enough info", dedupe | yes | Tested with hashing embedder; **real embedder not run** |
| BOQ matching, unit flags, formulas, cost, CSV/Excel export | yes | Tested |
| FastAPI endpoints + validation + limits | yes | Tested |
| Streamlit: chat, mode/model select, upload, BOQ, status panel, 3 sections | yes | Renders; interactive flows not browser-tested |
| Model router (chat/image/video) | yes | Tested |
| Qwen-Image provider (ComfyUI) | yes | Unavailable path tested; generation **not run** |
| MiniMax-H3 provider | yes (gated) | Gate and consent tested; API format **unverified** |

---

## 13. Learning exercises

1. **Stage 1-3:** change `CHAT_TEMPERATURE` to 0.9 and 0.0, ask the same question 3 times each, note what changes.
2. **Tools:** in `app/tools/boq.py` add a formula `trench_volume(length, width, depth)`, add a test in `tests/test_boq.py`, then watch it appear in the UI automatically.
3. **RAG:** change `CHUNK_SIZE` to 300 and 1500, re-upload a document (delete the old one first) and compare the retrieved excerpts.
4. **Agents:** ask the same maths question in Basic, LangChain and Deep modes; compare answers and the *Tool calls* panel.
5. **Router:** read `app/models/router.py` and explain why the task type comes from the UI tab rather than from the chat model.
