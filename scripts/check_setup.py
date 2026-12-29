"""Run:  python scripts/check_setup.py   -> tells you what is ready and what to fix."""
import platform
import sys

import requests

sys.path.insert(0, ".")
from app.config import get_settings  # noqa: E402

s = get_settings()
print(f"Python {platform.python_version()} on {platform.platform()}")
if sys.version_info < (3, 10):
    print("  [FIX] Python 3.10+ required (3.12 recommended). See README step 2.")
try:
    tags = [m["name"] for m in requests.get(f"{s.ollama_base_url}/api/tags", timeout=3).json().get("models", [])]
    print(f"Ollama: reachable, installed models: {tags or 'none'}")
    if s.chat_model not in tags:
        print(f"  [FIX] ollama pull {s.chat_model}")
except requests.RequestException:
    print("Ollama: NOT reachable -> open the Ollama app or run: ollama serve")
try:
    import sentence_transformers  # noqa: F401
    print("sentence-transformers: installed (model downloads on first use)")
except ImportError:
    print("sentence-transformers: NOT installed -> pip install sentence-transformers  (BOQ falls back to keyword matching; documents need it)")
try:
    ok = requests.get(f"{s.comfyui_url}/system_stats", timeout=2).ok
except requests.RequestException:
    ok = False
print("ComfyUI (images):", "reachable" if ok else "not running (expected on a small Mac)")
print("MiniMax video:", "API configured" if s.minimax_api_key else "off (expected)")
