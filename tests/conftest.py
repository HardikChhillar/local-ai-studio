import os
import tempfile

# Must run BEFORE the app is imported: isolated data dir + non-semantic embedder (no model download in tests).
_tmp = tempfile.mkdtemp(prefix="aistudio_test_")
os.environ["DATA_DIR"] = _tmp
os.environ["EMBEDDING_BACKEND"] = "hashing"
os.environ["MINIMAX_API_KEY"] = ""
os.environ["MINIMAX_ALLOW_PAID_CALLS"] = "false"
os.environ["COMFYUI_URL"] = "http://127.0.0.1:9"  # nothing listens here
os.environ["OLLAMA_BASE_URL"] = os.environ.get("TEST_OLLAMA_URL", "http://127.0.0.1:11434")

import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

shutil.copy(Path(__file__).resolve().parent.parent / "data" / "sample_boq.csv", Path(_tmp) / "sample_boq.csv")

from app.database.db import init_db  # noqa: E402
from app.main import app  # noqa: E402
from app.services import container  # noqa: E402


@pytest.fixture(scope="session")
def client():
    init_db()
    with TestClient(app) as c:
        yield c


@pytest.fixture
def fresh_container():
    container.reset()
    yield container
    container.reset()
