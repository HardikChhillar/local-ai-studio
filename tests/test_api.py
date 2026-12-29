import pymupdf
import pytest

from app.models.base import ProviderUnavailable
from tests.fakes import FakeChat


@pytest.fixture
def fake_chat(client, fresh_container):
    from app.services import container
    fc = FakeChat()
    container.get_router().chat = fc
    return fc


def test_health_and_docs_exist(client):
    r = client.get("/health")
    assert r.status_code == 200 and "ollama_reachable" in r.json()
    assert client.get("/docs").status_code == 200


def test_models_lists_three_providers_honestly(client, fresh_container):
    body = client.get("/models").json()
    tasks = {p["task"]: p for p in body["providers"]}
    assert set(tasks) == {"chat", "image", "video"}
    assert tasks["video"]["status"] == "disabled" and tasks["video"]["cost_class"] == "paid_hosted_api"
    assert tasks["image"]["status"] == "unavailable"


def test_calculate_endpoint(client):
    assert client.post("/tools/calculate", json={"expression": "12*(3+4)"}).json()["result"] == 84
    assert client.post("/tools/calculate", json={"expression": "1/0"}).status_code == 422
    assert client.post("/tools/calculate", json={"expression": ""}).status_code == 422


def test_chat_basic_and_memory(client, fake_chat):
    r1 = client.post("/chat", json={"message": "hello"}).json()
    cid = r1["conversation_id"]
    assert r1["reply"] == "echo: hello" and r1["tool_mode"] == "none"
    client.post("/chat", json={"message": "again", "conversation_id": cid})
    hist = client.get(f"/conversations/{cid}").json()
    assert [m["role"] for m in hist] == ["user", "assistant", "user", "assistant"]


def test_chat_validation_and_errors(client, fake_chat):
    assert client.post("/chat", json={"message": ""}).status_code == 422
    assert client.post("/chat", json={"message": "x" * 5000}).status_code == 422
    assert client.post("/chat", json={"message": "hi", "mode": "nope"}).status_code == 422
    assert client.post("/chat", json={"message": "hi", "model": "missing:1b"}).status_code == 404
    fake_chat.reachable = False
    r = client.post("/chat", json={"message": "hi"})
    assert r.status_code == 503 and "Ollama" in r.json()["detail"]


def test_langchain_agent_really_calls_tool(client, fake_chat):
    from langchain_core.messages import AIMessage
    from tests.fakes import tool_call
    fake_chat.script = [tool_call("calculate", {"expression": "17+25"}), AIMessage(content="The answer is 42.")]
    r = client.post("/chat", json={"message": "what is 17+25 ?", "mode": "langchain"}).json()
    assert r["tool_mode"] == "llm_tool_calling"
    assert r["tool_calls"][0]["tool"] == "calculate" and r["tool_calls"][0]["result"] == "42.0"
    assert r["reply"] == "The answer is 42." and r["mode_used"] == "langchain"


def test_deep_agent_plans_and_runs(client, fake_chat):
    from langchain_core.messages import AIMessage
    from tests.fakes import tool_call
    todos = [{"content": "Add numbers", "status": "completed"}]
    fake_chat.script = [tool_call("write_todos", {"todos": todos}, "t1"),
                        tool_call("calculate", {"expression": "2*21"}, "t2"), AIMessage(content="Done: 42")]
    r = client.post("/chat", json={"message": "plan and compute 2*21", "mode": "deep"}).json()
    names = [c["tool"] for c in r["tool_calls"]]
    assert names == ["write_todos", "calculate"] and r["mode_used"] == "deep"
    assert r["plan"] and r["plan"][0]["content"] == "Add numbers"


def test_deterministic_fallback_is_labelled(client, fake_chat):
    from app.models.base import ToolsNotSupported

    def boom(model=None):
        raise ToolsNotSupported("Model does not support tool calling in Ollama.")
    fake_chat.llm = boom
    r = client.post("/chat", json={"message": "12*12", "mode": "langchain"}).json()
    assert r["tool_mode"] == "deterministic_fallback" and "144" in r["reply"]
    assert any("NOT by the language model" in w for w in r["warnings"])


def test_documents_flow(client, fake_chat):
    big = client.post("/documents/upload", files={"file": ("x.txt", b"a" * (11 * 1024 * 1024))})
    assert big.status_code == 413
    assert client.post("/documents/upload", files={"file": ("x.exe", b"MZ....")}).status_code == 422
    assert client.post("/documents/upload", files={"file": ("e.txt", b"")}).status_code == 422
    d = pymupdf.open(); d.new_page().insert_text((72, 72), "Curing of concrete slabs must continue for seven days.")
    pdf = d.tobytes()  # PyMuPDF output differs per call, so serialise once
    up = client.post("/documents/upload", files={"file": ("spec.pdf", pdf)})
    assert up.status_code == 201 and not up.json()["duplicate"]
    assert client.post("/documents/upload", files={"file": ("spec.pdf", pdf)}).json()["duplicate"]
    res = client.post("/documents/search", json={"query": "concrete slabs curing days"}).json()
    assert res["results"][0]["filename"] == "spec.pdf" and res["results"][0]["page"] == 1
    ans = client.post("/documents/search", json={"query": "concrete slabs curing days", "answer": True}).json()
    assert ans["grounded"] and ans["sources"][0]["filename"] == "spec.pdf"
    none = client.post("/documents/search", json={"query": "zebra migration patterns", "answer": True}).json()
    assert none["grounded"] is False


def test_boq_endpoints(client, fresh_container):
    m = client.post("/boq/match", json={"query": "paint for external walls", "expected_unit": "m2"}).json()
    assert m["results"] and m["rates_are_sample_data"] is True
    body = {"activity_code": "SAMPLE-005", "formula": "volume_box", "dimensions": {"length": 5, "width": 4, "height": 0.15}}
    c = client.post("/boq/calculate", json=body)
    assert c.status_code == 200 and c.json()["quantity"] == pytest.approx(3.0)
    assert client.post("/boq/calculate", json={**body, "formula": "area_rect"}).status_code == 422
    assert client.post("/boq/calculate", json={**body, "activity_code": "ZZZ"}).status_code == 422
    assert client.post("/boq/match", json={"query": ""}).status_code == 422
    ex = client.post("/boq/export", json={"lines": [c.json()], "format": "csv"})
    assert ex.status_code == 200 and b"TOTAL" in ex.content


def test_image_and_video_report_unavailable_not_fake_success(client, fresh_container):
    assert client.post("/image/generate", json={"prompt": "a house"}).status_code == 503
    r = client.post("/video/generate", json={"prompt": "a house", "confirm_paid_call": True})
    assert r.status_code == 503 and "MINIMAX_API_KEY" in r.json()["detail"]
    assert client.post("/video/generate", json={"prompt": "x", "duration_s": 99}).status_code == 422


def test_outputs_endpoint_blocks_traversal(client):
    assert client.get("/outputs/images/..%2F..%2Fapp.db").status_code == 404
    assert client.get("/outputs/other/x.png").status_code == 404
