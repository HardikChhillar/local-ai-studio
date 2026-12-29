import os

from langchain_core.messages import AIMessage, HumanMessage

from app.agent import runner
from app.config import Settings
from app.models.chat_deepseek import strip_thinking
from tests.fakes import ScriptedModel, tool_call


def test_strip_thinking():
    assert strip_thinking("<think>hmm</think>\nAnswer") == "Answer"
    assert strip_thinking("no tags") == "no tags"


def _agent(tmp_path, script):
    s = Settings(data_dir=tmp_path, deepagent_backend="workspace")
    s.ensure_dirs()
    return runner.build_deep_agent(ScriptedModel(script=script, cursor=[0]), s), s


def _tool_outputs(agent):
    out = agent.invoke({"messages": [HumanMessage(content="go")]})
    return [str(m.content) for m in out["messages"] if m.type == "tool"], out


def test_deep_agent_backend_is_confined(tmp_path):
    s = Settings(data_dir=tmp_path)
    s.ensure_dirs()
    b = runner._deep_backend(s)
    assert b.cwd == s.workspace_dir.resolve() and b.virtual_mode is True


def test_deep_agent_cannot_run_shell_commands(tmp_path):
    marker = tmp_path / "shell_ran"
    agent, _ = _agent(tmp_path, [tool_call("execute", {"command": f"touch {marker}"}), AIMessage(content="ok")])
    outs, _ = _tool_outputs(agent)
    assert "does not support command execution" in outs[0] and not marker.exists()


def test_deep_agent_cannot_escape_workspace(tmp_path):
    agent, s = _agent(tmp_path, [tool_call("read_file", {"file_path": "/etc/passwd"}),
                                 tool_call("write_file", {"file_path": "../../escape.txt", "content": "x"}, "c2"),
                                 AIMessage(content="ok")])
    outs, _ = _tool_outputs(agent)
    assert "not found" in outs[0] and "traversal" in outs[1].lower()
    assert not (tmp_path / "escape.txt").exists() and not (tmp_path.parent / "escape.txt").exists()


def test_deep_agent_can_write_inside_workspace(tmp_path):
    agent, s = _agent(tmp_path, [tool_call("write_file", {"file_path": "/notes.md", "content": "hello"}), AIMessage(content="ok")])
    _tool_outputs(agent)
    assert (s.workspace_dir / "notes.md").read_text() == "hello"


def test_deep_agent_has_planning_and_researcher_subagent(tmp_path):
    todos = [{"content": "Step 1", "status": "pending"}]
    agent, _ = _agent(tmp_path, [tool_call("write_todos", {"todos": todos}), AIMessage(content="ok")])
    _, out = _tool_outputs(agent)
    assert out["todos"] == todos
    names = set(agent.nodes["tools"].bound.tools_by_name)
    assert {"task", "write_file", "calculate", "search_documents"} <= names
