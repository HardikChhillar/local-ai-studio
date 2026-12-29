"""Builds the LangChain agent and the optional Deep Agent, runs them, and extracts an honest tool-call trace."""
import logging

from langchain_core.messages import AIMessage, ToolMessage

from app.agent import prompts
from app.agent.lc_tools import ALL_TOOLS, RESEARCH_TOOLS
from app.config import Settings
from app.models.chat_deepseek import map_error, strip_thinking, to_lc_messages

log = logging.getLogger(__name__)


def extract_trace(messages) -> tuple[list[dict], str]:
    """Pair every AI tool call with its ToolMessage result. Only real calls appear here."""
    results = {m.tool_call_id: str(m.content) for m in messages if isinstance(m, ToolMessage)}
    trace = []
    for m in messages:
        if isinstance(m, AIMessage):
            for c in m.tool_calls or []:
                trace.append({"tool": c["name"], "args": c["args"], "result": results.get(c["id"], "")[:2000]})
    final = ""
    for m in reversed(messages):
        if isinstance(m, AIMessage) and m.content and not m.tool_calls:
            final = strip_thinking(m.content if isinstance(m.content, str) else str(m.content))
            break
    return trace, final


def build_langchain_agent(llm):
    from langchain.agents import create_agent
    return create_agent(model=llm, tools=ALL_TOOLS, system_prompt=prompts.TOOL_SYSTEM)


def _deep_backend(s: Settings):
    from deepagents.backends import FilesystemBackend, StateBackend
    if s.deepagent_backend == "state":
        return StateBackend()
    # Files are confined to this folder (virtual_mode). It contains no secrets. No shell tool is provided.
    return FilesystemBackend(root_dir=s.workspace_dir, virtual_mode=True)


def build_deep_agent(llm, s: Settings):
    from deepagents import create_deep_agent
    from langchain.agents.middleware import TodoListMiddleware  # gives the agent a 'write_todos' planning tool
    researcher = {"name": "researcher",
                  "description": "Looks things up in uploaded documents and the sample BOQ dataset.",
                  "system_prompt": prompts.RESEARCHER_SYSTEM, "tools": RESEARCH_TOOLS}
    return create_deep_agent(model=llm, tools=ALL_TOOLS, system_prompt=prompts.DEEP_SYSTEM,
                             subagents=[researcher], backend=_deep_backend(s),
                             middleware=[TodoListMiddleware()])


def run_agent(agent, history: list[dict], model_name: str, recursion_limit: int = 25) -> dict:
    try:
        out = agent.invoke({"messages": to_lc_messages(history)}, config={"recursion_limit": recursion_limit})
    except Exception as e:
        mapped = map_error(e, model_name)
        raise (mapped if mapped is not e else e) from None
    trace, final = extract_trace(out["messages"])
    for t in trace:
        log.info("tool_call %s args=%s -> %s", t["tool"], t["args"], t["result"][:200])
    todos = out.get("todos") if isinstance(out, dict) else None
    return {"reply": final, "tool_calls": trace, "plan": todos}
