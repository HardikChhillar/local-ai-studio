"""Chat orchestration: memory (SQLite) + mode selection + honest fallbacks."""
import logging
import uuid

from app.agent import fallback, prompts, runner
from app.config import get_settings
from app.database import db
from app.models.base import ProviderError, ToolsNotSupported
from app.services import container

log = logging.getLogger(__name__)
MODES = ("basic", "langchain", "deep")


def handle_chat(message: str, conversation_id: str | None, mode: str, model: str | None) -> dict:
    s = get_settings()
    message = message.strip()
    if not message:
        raise ValueError("Message must not be empty.")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    conversation_id = conversation_id or uuid.uuid4().hex
    chat = container.get_router().chat
    model = chat.resolve_model(model)  # raises clear errors if Ollama/model missing
    history = [{"role": m["role"], "content": m["content"]}
               for m in db.get_messages(conversation_id, limit=s.history_turns * 2)]
    history.append({"role": "user", "content": message})

    warnings: list[str] = []
    mode_used, tool_mode, trace, plan = mode, "none", [], None
    reply = ""

    if mode in ("langchain", "deep"):
        try:
            llm = chat.llm(model)
            if mode == "deep":
                try:
                    agent = runner.build_deep_agent(llm, s)
                except Exception as e:  # import/API problem
                    warnings.append(f"Deep Agents unavailable ({type(e).__name__}); used the LangChain agent instead.")
                    mode_used, agent = "langchain", runner.build_langchain_agent(llm)
            else:
                agent = runner.build_langchain_agent(llm)
            res = runner.run_agent(agent, history, model)
            reply, trace, plan = res["reply"], res["tool_calls"], res["plan"]
            tool_mode = "llm_tool_calling" if trace else "none"
            if not reply:
                warnings.append("The agent returned no final answer (small models sometimes stall).")
        except ToolsNotSupported as e:
            warnings.append(f"{e} Using deterministic fallback.")
            mode_used = "basic"
        except ProviderError:
            raise
        except Exception as e:
            log.exception("Agent failed")
            warnings.append(f"Agent run failed ({type(e).__name__}); fell back to deterministic tools / plain chat.")
            mode_used = "basic"

        if mode_used == "basic" or (not trace and not reply):
            fb = fallback.try_deterministic(message)
            if fb:
                reply, tool_mode = fb["reply"], "deterministic_fallback"
                trace = [{k: fb[k] for k in ("tool", "args", "result")}]
                warnings.append("This tool call was made by deterministic code, NOT by the language model.")

    if not reply:
        reply = chat.chat(history, system=prompts.BASIC_SYSTEM, model=model)
        if mode != "basic":
            mode_used = "basic"
            warnings.append("Answered by plain chat (no tool was used).")

    db.add_message(conversation_id, "user", message, mode)
    db.add_message(conversation_id, "assistant", reply, mode_used)
    return {"conversation_id": conversation_id, "reply": reply, "model": model, "mode_requested": mode,
            "mode_used": mode_used, "tool_mode": tool_mode, "tool_calls": trace, "plan": plan, "warnings": warnings}
