"""Chat/reasoning provider: DeepSeek-R1 (distilled) running locally through Ollama + LangChain."""
import logging
import re

import httpx
import requests
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from app.config import Settings
from app.models.base import (FREE_LOCAL, ModelNotInstalled, ProviderInfo, ProviderUnavailable, ToolsNotSupported)

log = logging.getLogger(__name__)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_thinking(text: str) -> str:
    text = _THINK.sub("", text or "")
    return text.split("</think>")[-1].strip()  # also handles a dangling closing tag


def map_error(e: Exception, model: str) -> Exception:
    """Turn low-level errors into messages a beginner can act on."""
    try:
        import ollama
        if isinstance(e, ollama.ResponseError):
            msg = str(getattr(e, "error", e))
            if e.status_code == 404:
                return ModelNotInstalled(f"Model '{model}' is not installed. Run: ollama pull {model}")
            if "does not support tools" in msg.lower():
                return ToolsNotSupported(f"Model '{model}' does not support tool calling in Ollama.")
            return ProviderUnavailable(f"Ollama error: {msg}")
    except ImportError:
        pass
    if isinstance(e, (httpx.ConnectError, ConnectionError)):
        return ProviderUnavailable("Cannot reach Ollama. Start it with: ollama serve (or open the Ollama app).")
    if isinstance(e, (httpx.TimeoutException, TimeoutError)):
        return ProviderUnavailable("The model timed out. Try a smaller model or raise REQUEST_TIMEOUT.")
    return e


def to_lc_messages(messages: list[dict], system: str | None = None):
    out = [SystemMessage(content=system)] if system else []
    for m in messages:
        out.append(HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"]))
    return out


class DeepSeekChatProvider:
    task = "chat"
    display_name = "DeepSeek-R1 (distilled, via Ollama)"

    def __init__(self, settings: Settings):
        self.s = settings

    # ---- Ollama discovery -------------------------------------------------
    def installed_models(self) -> list[str]:
        try:
            r = requests.get(f"{self.s.ollama_base_url}/api/tags", timeout=3)
            r.raise_for_status()
            return sorted(m["name"] for m in r.json().get("models", []))
        except requests.RequestException:
            raise ProviderUnavailable("Cannot reach Ollama. Start it with: ollama serve (or open the Ollama app).") from None

    def is_reachable(self) -> bool:
        try:
            self.installed_models()
            return True
        except ProviderUnavailable:
            return False

    def resolve_model(self, model: str | None) -> str:
        model = (model or self.s.chat_model).strip()
        if model.lower().endswith("cloud"):
            raise ModelNotInstalled("Cloud-routed models are blocked: this app only runs local models.")
        installed = self.installed_models()
        if model not in installed and f"{model}:latest" not in installed:
            raise ModelNotInstalled(f"Model '{model}' is not installed. Run: ollama pull {model}")
        return model

    # ---- LangChain model ---------------------------------------------------
    def llm(self, model: str | None = None) -> ChatOllama:
        return ChatOllama(
            model=model or self.s.chat_model, base_url=self.s.ollama_base_url,
            temperature=self.s.chat_temperature, num_predict=self.s.chat_max_tokens,
            num_ctx=self.s.chat_num_ctx, reasoning=self.s.chat_reasoning,
            client_kwargs={"timeout": self.s.request_timeout},
        )

    def chat(self, messages: list[dict], system: str | None = None, model: str | None = None) -> str:
        model = self.resolve_model(model)
        try:
            reply = self.llm(model).invoke(to_lc_messages(messages, system))
        except Exception as e:
            mapped = map_error(e, model)
            if mapped is e:
                raise
            raise mapped from None
        return strip_thinking(reply.content if isinstance(reply.content, str) else str(reply.content))

    def probe_tool_calling(self, model: str | None = None) -> dict:
        """Ask the model to use a trivial tool. Reports honestly whether it produced a valid tool call."""
        from langchain_core.tools import tool

        @tool
        def add_numbers(a: float, b: float) -> float:
            """Add two numbers."""
            return a + b

        model = self.resolve_model(model)
        try:
            msg = self.llm(model).bind_tools([add_numbers]).invoke(
                "Use the add_numbers tool to compute 17 + 25. Do not answer directly.")
        except Exception as e:
            mapped = map_error(e, model)
            if isinstance(mapped, ToolsNotSupported):
                return {"model": model, "tool_calling_works": False, "detail": str(mapped)}
            raise mapped from None
        calls = getattr(msg, "tool_calls", []) or []
        ok = any(c.get("name") == "add_numbers" and {"a", "b"} <= set(c.get("args", {})) for c in calls)
        return {"model": model, "tool_calling_works": ok, "tool_calls": calls,
                "detail": "Valid tool call produced." if ok else
                "Model did not produce a valid tool call. Agent modes will use the labelled deterministic fallback."}

    def info(self) -> ProviderInfo:
        try:
            installed = self.installed_models()
            ok = self.s.chat_model in installed or f"{self.s.chat_model}:latest" in installed
            status = "ready" if ok else "unavailable"
            detail = "Model installed." if ok else f"Ollama is running but '{self.s.chat_model}' is not installed. Run: ollama pull {self.s.chat_model}"
        except ProviderUnavailable as e:
            ok, status, detail = False, "unavailable", str(e)
        return ProviderInfo("chat", self.display_name, self.s.chat_model, "local", FREE_LOCAL, ok, status, detail,
                            "DeepSeek-R1 weights: MIT; distilled tags also inherit the base model's license (Qwen/Llama). Check the Ollama model page.")
