"""Test doubles. ScriptedModel replays pre-written AI messages so the REAL agent + REAL tools run offline."""
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.models.base import ModelNotInstalled, ProviderUnavailable


class ScriptedModel(BaseChatModel):
    script: list
    cursor: list = [0]

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        msg = self.script[min(self.cursor[0], len(self.script) - 1)]
        self.cursor[0] += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def bind_tools(self, tools, **kwargs):
        return self

    @property
    def _llm_type(self):
        return "scripted"


def tool_call(name, args, id_="c1"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": id_, "type": "tool_call"}])


class FakeChat:
    """Stands in for DeepSeekChatProvider."""
    installed = ["fake-model:1b"]
    reachable = True
    script = None

    def is_reachable(self): return self.reachable
    def installed_models(self):
        if not self.reachable:
            raise ProviderUnavailable("Cannot reach Ollama.")
        return self.installed

    def resolve_model(self, model):
        self.installed_models()
        model = model or "fake-model:1b"
        if model not in self.installed:
            raise ModelNotInstalled(f"Model '{model}' is not installed. Run: ollama pull {model}")
        return model

    def llm(self, model=None):
        return ScriptedModel(script=self.script or [AIMessage(content="plain")], cursor=[0])

    def chat(self, messages, system=None, model=None):
        self.resolve_model(model)
        return f"echo: {messages[-1]['content']}"

    def info(self): raise NotImplementedError
    def probe_tool_calling(self, model=None): return {"model": "fake", "tool_calling_works": True}
