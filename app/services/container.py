"""Creates shared objects once (settings, router, embedder, BOQ matcher). Tests can swap them via reset()."""
from app.config import get_settings
from app.models.chat_deepseek import DeepSeekChatProvider
from app.models.image_qwen import QwenImageProvider
from app.models.router import ModelRouter
from app.models.video_minimax import MiniMaxVideoProvider
from app.rag.embeddings import build_embedder
from app.tools.boq import BoqMatcher, load_dataset

_state: dict = {}


def get_router() -> ModelRouter:
    if "router" not in _state:
        s = get_settings()
        _state["router"] = ModelRouter(DeepSeekChatProvider(s), QwenImageProvider(s), MiniMaxVideoProvider(s))
    return _state["router"]


def get_embedder():
    if "embedder" not in _state:
        _state["embedder"] = build_embedder(get_settings())
    return _state["embedder"]


def get_matcher() -> BoqMatcher:
    if "matcher" not in _state:
        _state["matcher"] = BoqMatcher(load_dataset(get_settings().boq_csv), get_embedder())
    return _state["matcher"]


def reset() -> None:
    _state.clear()
