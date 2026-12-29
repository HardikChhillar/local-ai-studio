import pytest

from app.config import Settings, get_settings
from app.models.base import ConsentRequired, ProviderUnavailable
from app.models.image_qwen import QwenImageProvider, fill_placeholders
from app.models.router import ModelRouter
from app.models.video_minimax import MiniMaxVideoProvider


def test_cloud_models_are_blocked():
    with pytest.raises(ValueError):
        Settings(chat_model="deepseek-r1:cloud")


def test_router_selects_providers_and_hints():
    r = ModelRouter("C", "I", "V")
    assert (r.provider_for("chat"), r.provider_for("image"), r.provider_for("video")) == ("C", "I", "V")
    with pytest.raises(ValueError):
        r.provider_for("audio")
    assert r.suggest_task("make a video of a sunrise")["task"] == "video"
    assert r.suggest_task("draw a logo for my firm")["task"] == "image"
    assert r.suggest_task("how many bricks in a wall?")["task"] == "chat"


def test_video_is_off_by_default_and_never_calls_network():
    p = MiniMaxVideoProvider(get_settings())
    info = p.info()
    assert info.status == "disabled" and info.cost_class == "paid_hosted_api"
    with pytest.raises(ProviderUnavailable):
        p.generate("a cat", 5, confirm_paid_call=True)


def test_video_requires_per_request_consent():
    s = Settings(minimax_api_key="k", minimax_allow_paid_calls=True, minimax_api_base_url="http://x",
                 minimax_submit_path="/s", minimax_query_path="/q/{task_id}")
    p = MiniMaxVideoProvider(s)
    assert p.info().status == "ready"
    with pytest.raises(ConsentRequired) as e:
        p.generate("a cat", 5, confirm_paid_call=False)
    assert "$0.65" in str(e.value)


def test_image_unavailable_without_comfyui():
    p = QwenImageProvider(get_settings())
    assert p.info().status == "unavailable"
    with pytest.raises(ProviderUnavailable):
        p.generate("a red house")


def test_workflow_placeholders_keep_types():
    wf = {"3": {"inputs": {"text": "{{prompt}}", "seed": "{{seed}}", "w": "{{width}}", "label": "img {{seed}}"}}}
    out = fill_placeholders(wf, {"prompt": "hi", "seed": 7, "width": 512})
    assert out["3"]["inputs"] == {"text": "hi", "seed": 7, "w": 512, "label": "img 7"}
