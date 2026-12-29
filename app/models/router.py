"""Central model router: chat -> DeepSeek, image -> Qwen-Image, video -> MiniMax.
The task type is chosen by the caller (UI tab / API route). `suggest_task` is only a hint that the UI shows
the user; it never triggers generation (and never spends money) by itself."""
import re

from app.models.base import ProviderInfo

_IMAGE = re.compile(r"\b(draw|paint|illustrat\w*|image of|picture of|photo of|generate an? (image|picture|photo)|logo|poster)\b", re.I)
_VIDEO = re.compile(r"\b(video|animation|animate|clip of|film|footage|hailuo)\b", re.I)


class ModelRouter:
    def __init__(self, chat, image, video):
        self.chat, self.image, self.video = chat, image, video

    def provider_for(self, task: str):
        try:
            return {"chat": self.chat, "image": self.image, "video": self.video}[task]
        except KeyError:
            raise ValueError(f"Unknown task '{task}'. Use chat, image or video.") from None

    def suggest_task(self, text: str) -> dict:
        if _VIDEO.search(text):
            return {"task": "video", "reason": "Mentions video/animation."}
        if _IMAGE.search(text):
            return {"task": "image", "reason": "Looks like an image request."}
        return {"task": "chat", "reason": "Default: normal conversation."}

    def status(self) -> list[ProviderInfo]:
        return [p.info() for p in (self.chat, self.image, self.video)]
