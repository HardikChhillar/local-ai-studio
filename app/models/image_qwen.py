"""Image provider: Qwen-Image / Qwen-Image-Edit through YOUR local ComfyUI server.

We do not ship a ComfyUI workflow because node names change between ComfyUI versions and we could not
verify one here. Instead you export a working workflow from ComfyUI ("Save (API Format)") and put the
placeholders {{prompt}}, {{seed}}, {{width}}, {{height}}, {{steps}} (and {{image}} for editing) into it.
See workflows/README.md.
"""
import json
import logging
import random
import re
import time
import uuid
from pathlib import Path

import requests

from app.config import ROOT, Settings
from app.models.base import OPEN_HEAVY, ProviderError, ProviderInfo, ProviderUnavailable

log = logging.getLogger(__name__)
_TOKEN = re.compile(r"^\{\{(\w+)\}\}$")


def fill_placeholders(node, values: dict):
    """Recursively replace '{{name}}' strings. A string that is only a token keeps the value's real type."""
    if isinstance(node, dict):
        return {k: fill_placeholders(v, values) for k, v in node.items()}
    if isinstance(node, list):
        return [fill_placeholders(v, values) for v in node]
    if isinstance(node, str):
        m = _TOKEN.match(node.strip())
        if m and m.group(1) in values:
            return values[m.group(1)]
        for k, v in values.items():
            node = node.replace("{{" + k + "}}", str(v))
    return node


class QwenImageProvider:
    task = "image"
    display_name = "Qwen-Image (via ComfyUI)"
    model_id = "Qwen/Qwen-Image, Qwen/Qwen-Image-Edit"

    def __init__(self, settings: Settings):
        self.s = settings

    def _wf(self, edit: bool) -> Path:
        p = Path(self.s.image_workflow_edit if edit else self.s.image_workflow_t2i)
        return p if p.is_absolute() else ROOT / p

    def comfy_reachable(self) -> bool:
        try:
            return requests.get(f"{self.s.comfyui_url}/system_stats", timeout=2).ok
        except requests.RequestException:
            return False

    def info(self) -> ProviderInfo:
        if not self.comfy_reachable():
            return ProviderInfo("image", self.display_name, self.model_id, "none", OPEN_HEAVY, False, "unavailable",
                                f"ComfyUI is not running at {self.s.comfyui_url}. Qwen-Image is a 20B model: on a Mac it "
                                "realistically needs 32 GB+ unified memory (GGUF) and ~21+ GB of downloads.",
                                "Apache-2.0 (official Qwen repos). Re-check any GGUF/FP8 repackage's own terms.")
        missing = [p.name for p in (self._wf(False),) if not p.exists()]
        if missing:
            return ProviderInfo("image", self.display_name, self.model_id, "local", OPEN_HEAVY, False, "unavailable",
                                f"ComfyUI is running but workflow file missing: {missing[0]}. See workflows/README.md.",
                                "Apache-2.0 (official Qwen repos).")
        return ProviderInfo("image", self.display_name, self.model_id, "local", OPEN_HEAVY, True, "ready",
                            "ComfyUI reachable and text-to-image workflow found.", "Apache-2.0 (official Qwen repos).")

    def generate(self, prompt: str, width: int = 1024, height: int = 1024, steps: int = 20,
                 seed: int | None = None, input_image: bytes | None = None) -> dict:
        edit = input_image is not None
        wf_path = self._wf(edit)
        if not self.comfy_reachable():
            raise ProviderUnavailable(f"ComfyUI is not running at {self.s.comfyui_url}.")
        if not wf_path.exists():
            raise ProviderUnavailable(f"Workflow file not found: {wf_path.name}. See workflows/README.md.")
        seed = random.randint(0, 2**31 - 1) if seed is None else seed
        values = {"prompt": prompt, "seed": seed, "width": width, "height": height, "steps": steps}
        base = self.s.comfyui_url
        try:
            if edit:
                name = f"upload_{uuid.uuid4().hex[:8]}.png"
                r = requests.post(f"{base}/upload/image", files={"image": (name, input_image, "image/png")}, timeout=60)
                r.raise_for_status()
                values["image"] = r.json().get("name", name)
            workflow = fill_placeholders(json.loads(wf_path.read_text()), values)
            r = requests.post(f"{base}/prompt", json={"prompt": workflow}, timeout=30)
            if r.status_code >= 400:
                raise ProviderError(f"ComfyUI rejected the workflow: {r.text[:300]}")
            pid = r.json()["prompt_id"]
            deadline = time.time() + self.s.image_timeout
            while time.time() < deadline:
                hist = requests.get(f"{base}/history/{pid}", timeout=15).json().get(pid)
                if hist and hist.get("outputs"):
                    for out in hist["outputs"].values():
                        for img in out.get("images", []):
                            raw = requests.get(f"{base}/view", params={
                                "filename": img["filename"], "subfolder": img.get("subfolder", ""),
                                "type": img.get("type", "output")}, timeout=60)
                            raw.raise_for_status()
                            dest = self.s.image_dir / f"qwen_{uuid.uuid4().hex[:10]}.png"
                            dest.write_bytes(raw.content)
                            return {"file": dest.name, "path": str(dest), "seed": seed, "mode": "image-edit" if edit else "text-to-image"}
                time.sleep(2)
            raise ProviderUnavailable("Image generation timed out. Raise IMAGE_TIMEOUT or lower resolution/steps.")
        except requests.RequestException as e:
            raise ProviderUnavailable(f"ComfyUI request failed: {e}") from None
