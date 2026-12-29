"""Video provider: MiniMax-H3 (Hailuo 3.0).

Facts (see README): open weights exist (33B, restricted community license, 768p cap) but are far beyond a
MacBook. The hosted API is PAID. Therefore:
  * local mode  -> reports 'unavailable' (no local inference code is shipped; we cannot verify one on your hardware)
  * api mode    -> disabled unless a key AND MINIMAX_ALLOW_PAID_CALLS=true AND per-request confirmation.
The API request/response field names below are ASSUMPTIONS from third-party docs and are UNTESTED.
Check MiniMax's official API reference before enabling.
"""
import logging
import time
import uuid

import requests

from app.config import Settings
from app.models.base import PAID_API, ConsentRequired, ProviderError, ProviderInfo, ProviderUnavailable

log = logging.getLogger(__name__)
MODEL_NAME = "MiniMax-H3"


class MiniMaxVideoProvider:
    task = "video"
    display_name = "MiniMax-H3 / Hailuo 3.0"

    def __init__(self, settings: Settings):
        self.s = settings

    def _api_configured(self) -> list[str]:
        missing = []
        if not self.s.minimax_api_key:
            missing.append("MINIMAX_API_KEY")
        if not (self.s.minimax_api_base_url and self.s.minimax_submit_path and self.s.minimax_query_path):
            missing.append("MINIMAX_API_BASE_URL / MINIMAX_SUBMIT_PATH / MINIMAX_QUERY_PATH (copy from MiniMax's official docs)")
        if not self.s.minimax_allow_paid_calls:
            missing.append("MINIMAX_ALLOW_PAID_CALLS=true")
        return missing

    def estimate_cost_usd(self, duration_s: int) -> float:
        return round(duration_s * self.s.minimax_price_per_second_usd, 2)

    def info(self) -> ProviderInfo:
        missing = self._api_configured()
        lic = ("MiniMax H3 Community License: excludes the US, EU, UK and South Korea without MiniMax's authorization; "
               "attribution and anti-distillation terms. Read the license yourself before downloading weights.")
        if not missing:
            return ProviderInfo("video", self.display_name, MODEL_NAME, "api", PAID_API, True, "ready",
                                "Paid API enabled. Every request still needs confirm_paid_call=true.", lic)
        return ProviderInfo("video", self.display_name, MODEL_NAME, "none", PAID_API, False, "disabled",
                            "Video generation is OFF. Local weights need a very large GPU (community FP8 files are ~31 GB) "
                            "and are not runnable on an M1 MacBook; the hosted API is paid and needs: " + "; ".join(missing), lic)

    def generate(self, prompt: str, duration_s: int = 5, confirm_paid_call: bool = False,
                 first_frame_b64: str | None = None) -> dict:
        missing = self._api_configured()
        if missing:
            raise ProviderUnavailable("Video generation is unavailable. Missing: " + "; ".join(missing))
        cost = self.estimate_cost_usd(duration_s)
        if not confirm_paid_call:
            raise ConsentRequired(f"This would be a PAID API call (estimated ${cost} for {duration_s}s at "
                                  f"${self.s.minimax_price_per_second_usd}/s - unverified price). "
                                  "Resend with confirm_paid_call=true to approve.")
        content = [{"type": "text", "text": prompt}]
        if first_frame_b64:
            content.append({"type": "first_frame", "image": first_frame_b64})  # ASSUMED schema
        headers = {"Authorization": f"Bearer {self.s.minimax_api_key}"}
        base = self.s.minimax_api_base_url.rstrip("/")
        try:
            r = requests.post(base + self.s.minimax_submit_path, headers=headers, timeout=60,
                              json={"model": MODEL_NAME, "content": content, "duration": duration_s})
            if r.status_code in (401, 403):
                raise ProviderUnavailable("MiniMax rejected the credentials.")
            if r.status_code == 429:
                raise ProviderUnavailable("MiniMax quota/rate limit reached.")
            r.raise_for_status()
            task_id = r.json()["task_id"]  # ASSUMED field name
            for _ in range(120):
                time.sleep(5)
                q = requests.get(base + self.s.minimax_query_path.format(task_id=task_id), headers=headers, timeout=30)
                q.raise_for_status()
                body = q.json()
                status = str(body.get("status", "")).lower()  # ASSUMED field names
                if status in ("success", "succeeded", "completed"):
                    video = requests.get(body["file_url"], timeout=300)
                    video.raise_for_status()
                    dest = self.s.video_dir / f"hailuo_{uuid.uuid4().hex[:10]}.mp4"
                    dest.write_bytes(video.content)
                    return {"file": dest.name, "path": str(dest), "estimated_cost_usd": cost}
                if status in ("failed", "error"):
                    raise ProviderError(f"MiniMax reported a failed task: {str(body)[:200]}")
            raise ProviderUnavailable("Video generation timed out while polling.")
        except (requests.RequestException, KeyError) as e:
            raise ProviderError(f"MiniMax API call failed or returned an unexpected format: {type(e).__name__}. "
                                "Verify the endpoint/fields against the official docs.") from None
