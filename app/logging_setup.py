import logging

from app.config import get_settings


def setup_logging() -> None:
    logging.basicConfig(
        level=getattr(logging, get_settings().log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # never log request bodies or API keys; keep noisy libs quiet
    logging.getLogger("httpx").setLevel(logging.WARNING)
