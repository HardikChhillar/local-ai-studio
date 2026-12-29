from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    mode: Literal["basic", "langchain", "deep"] = "basic"
    model: str | None = Field(default=None, max_length=100)


class ChatResponse(BaseModel):
    conversation_id: str
    reply: str
    model: str
    mode_requested: str
    mode_used: str
    tool_mode: Literal["none", "llm_tool_calling", "deterministic_fallback"]
    tool_calls: list[dict] = []
    plan: list[dict] | None = None
    warnings: list[str] = []


class CalculateRequest(BaseModel):
    expression: str = Field(min_length=1, max_length=200)


class CalculateResponse(BaseModel):
    expression: str
    result: float


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=20)
    answer: bool = False
    model: str | None = Field(default=None, max_length=100)


class BoqMatchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=25)
    expected_unit: str | None = Field(default=None, max_length=10)


class BoqCalculateRequest(BaseModel):
    activity_code: str = Field(min_length=1, max_length=40)
    formula: str = Field(min_length=1, max_length=40)
    dimensions: dict[str, float] = Field(default_factory=dict)
    wastage_percent: float = Field(default=0, ge=0, le=100)
    apply_quantity_factor: bool = False


class BoqExportRequest(BaseModel):
    lines: list[dict] = Field(min_length=1, max_length=500)
    format: Literal["csv", "xlsx"] = "csv"


class ImageRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    width: int = Field(default=1024, ge=256, le=2048)
    height: int = Field(default=1024, ge=256, le=2048)
    steps: int = Field(default=20, ge=1, le=100)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)


class VideoRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    duration_s: int = Field(default=5, ge=2, le=15)
    confirm_paid_call: bool = False


class RouteHintRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
