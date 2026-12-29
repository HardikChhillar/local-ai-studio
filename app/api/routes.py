import logging

from fastapi import APIRouter, File, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse

from app.api import schemas as sc
from app.config import get_settings
from app.database import db
from app.models.base import ProviderError
from app.rag import store
from app.rag.embeddings import EmbedderUnavailable
from app.rag.loader import UnsupportedFile
from app.services import chat_service, container, document_service
from app.tools import boq as boq_mod
from app.tools.calc import calculate

log = logging.getLogger(__name__)
router = APIRouter()


def provider_http_error(e: ProviderError) -> HTTPException:
    return HTTPException(status_code=e.status_code, detail=str(e))


# ---- system ---------------------------------------------------------------
@router.get("/health", tags=["system"])
def health():
    chat = container.get_router().chat
    return {"backend": "ok", "ollama_reachable": chat.is_reachable(), "chat_model": get_settings().chat_model}


@router.get("/models", tags=["system"])
def models():
    r = container.get_router()
    try:
        installed = r.chat.installed_models()
    except ProviderError:
        installed = []
    return {"installed_ollama_models": installed, "providers": [p.to_dict() for p in r.status()]}


@router.post("/models/probe-tools", tags=["system"])
def probe_tools(model: str | None = None):
    """Checks whether the chat model really produces a valid tool call."""
    try:
        return container.get_router().chat.probe_tool_calling(model)
    except ProviderError as e:
        raise provider_http_error(e)


@router.post("/router/suggest", tags=["system"])
def route_hint(req: sc.RouteHintRequest):
    return container.get_router().suggest_task(req.text)


# ---- chat -----------------------------------------------------------------
@router.post("/chat", response_model=sc.ChatResponse, tags=["chat"])
def chat(req: sc.ChatRequest):
    try:
        return chat_service.handle_chat(req.message, req.conversation_id, req.mode, req.model)
    except ProviderError as e:
        raise provider_http_error(e)
    except ValueError as e:
        raise HTTPException(422, str(e))


@router.get("/conversations", tags=["chat"])
def conversations():
    return db.list_conversations()


@router.get("/conversations/{conversation_id}", tags=["chat"])
def conversation(conversation_id: str):
    msgs = db.get_messages(conversation_id)
    if not msgs:
        raise HTTPException(404, "Conversation not found.")
    return msgs


# ---- tools ----------------------------------------------------------------
@router.post("/tools/calculate", response_model=sc.CalculateResponse, tags=["tools"])
def tools_calculate(req: sc.CalculateRequest):
    try:
        return {"expression": req.expression, "result": calculate(req.expression)}
    except ValueError as e:
        raise HTTPException(422, str(e))


# ---- documents ------------------------------------------------------------
@router.post("/documents/upload", status_code=201, tags=["documents"])
async def upload(file: UploadFile = File(...)):
    s = get_settings()
    data = await file.read(s.max_upload_mb * 1024 * 1024 + 1)  # never read more than limit+1 bytes
    try:
        res = document_service.ingest(file.filename or "upload", data)
    except OverflowError as e:
        raise HTTPException(413, str(e))
    except (UnsupportedFile, ValueError) as e:
        raise HTTPException(422, str(e))
    except EmbedderUnavailable as e:
        raise HTTPException(503, str(e))
    return res


@router.get("/documents", tags=["documents"])
def documents():
    return store.list_documents()


@router.delete("/documents/{doc_id}", tags=["documents"])
def delete_document(doc_id: int):
    if not store.delete_document(doc_id):
        raise HTTPException(404, "Document not found.")
    return {"deleted": doc_id}


@router.post("/documents/search", tags=["documents"])
def documents_search(req: sc.SearchRequest):
    try:
        if req.answer:
            return document_service.answer(req.query, req.model)
        return {"results": document_service.search(req.query, req.top_k)}
    except EmbedderUnavailable as e:
        raise HTTPException(503, str(e))
    except ProviderError as e:
        raise provider_http_error(e)


# ---- BOQ ------------------------------------------------------------------
@router.post("/boq/match", tags=["boq"])
def boq_match(req: sc.BoqMatchRequest):
    try:
        return container.get_matcher().match(req.query, req.top_k, req.expected_unit)
    except boq_mod.BoqError as e:
        raise HTTPException(422, str(e))


@router.post("/boq/calculate", tags=["boq"])
def boq_calculate(req: sc.BoqCalculateRequest):
    try:
        return boq_mod.estimate(container.get_matcher(), req.activity_code, req.formula, req.dimensions,
                                req.wastage_percent, req.apply_quantity_factor)
    except boq_mod.BoqError as e:
        raise HTTPException(422, str(e))


@router.get("/boq/formulas", tags=["boq"])
def boq_formulas():
    return boq_mod.FORMULAS


@router.post("/boq/export", tags=["boq"])
def boq_export(req: sc.BoqExportRequest):
    try:
        body, mime, name = boq_mod.export_lines(req.lines, req.format)
    except boq_mod.BoqError as e:
        raise HTTPException(422, str(e))
    return Response(body, media_type=mime, headers={"Content-Disposition": f'attachment; filename="{name}"'})


# ---- image / video (separate services behind the same API) -----------------
@router.post("/image/generate", tags=["image"])
def image_generate(req: sc.ImageRequest):
    try:
        res = container.get_router().image.generate(req.prompt, req.width, req.height, req.steps, req.seed)
    except ProviderError as e:
        raise provider_http_error(e)
    return {**res, "url": f"/outputs/images/{res['file']}"}


@router.post("/image/edit", tags=["image"])
async def image_edit(prompt: str, file: UploadFile = File(...)):
    if not prompt.strip() or len(prompt) > 2000:
        raise HTTPException(422, "Prompt must be 1-2000 characters.")
    data = await file.read(10 * 1024 * 1024 + 1)
    if len(data) > 10 * 1024 * 1024 or not data.startswith((b"\x89PNG", b"\xff\xd8")):
        raise HTTPException(422, "Upload a PNG or JPEG under 10 MB.")
    try:
        res = container.get_router().image.generate(prompt, input_image=data)
    except ProviderError as e:
        raise provider_http_error(e)
    return {**res, "url": f"/outputs/images/{res['file']}"}


@router.post("/video/generate", tags=["video"])
def video_generate(req: sc.VideoRequest):
    try:
        res = container.get_router().video.generate(req.prompt, req.duration_s, req.confirm_paid_call)
    except ProviderError as e:
        raise provider_http_error(e)
    return {**res, "url": f"/outputs/videos/{res['file']}"}


@router.get("/outputs/{kind}/{name}", tags=["image", "video"])
def get_output(kind: str, name: str):
    s = get_settings()
    base = {"images": s.image_dir, "videos": s.video_dir}.get(kind)
    if base is None or "/" in name or "\\" in name or name.startswith("."):
        raise HTTPException(404, "Not found.")
    path = (base / name).resolve()
    if base.resolve() not in path.parents or not path.is_file():
        raise HTTPException(404, "Not found.")
    return FileResponse(path)
