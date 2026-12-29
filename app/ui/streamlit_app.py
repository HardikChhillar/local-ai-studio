"""Streamlit front-end. It only talks to the FastAPI backend over HTTP (no business logic here)."""
import os
import uuid

import pandas as pd
import requests
import streamlit as st

BACKEND = os.environ.get("BACKEND_URL", "http://127.0.0.1:8000")
BADGE = {"free_and_locally_executable": "Free, runs locally", "open_weight_hardware_intensive": "Open weights, heavy hardware",
         "free_tier_hosted_service": "Free-tier hosted", "paid_hosted_api": "PAID hosted API"}

st.set_page_config(page_title="Local AI Studio", page_icon="🧠", layout="wide")


def call(method: str, path: str, timeout: int = 300, **kw):
    """Returns (ok, json_or_text). Never raises, so the UI can show a friendly message."""
    try:
        r = requests.request(method, BACKEND + path, timeout=timeout, **kw)
    except requests.RequestException:
        return False, f"Backend not reachable at {BACKEND}. Start it with: uvicorn app.main:app --port 8000"
    try:
        body = r.json()
    except ValueError:
        body = r.content
    if r.status_code >= 400:
        detail = body.get("detail", body) if isinstance(body, dict) else body
        return False, f"({r.status_code}) {detail}"
    return True, body


def provider_card(p: dict):
    icon = {"ready": "🟢", "unavailable": "🔴", "disabled": "⚪"}.get(p["status"], "⚪")
    st.markdown(f"**{icon} {p['display_name']}**  \n`{p['model_id']}`  \nMode: **{p['execution_mode']}** · "
                f"{BADGE.get(p['cost_class'], p['cost_class'])}  \nStatus: {p['status']}")
    st.caption(p["detail"])
    with st.expander("License note"):
        st.write(p["license_note"])


# ---------------- sidebar: status ----------------
ok, health = call("GET", "/health", timeout=5)
ok_m, models = call("GET", "/models", timeout=10)
with st.sidebar:
    st.title("🧠 Local AI Studio")
    st.subheader("System status")
    st.write(("🟢" if ok else "🔴") + " Backend")
    st.write(("🟢" if ok and health.get("ollama_reachable") else "🔴") + " Ollama")
    if not ok:
        st.error(health)
    installed = models.get("installed_ollama_models", []) if ok_m else []
    model = st.selectbox("Chat model (installed in Ollama)", installed or ["(none installed)"])
    mode_label = st.radio("Agent mode", ["Basic Chat", "LangChain Agent", "Deep Agent"])
    mode = {"Basic Chat": "basic", "LangChain Agent": "langchain", "Deep Agent": "deep"}[mode_label]
    if st.button("Test tool-calling of this model"):
        with st.spinner("Asking the model to call a tool..."):
            good, res = call("POST", "/models/probe-tools", params={"model": model})
        (st.success if good and res.get("tool_calling_works") else st.warning)(res if not good else res["detail"])
    if st.button("New conversation"):
        st.session_state.pop("cid", None)
        st.session_state.pop("history", None)
        st.rerun()

tab_chat, tab_img, tab_vid, tab_docs, tab_boq = st.tabs(
    ["💬 AI Chat", "🖼️ Image Generator", "🎬 Video Generator", "📄 Documents (RAG)", "🏗️ BOQ"])
providers = {p["task"]: p for p in models.get("providers", [])} if ok_m else {}

# ---------------- chat ----------------
with tab_chat:
    if "chat" in providers:
        provider_card(providers["chat"])
    st.session_state.setdefault("history", [])
    for m in st.session_state["history"]:
        with st.chat_message(m["role"]):
            st.write(m["content"])
            for w in m.get("warnings", []):
                st.warning(w)
            if m.get("tool_calls"):
                with st.expander(f"Tool calls ({m.get('tool_mode')})"):
                    st.json(m["tool_calls"])
            if m.get("plan"):
                with st.expander("Plan"):
                    st.table(pd.DataFrame(m["plan"]))
    if prompt := st.chat_input("Ask something, e.g. 'What is 17.5 * 4.2?' or 'Find a BOQ item for slab concrete'"):
        st.session_state["history"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)
        st.session_state.setdefault("cid", uuid.uuid4().hex)
        with st.chat_message("assistant"), st.spinner("Thinking (local models can be slow)..."):
            good, res = call("POST", "/chat", json={"message": prompt, "conversation_id": st.session_state["cid"],
                                                   "mode": mode, "model": model if installed else None})
        if good:
            st.session_state["history"].append({"role": "assistant", "content": res["reply"], "warnings": res["warnings"],
                                                "tool_calls": res["tool_calls"], "tool_mode": res["tool_mode"], "plan": res["plan"]})
        else:
            st.session_state["history"].append({"role": "assistant", "content": f"⚠️ {res}"})
        st.rerun()

# ---------------- image ----------------
with tab_img:
    if "image" in providers:
        provider_card(providers["image"])
    prompt = st.text_area("Describe the image", key="img_prompt", max_chars=2000)
    c1, c2, c3 = st.columns(3)
    w = c1.number_input("Width", 256, 2048, 1024, 64)
    h = c2.number_input("Height", 256, 2048, 1024, 64)
    steps = c3.number_input("Steps", 1, 100, 20)
    if st.button("Generate image") and prompt.strip():
        with st.spinner("Generating via ComfyUI (can take minutes)..."):
            good, res = call("POST", "/image/generate", timeout=1000, json={"prompt": prompt, "width": int(w), "height": int(h), "steps": int(steps)})
        if good:
            st.image(requests.get(BACKEND + res["url"], timeout=60).content, caption=f"seed {res['seed']}")
        else:
            st.error(res)
    st.divider()
    st.caption("Image editing (image-to-image) needs an edit workflow in ComfyUI - see workflows/README.md")
    up = st.file_uploader("Image to edit", type=["png", "jpg", "jpeg"], key="edit_up")
    ep = st.text_input("Edit instruction", key="edit_prompt")
    if st.button("Edit image") and up and ep.strip():
        with st.spinner("Editing..."):
            good, res = call("POST", "/image/edit", timeout=1000, params={"prompt": ep}, files={"file": (up.name, up.getvalue())})
        if good:
            st.image(requests.get(BACKEND + res["url"], timeout=60).content)
        else:
            st.error(res)

# ---------------- video ----------------
with tab_vid:
    if "video" in providers:
        provider_card(providers["video"])
        if providers["video"]["status"] != "ready":
            st.info("Video generation is switched off. This is intentional: the hosted API is paid, and the open weights are far too large for an M1 Mac.")
    vp = st.text_area("Describe the video", key="vid_prompt", max_chars=2000)
    dur = st.slider("Duration (seconds)", 2, 15, 5)
    approve = st.checkbox("I understand this is a PAID API call and I approve it")
    if st.button("Generate video") and vp.strip():
        with st.spinner("Contacting video API..."):
            good, res = call("POST", "/video/generate", timeout=900, json={"prompt": vp, "duration_s": dur, "confirm_paid_call": approve})
        if good:
            st.video(requests.get(BACKEND + res["url"], timeout=120).content)
            st.caption(f"Estimated cost: ${res['estimated_cost_usd']}")
        else:
            st.error(res)

# ---------------- documents ----------------
with tab_docs:
    f = st.file_uploader("Upload a PDF, CSV, .txt or .md file", type=["pdf", "csv", "txt", "md"])
    if f and st.button("Index document"):
        with st.spinner("Extracting and embedding locally..."):
            good, res = call("POST", "/documents/upload", files={"file": (f.name, f.getvalue())})
        (st.success if good else st.error)(("Already indexed (not re-embedded)." if good and res["duplicate"] else f"Indexed {res['chunks']} chunks.") if good else res)
    good, docs = call("GET", "/documents")
    if good and docs:
        st.dataframe(pd.DataFrame(docs)[["id", "filename", "n_chunks", "created_at"]], hide_index=True)
    q = st.text_input("Ask about your documents")
    if st.button("Answer") and q.strip():
        with st.spinner("Searching and answering..."):
            good, res = call("POST", "/documents/search", json={"query": q, "answer": True, "model": model if installed else None})
        if good:
            (st.write if res["grounded"] else st.warning)(res["answer"])
            for s_ in res["sources"]:
                with st.expander(f"{s_['filename']} p.{s_['page']} - score {s_['score']}"):
                    st.write(s_["excerpt"])
        else:
            st.error(res)

# ---------------- BOQ ----------------
with tab_boq:
    st.warning("All BOQ rates are SAMPLE demo numbers - not real prices.")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Match an activity")
        bq = st.text_input("Description", "concrete for slab")
        bu = st.text_input("Expected unit (optional)", "")
        if st.button("Match"):
            good, res = call("POST", "/boq/match", json={"query": bq, "top_k": 5, "expected_unit": bu or None})
            if good:
                st.caption(f"Method: {res['method']}")
                for w in res["warnings"]:
                    st.warning(w)
                st.dataframe(pd.DataFrame(res["results"])[["activity_code", "description", "unit", "rate", "score", "unit_mismatch"]], hide_index=True)
            else:
                st.error(res)
    with c2:
        st.subheader("Quantity and cost")
        good, formulas = call("GET", "/boq/formulas")
        if good:
            names = list(formulas)
            fname = st.selectbox("Formula", names, index=names.index("volume_box") if "volume_box" in names else 0)  # matches SAMPLE-005 (m3)
            st.caption(f"{formulas[fname]['text']}  ->  {formulas[fname]['unit']}")
            code = st.text_input("Activity code", "SAMPLE-005")
            dims = {p: st.number_input(f"{p} (m)", 0.0, 1e6, 1.0, key=f"d_{p}") for p in formulas[fname]["params"] + formulas[fname].get("optional", [])}
            waste = st.slider("Wastage %", 0, 30, 0)
            if st.button("Calculate"):
                good, res = call("POST", "/boq/calculate", json={"activity_code": code, "formula": fname, "dimensions": dims, "wastage_percent": waste})
                if good:
                    st.session_state.setdefault("lines", []).append(res)
                else:
                    st.error(res)
    if st.session_state.get("lines"):
        st.subheader("Estimate lines")
        st.dataframe(pd.DataFrame(st.session_state["lines"])[["activity_code", "description", "unit", "quantity", "rate", "cost"]], hide_index=True)
        fmt = st.radio("Export as", ["csv", "xlsx"], horizontal=True)
        good, res = call("POST", "/boq/export", json={"lines": st.session_state["lines"], "format": fmt})
        if good:
            st.download_button(f"Download {fmt.upper()}", res, file_name=f"boq_estimate.{fmt}")
        if st.button("Clear lines"):
            st.session_state["lines"] = []
            st.rerun()
