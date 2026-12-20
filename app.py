"""
DocMind RAG - chat with your PDF.

Pipeline:
  PDF upload -> text extraction (pypdf) -> token-based chunking (tiktoken)
  -> embeddings (fastembed, ONNX, open source) -> FAISS vector index
  -> top-k retrieval -> answer from an open-source LLM served by Groq.
"""

import os
import re
import time
from io import BytesIO

import faiss
import numpy as np
import streamlit as st
from groq import Groq
from pypdf import PdfReader

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="DocMind RAG",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"  # small, fast, open source (384 dims)

PRESET_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]
CUSTOM_OPTION = "✏️ Custom model name..."

# --------------------------------------------------------------------------
# Styling (animations, gradients, responsive layout)
# --------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Poppins', sans-serif; }

/* Animated background */
.stApp {
    background: linear-gradient(-45deg, #0b0b2b, #1a1040, #0d2349, #201046);
    background-size: 400% 400%;
    animation: bgShift 22s ease infinite;
    color: #e9eaff;
}
@keyframes bgShift {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

#MainMenu, footer { visibility: hidden; }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2rem; padding-bottom: 6rem; max-width: 1100px; }

/* Text colors */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4,
[data-testid="stMarkdownContainer"] h5,
[data-testid="stMarkdownContainer"] h6,
[data-testid="stMarkdownContainer"] strong,
[data-testid="stWidgetLabel"] *,
label, .stCaption, [data-testid="stCaptionContainer"] * { color: #e9eaff !important; }

/* Hero */
.hero {
    text-align: center;
    padding: 2.2rem 1.2rem 1.6rem 1.2rem;
    animation: fadeInUp .8s ease both;
}
.hero-badge {
    display: inline-block;
    padding: 6px 16px;
    border-radius: 999px;
    font-size: .78rem;
    font-weight: 500;
    color: #c9f7ff;
    background: rgba(0, 220, 255, .12);
    border: 1px solid rgba(0, 220, 255, .35);
    margin-bottom: 1rem;
    animation: pulseGlow 3s ease-in-out infinite;
}
.hero h1 {
    font-size: clamp(2rem, 5vw, 3.6rem);
    font-weight: 800;
    margin: 0;
    line-height: 1.1;
    color: #ffffff;
}
.hero h1 span {
    background: linear-gradient(90deg, #ff6ec7, #8b5cf6, #22d3ee, #ff6ec7);
    background-size: 300% 100%;
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: gradientText 6s linear infinite;
}
.hero p {
    max-width: 640px;
    margin: .9rem auto 0 auto;
    color: #b9bce8;
    font-size: clamp(.9rem, 2vw, 1.05rem);
}
@keyframes gradientText { to { background-position: 300% 0; } }
@keyframes pulseGlow {
    0%, 100% { box-shadow: 0 0 0 0 rgba(0, 220, 255, .35); }
    50%      { box-shadow: 0 0 18px 4px rgba(0, 220, 255, .25); }
}
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(18px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* Cards */
.card-row { display: flex; gap: 16px; flex-wrap: wrap; margin: 1rem 0 1.4rem 0; }
.card {
    flex: 1 1 220px;
    padding: 1.2rem 1.3rem;
    border-radius: 18px;
    background: rgba(255, 255, 255, .06);
    border: 1px solid rgba(255, 255, 255, .12);
    backdrop-filter: blur(8px);
    transition: transform .25s ease, box-shadow .25s ease, border-color .25s ease;
    animation: fadeInUp .8s ease both;
}
.card:hover {
    transform: translateY(-6px);
    border-color: rgba(139, 92, 246, .7);
    box-shadow: 0 12px 30px rgba(139, 92, 246, .28);
}
.card .icon { font-size: 1.8rem; }
.card h4 { margin: .4rem 0 .2rem 0; color: #fff; font-size: 1.02rem; font-weight: 600; }
.card p { margin: 0; color: #b9bce8; font-size: .86rem; }

.stat {
    flex: 1 1 130px;
    text-align: center;
    padding: 1rem .6rem;
    border-radius: 16px;
    background: linear-gradient(135deg, rgba(139, 92, 246, .28), rgba(34, 211, 238, .18));
    border: 1px solid rgba(255, 255, 255, .14);
    animation: fadeInUp .7s ease both;
    transition: transform .25s ease;
}
.stat:hover { transform: scale(1.05); }
.stat b { display: block; font-size: 1.6rem; color: #fff; font-weight: 700; }
.stat small { color: #c3c6f2; font-size: .75rem; letter-spacing: .04em; text-transform: uppercase; }

/* Pills in sidebar */
.pill {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: .76rem;
    font-weight: 500;
    margin: 2px 0 8px 0;
}
.pill.ok   { background: rgba(34, 197, 94, .16);  color: #86efac; border: 1px solid rgba(34, 197, 94, .4); }
.pill.warn { background: rgba(250, 204, 21, .14); color: #fde68a; border: 1px solid rgba(250, 204, 21, .4); }
.pill.bad  { background: rgba(239, 68, 68, .14);  color: #fca5a5; border: 1px solid rgba(239, 68, 68, .4); }

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #170d3a 0%, #0c1b3f 100%);
    border-right: 1px solid rgba(255, 255, 255, .08);
}
[data-testid="stSidebar"] .block-container { padding-top: 1rem; }
.side-title {
    font-weight: 700; font-size: 1.25rem; color: #fff;
    background: linear-gradient(90deg, #ff6ec7, #22d3ee);
    -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* Inputs */
div[data-baseweb="input"], div[data-baseweb="base-input"],
div[data-baseweb="select"] > div, div[data-baseweb="textarea"] {
    background: #1d1b4a !important;
    border-color: rgba(255, 255, 255, .22) !important;
    border-radius: 12px !important;
}
input, textarea {
    background: transparent !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    caret-color: #22d3ee !important;
}
input::placeholder, textarea::placeholder {
    color: #9a9ed6 !important;
    -webkit-text-fill-color: #9a9ed6 !important;
    opacity: 1 !important;
}
div[data-baseweb="select"] * { color: #ffffff !important; }
div[data-baseweb="select"] svg, div[data-baseweb="input"] svg { fill: #ffffff !important; color: #ffffff !important; }
div[data-baseweb="input"] button { background: transparent !important; }
div[data-baseweb="input"]:focus-within { border-color: #8b5cf6 !important; box-shadow: 0 0 0 2px rgba(139, 92, 246, .35); }

/* Dropdown list of the model selector */
div[data-baseweb="popover"], div[data-baseweb="popover"] ul, div[data-baseweb="menu"] { background: #1d1b4a !important; }
div[data-baseweb="popover"] li, div[data-baseweb="popover"] li * { color: #ffffff !important; background: transparent !important; }
div[data-baseweb="popover"] li:hover, div[data-baseweb="popover"] li[aria-selected="true"] { background: rgba(139, 92, 246, .4) !important; }

/* Buttons */
.stButton > button, .stDownloadButton > button {
    width: 100%;
    border: none;
    border-radius: 14px;
    padding: .65rem 1rem;
    font-weight: 600;
    color: #fff !important;
    background: linear-gradient(90deg, #8b5cf6, #ec4899, #22d3ee);
    background-size: 200% 100%;
    transition: background-position .5s ease, transform .2s ease, box-shadow .2s ease;
}
.stButton > button:hover {
    background-position: 100% 0;
    transform: translateY(-2px);
    box-shadow: 0 10px 24px rgba(236, 72, 153, .35);
}
.stButton > button:active { transform: scale(.98); }

/* Uploader */
[data-testid="stFileUploaderDropzone"] {
    background: rgba(255, 255, 255, .05);
    border: 2px dashed rgba(139, 92, 246, .6);
    border-radius: 18px;
    transition: all .25s ease;
}
[data-testid="stFileUploaderDropzone"]:hover {
    background: rgba(139, 92, 246, .12);
    border-color: #22d3ee;
}
[data-testid="stFileUploaderDropzone"] * { color: #e9eaff !important; }
[data-testid="stFileUploaderDropzone"] button {
    color: #fff !important;
    background: #2a2766 !important;
    border: 1px solid rgba(255, 255, 255, .25) !important;
}
[data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFile"] > div {
    background: #1d1b4a !important;
    border-radius: 10px;
}
[data-testid="stFileUploaderFile"] * { color: #ffffff !important; }
[data-testid="stFileUploaderFile"] svg { fill: #ffffff !important; }

/* Chat */
[data-testid="stChatMessage"] {
    background: rgba(255, 255, 255, .06);
    border: 1px solid rgba(255, 255, 255, .1);
    border-radius: 18px;
    padding: 1rem 1.1rem;
    margin-bottom: .8rem;
    animation: fadeInUp .45s ease both;
}
[data-testid="stBottom"] > div { background: transparent; }
[data-testid="stChatInput"], [data-testid="stChatInput"] > div,
[data-testid="stChatInput"] div[data-baseweb="textarea"],
[data-testid="stChatInput"] div[data-baseweb="base-input"] {
    background: #1d1b4a !important;
    border-radius: 18px !important;
}
[data-testid="stChatInput"] { border: 1px solid rgba(139, 92, 246, .65); }
[data-testid="stChatInput"] textarea {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}
[data-testid="stChatInput"] button { background: linear-gradient(90deg, #8b5cf6, #ec4899) !important; }
[data-testid="stChatInput"] button svg { fill: #ffffff !important; color: #ffffff !important; }

/* Alerts */
[data-testid="stAlert"] {
    background: #2b1b4f !important;
    border: 1px solid rgba(255, 255, 255, .22);
    border-radius: 12px;
}
[data-testid="stAlert"] * { color: #ffffff !important; }

/* Expander */
[data-testid="stExpander"], [data-testid="stExpander"] details {
    border-radius: 14px;
    border: 1px solid rgba(255, 255, 255, .14);
    background: #17153f !important;
}
[data-testid="stExpander"] summary { background: transparent !important; }
[data-testid="stExpander"] summary * { color: #e9eaff !important; }
[data-testid="stExpander"] svg { fill: #e9eaff !important; }

.src {
    border-left: 3px solid #22d3ee;
    padding: .4rem .8rem;
    margin: .5rem 0;
    background: rgba(255, 255, 255, .04);
    border-radius: 0 10px 10px 0;
    font-size: .85rem;
    color: #d6d8ff;
}
.src b { color: #ffffff; }

/* Mobile */
@media (max-width: 768px) {
    .block-container { padding-left: .9rem; padding-right: .9rem; padding-top: 1rem; }
    .hero { padding: 1.2rem .4rem; }
    .card, .stat { flex: 1 1 100%; }
    [data-testid="stChatMessage"] { padding: .7rem .8rem; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Cached resources
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_embedder():
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=EMBED_MODEL_NAME)


@st.cache_resource(show_spinner=False)
def load_tokenizer():
    """Token counter used for chunking. Falls back to words if unavailable."""
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


# --------------------------------------------------------------------------
# RAG helpers
# --------------------------------------------------------------------------
def extract_pages(files):
    """Return a list of (filename, page_number, text) for every page."""
    pages = []
    for f in files:
        reader = PdfReader(BytesIO(f.getvalue()))
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = re.sub(r"\s+", " ", text).strip()
            if text:
                pages.append((f.name, i, text))
    return pages


def chunk_pages(pages, chunk_size, overlap):
    """Token-based sliding window chunking that keeps page metadata."""
    enc = load_tokenizer()
    step = max(chunk_size - overlap, 1)
    chunks, total_tokens = [], 0

    for source, page_no, text in pages:
        ids = enc.encode(text) if enc else text.split()
        total_tokens += len(ids)
        for start in range(0, len(ids), step):
            window = ids[start : start + chunk_size]
            if not window:
                break
            piece = enc.decode(window) if enc else " ".join(window)
            piece = piece.strip()
            if len(piece) > 20:
                chunks.append({"text": piece, "source": source, "page": page_no})
            if start + chunk_size >= len(ids):
                break
    return chunks, total_tokens


def build_index(chunks, progress_cb=None):
    embedder = load_embedder()
    texts = [c["text"] for c in chunks]
    vectors, batch = [], 32
    for i in range(0, len(texts), batch):
        vectors.extend(list(embedder.embed(texts[i : i + batch])))
        if progress_cb:
            progress_cb(min((i + batch) / len(texts), 1.0))
    matrix = np.array(vectors, dtype="float32")
    faiss.normalize_L2(matrix)
    index = faiss.IndexFlatIP(matrix.shape[1])  # cosine similarity
    index.add(matrix)
    return index, matrix.shape[1]


def retrieve(question, top_k):
    embedder = load_embedder()
    q = np.array(list(embedder.embed([question])), dtype="float32")
    faiss.normalize_L2(q)
    scores, ids = st.session_state.index.search(q, top_k)
    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx >= 0:
            item = dict(st.session_state.chunks[idx])
            item["score"] = float(score)
            results.append(item)
    return results


def strip_think(text):
    """Hide <think> blocks that some reasoning models emit."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "<think>" in text:
        text = text.split("<think>")[0]
    return text.strip()


def friendly_error(err):
    raw = str(err)
    msg = raw.lower()
    detail = f"\n\n`{raw[:300]}`"
    if "401" in msg or "invalid_api_key" in msg or "invalid api key" in msg:
        return ("🔑 The API key was rejected. Open the sidebar and paste your own "
                "Groq API key (free at console.groq.com)." + detail)
    if "429" in msg or "rate limit" in msg or "rate_limit" in msg:
        return "⏳ Rate limit reached. Wait a moment, or use your own API key from the sidebar." + detail
    if "model" in msg and ("not found" in msg or "decommission" in msg
                           or "does not exist" in msg or "not supported" in msg
                           or "no access" in msg):
        return ("🤖 Groq does not accept this model name with this key. Click "
                "'Load models available to my key' in the sidebar and pick one." + detail)
    return "⚠️ Something went wrong while calling Groq." + detail


def get_default_key():
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
        if key:
            return key
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY", "")


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
defaults = {"index": None, "chunks": [], "stats": None, "messages": [], "doc_sig": None, "live_models": []}
for k, v in defaults.items():
    st.session_state.setdefault(k, v)


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="side-title">🧠 DocMind RAG</div>', unsafe_allow_html=True)
    st.caption("Settings")

    st.markdown("##### 🔑 Groq API key")
    user_key = st.text_input(
        "Your Groq API key",
        type="password",
        placeholder="gsk_...",
        help="Optional. If filled, this key is used instead of the app's default key.",
        label_visibility="collapsed",
    )
    default_key = get_default_key()
    active_key = user_key.strip() or default_key

    if user_key.strip():
        st.markdown('<span class="pill ok">Using your key</span>', unsafe_allow_html=True)
    elif default_key:
        st.markdown('<span class="pill warn">Using the app\'s default key</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="pill bad">No key found. Add one above</span>', unsafe_allow_html=True)

    st.markdown("##### 🤖 Model")
    model_options = st.session_state.live_models or PRESET_MODELS
    choice = st.selectbox("Model", model_options + [CUSTOM_OPTION], label_visibility="collapsed")
    if st.session_state.live_models:
        st.caption(f"{len(st.session_state.live_models)} models loaded from your key")
    if st.button("🔄 Load models available to my key"):
        if not active_key:
            st.warning("Add an API key first.")
        else:
            try:
                ids = [m.id for m in Groq(api_key=active_key).models.list().data]
                skip = ("whisper", "orpheus", "guard", "tts", "playai")
                ids = [i for i in ids if not any(x in i for x in skip)]
                ids.sort(key=lambda i: (i not in PRESET_MODELS, i))
                st.session_state.live_models = ids
                st.rerun()
            except Exception as e:
                st.error(friendly_error(e))
    if choice == CUSTOM_OPTION:
        model_name = st.text_input(
            "Custom model name",
            placeholder="e.g. llama-3.3-70b-versatile",
        ).strip()
    else:
        model_name = choice

    with st.expander("⚙️ Advanced settings"):
        chunk_size = st.slider("Chunk size (tokens)", 100, 1000, 400, 50)
        overlap = st.slider("Chunk overlap (tokens)", 0, 300, 60, 10)
        top_k = st.slider("Chunks to retrieve", 1, 10, 4)
        temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)

    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.caption("Embeddings: BAAI/bge-small-en-v1.5 · Vector DB: FAISS · LLM: Groq")


# --------------------------------------------------------------------------
# Hero
# --------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="hero-badge">⚡ Groq · FAISS · Open-source models</div>
        <h1>Chat with your <span>PDF</span></h1>
        <p>Upload a document, let the app index it, then ask questions.
        Answers come only from your file, with page references.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# Upload + indexing
# --------------------------------------------------------------------------
files = st.file_uploader(
    "Drop your PDF here",
    type=["pdf"],
    accept_multiple_files=True,
    label_visibility="collapsed",
)

if files:
    signature = (tuple((f.name, f.size) for f in files), chunk_size, overlap)
    needs_processing = st.session_state.doc_sig != signature

    if st.button("🚀 Process document" if needs_processing else "🔄 Re-process document"):
        with st.status("Processing your document...", expanded=True) as status:
            try:
                st.write("📄 Extracting text from PDF...")
                pages = extract_pages(files)
                if not pages:
                    status.update(label="No text found", state="error")
                    st.error("This PDF has no selectable text (it may be a scanned image). "
                             "Try a text-based PDF or run OCR on it first.")
                    st.stop()

                st.write("✂️ Tokenizing and splitting into chunks...")
                chunks, total_tokens = chunk_pages(pages, chunk_size, overlap)

                st.write("🧬 Creating embeddings (first run downloads the model, please wait)...")
                bar = st.progress(0.0)
                index, dim = build_index(chunks, progress_cb=bar.progress)

                st.write("💾 Stored in FAISS vector index.")
                st.session_state.index = index
                st.session_state.chunks = chunks
                st.session_state.doc_sig = signature
                st.session_state.messages = []
                st.session_state.stats = {
                    "pages": len(pages),
                    "chunks": len(chunks),
                    "tokens": total_tokens,
                    "dim": dim,
                }
                status.update(label="Document ready ✅", state="complete", expanded=False)
            except Exception as e:
                status.update(label="Processing failed", state="error")
                st.error(f"Could not process the PDF: {e}")
                st.stop()
        st.balloons()

# --------------------------------------------------------------------------
# Stats / empty state
# --------------------------------------------------------------------------
if st.session_state.stats:
    s = st.session_state.stats
    st.markdown(
        f"""
        <div class="card-row">
            <div class="stat"><b>{s['pages']}</b><small>Pages</small></div>
            <div class="stat"><b>{s['chunks']}</b><small>Chunks</small></div>
            <div class="stat"><b>{s['tokens']:,}</b><small>Tokens</small></div>
            <div class="stat"><b>{s['dim']}</b><small>Vector dims</small></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
        <div class="card-row">
            <div class="card"><div class="icon">📤</div><h4>1. Upload</h4>
                <p>Add one or more text-based PDF files.</p></div>
            <div class="card"><div class="icon">🧬</div><h4>2. Process</h4>
                <p>Text is split into chunks, embedded and saved in FAISS.</p></div>
            <div class="card"><div class="icon">💬</div><h4>3. Ask</h4>
                <p>Get answers grounded in your file, with page numbers.</p></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------------------
# Chat
# --------------------------------------------------------------------------
for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar="🧑‍💻" if m["role"] == "user" else "🧠"):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("📚 Sources used"):
                for src in m["sources"]:
                    st.markdown(
                        f'<div class="src"><b>{src["source"]} · page {src["page"]}</b> '
                        f'(match {src["score"]:.2f})<br>{src["text"][:350]}...</div>',
                        unsafe_allow_html=True,
                    )

question = st.chat_input(
    "Ask something about your document..."
    if st.session_state.index is not None
    else "Process a document first...",
    disabled=st.session_state.index is None,
)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="🧠"):
        if not active_key:
            st.error("🔑 No Groq API key found. Paste your key in the sidebar.")
            st.stop()
        if not model_name:
            st.error("🤖 Enter a model name in the sidebar.")
            st.stop()

        try:
            with st.spinner("Searching your document..."):
                hits = retrieve(question, top_k)

            context = "\n\n".join(
                f"[{h['source']} - page {h['page']}]\n{h['text']}" for h in hits
            )
            system_prompt = (
                "You are a careful assistant that answers questions using ONLY the "
                "document excerpts provided. If the answer is not in the excerpts, say "
                "you could not find it in the document. Mention page numbers when useful. "
                "Keep answers clear and well organised.\n\n"
                f"DOCUMENT EXCERPTS:\n{context}"
            )
            history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages[:-1][-6:]
            ]
            messages = [{"role": "system", "content": system_prompt}] + history + [
                {"role": "user", "content": question}
            ]

            client = Groq(api_key=active_key)
            kwargs = dict(
                model=model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=2048,
                stream=True,
            )
            if "gpt-oss" in model_name:
                kwargs["extra_body"] = {"reasoning_effort": "low"}
            stream = client.chat.completions.create(**kwargs)

            box, full = st.empty(), ""
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    full += delta
                    shown = strip_think(full)
                    box.markdown((shown or "💭 Thinking...") + " ▌")
            answer = strip_think(full) or "I could not generate an answer. Try another model."
            box.markdown(answer)

            with st.expander("📚 Sources used"):
                for h in hits:
                    st.markdown(
                        f'<div class="src"><b>{h["source"]} · page {h["page"]}</b> '
                        f'(match {h["score"]:.2f})<br>{h["text"][:350]}...</div>',
                        unsafe_allow_html=True,
                    )

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": hits}
            )
        except Exception as e:
            err = friendly_error(e)
            st.error(err)
            st.session_state.messages.append({"role": "assistant", "content": err})
