# ============================================================
#  Hybrid AI Assistant — RAG + General Knowledge
#  Features: Sidebar chat history, secure API key, PDF upload
#  Deploy-ready: Hugging Face Spaces + GitHub
# ============================================================

import os
import hashlib
import json
import datetime
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import chromadb
from google import genai
import fitz  # PyMuPDF — pip install pymupdf


# ============================================================
#  PAGE CONFIG
# ============================================================
st.set_page_config(page_title="Hybrid AI Assistant", page_icon="✦", layout="wide")


# ============================================================
#  CSS
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=DM+Sans:wght@300;400;500;600&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
#MainMenu, footer, header { visibility: hidden; }
.stApp { background: #f7f6f3; }

section[data-testid="stSidebar"] { background:#fff; border-right:1px solid #e8e8e6; }
section[data-testid="stSidebar"] .block-container { padding-top:1.5rem; }

.sidebar-title { font-family:'Instrument Serif',serif; font-size:1.5rem; color:#1a1a1a; margin-bottom:0.2rem; }
.sidebar-sub   { font-size:0.78rem; color:#999; margin-bottom:1rem; }

.pill-ok   { display:inline-block; background:#e8f5e9; color:#2e7d32; border-radius:20px; padding:3px 11px; font-size:0.78rem; font-weight:500; margin:2px 0; }
.pill-err  { display:inline-block; background:#fdecea; color:#c62828; border-radius:20px; padding:3px 11px; font-size:0.78rem; font-weight:500; margin:2px 0; }
.pill-info { display:inline-block; background:#e3f2fd; color:#1565c0; border-radius:20px; padding:3px 11px; font-size:0.78rem; font-weight:500; margin:2px 0; }

.stButton > button { width:100%; background:#f2f1ee; color:#1a1a1a; border:1px solid #e0e0de; border-radius:10px; padding:0.45rem 1rem; font-family:'DM Sans',sans-serif; font-size:0.85rem; font-weight:500; transition:all 0.15s; text-align:left; }
.stButton > button:hover { background:#1a1a1a; color:#fff; border-color:#1a1a1a; }

/* Chat history item buttons */
.hist-btn > button {
    background:#f7f6f3 !important;
    border:1px solid #ebebeb !important;
    border-radius:8px !important;
    padding:0.4rem 0.75rem !important;
    font-size:0.82rem !important;
    color:#444 !important;
    text-align:left !important;
    white-space:nowrap;
    overflow:hidden;
    text-overflow:ellipsis;
}
.hist-btn > button:hover { background:#1a1a1a !important; color:#fff !important; border-color:#1a1a1a !important; }
.hist-active > button { background:#1a1a1a !important; color:#fff !important; border-color:#1a1a1a !important; }

.user-row { display:flex; justify-content:flex-end; margin:0.65rem 0; }
.user-bub { background:#1a1a1a; color:#fff; padding:0.7rem 1.1rem; border-radius:18px 18px 4px 18px; max-width:72%; font-size:0.93rem; line-height:1.55; word-wrap:break-word; }

.bot-row    { display:flex; justify-content:flex-start; margin:0.65rem 0; gap:0.55rem; align-items:flex-start; }
.bot-avatar { width:28px; height:28px; background:#1a1a1a; border-radius:50%; display:flex; align-items:center; justify-content:center; font-size:0.75rem; color:#fff; flex-shrink:0; margin-top:3px; }
.bot-bub    { background:#fff; color:#1a1a1a; padding:0.7rem 1.1rem; border-radius:18px 18px 18px 4px; max-width:72%; font-size:0.93rem; line-height:1.65; border:1px solid #e8e8e6; box-shadow:0 1px 4px rgba(0,0,0,0.05); word-wrap:break-word; }

.mode-rag { font-size:0.7rem; color:#1565c0; background:#e3f2fd; padding:1px 7px; border-radius:10px; margin-bottom:6px; display:inline-block; }
.mode-llm { font-size:0.7rem; color:#6a1b9a; background:#f3e5f5; padding:1px 7px; border-radius:10px; margin-bottom:6px; display:inline-block; }

.ctx-box { background:#f4f3f0; border:1px solid #e0dedd; border-radius:10px; padding:0.8rem 1rem; font-family:'DM Mono',monospace; font-size:0.75rem; color:#555; line-height:1.5; max-height:180px; overflow-y:auto; white-space:pre-wrap; }

.welcome       { text-align:center; padding:4rem 1rem 2rem 1rem; }
.welcome-icon  { font-size:2.8rem; margin-bottom:0.6rem; }
.welcome-title { font-family:'Instrument Serif',serif; font-size:1.8rem; color:#1a1a1a; margin-bottom:0.4rem; }
.welcome-sub   { font-size:0.92rem; color:#999; line-height:1.7; }

.section-label { font-size:0.72rem; font-weight:600; color:#aaa; letter-spacing:0.08em; text-transform:uppercase; margin:0.5rem 0 0.4rem 0; }

hr { border:none; border-top:1px solid #e8e8e6; margin:0.8rem 0; }
</style>
""", unsafe_allow_html=True)


# ============================================================
#  SECURE API KEY LOADING
#  Works for: local (.env), Hugging Face (Secrets), GitHub Actions
# ============================================================
load_dotenv(override=True)

def get_api_key() -> str:
    """
    Loads API key in priority order:
    1. Hugging Face / GitHub Secrets (environment variable set by platform)
    2. Local .env file (for development)
    3. Streamlit secrets (if deployed on Streamlit Cloud)
    """
    # Priority 1: Platform environment variable (HF Spaces, GitHub Actions)
    key = os.getenv("GOOGLE_API_KEY")
    if key:
        return key

    # Priority 2: Streamlit secrets (Streamlit Cloud deployment)
    try:
        key = st.secrets["GOOGLE_API_KEY"]
        if key:
            return key
    except Exception:
        pass

    # Priority 3: Manual .env fallback (local dev safety net)
    try:
        with open(".env") as f:
            for line in f:
                if line.startswith("GOOGLE_API_KEY"):
                    return line.strip().split("=", 1)[1].strip()
    except Exception:
        pass

    return ""

api_key = get_api_key()


# ============================================================
#  CACHED RESOURCES
# ============================================================
@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def load_collection():
    client = chromadb.PersistentClient(path="./chroma_db")
    return client.get_or_create_collection("hybrid_docs")

embedder   = load_embedder()
collection = load_collection()


# ============================================================
#  CHAT HISTORY  (saved to a local JSON file)
#  Each "session" = one conversation with a title + messages
# ============================================================
HISTORY_FILE = "chat_history.json"

def load_all_sessions() -> list:
    """Load all past chat sessions from JSON file."""
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return []

def save_all_sessions(sessions: list):
    """Save all sessions to JSON file."""
    try:
        with open(HISTORY_FILE, "w") as f:
            json.dump(sessions, f, indent=2)
    except Exception:
        pass

def save_current_session():
    """Save the active session into the sessions list."""
    if not st.session_state.messages:
        return

    sessions = load_all_sessions()

    # Generate a title from the first user message
    first_user_msg = next(
        (m["content"] for m in st.session_state.messages if m["role"] == "user"),
        "Untitled chat"
    )
    title = first_user_msg[:45] + ("…" if len(first_user_msg) > 45 else "")

    session = {
        "id":       st.session_state.session_id,
        "title":    title,
        "time":     datetime.datetime.now().strftime("%d %b %Y, %I:%M %p"),
        "messages": st.session_state.messages,
        "modes":    st.session_state.modes,
        "contexts": st.session_state.contexts,
    }

    # Update existing or add new
    updated = False
    for i, s in enumerate(sessions):
        if s["id"] == session["id"]:
            sessions[i] = session
            updated = True
            break
    if not updated:
        sessions.insert(0, session)  # newest first

    save_all_sessions(sessions)

def load_session(session_id: str):
    """Load a past session into current state."""
    sessions = load_all_sessions()
    for s in sessions:
        if s["id"] == session_id:
            st.session_state.session_id = s["id"]
            st.session_state.messages   = s["messages"]
            st.session_state.modes      = s.get("modes", [])
            st.session_state.contexts   = s.get("contexts", [])
            st.session_state.ingested   = []
            break

def delete_session(session_id: str):
    """Delete a session from history."""
    sessions = load_all_sessions()
    sessions = [s for s in sessions if s["id"] != session_id]
    save_all_sessions(sessions)


# ============================================================
#  FILE PROCESSING
# ============================================================
def extract_text(uploaded_file) -> str:
    uploaded_file.seek(0)
    if uploaded_file.type == "application/pdf":
        pdf_bytes = uploaded_file.read()
        doc  = fitz.open(stream=pdf_bytes, filetype="pdf")
        return "".join(page.get_text() for page in doc)
    return uploaded_file.read().decode("utf-8", errors="ignore")

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list:
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start: start + chunk_size].strip())
        start += chunk_size - overlap
    return [c for c in chunks if len(c) > 50]

def ingest_file(uploaded_file) -> tuple:
    text = extract_text(uploaded_file)
    if not text or len(text.strip()) < 50:
        return 0, 0

    chunks = chunk_text(text)
    base   = uploaded_file.name
    ids    = [hashlib.md5(f"{base}_{i}_{c[:40]}".encode()).hexdigest() for i, c in enumerate(chunks)]

    try:
        existing = set(collection.get(ids=ids)["ids"])
    except Exception:
        existing = set()

    new_pairs  = [(cid, c) for cid, c in zip(ids, chunks) if cid not in existing]
    if not new_pairs:
        return 0, len(text)

    new_ids    = [p[0] for p in new_pairs]
    new_texts  = [p[1] for p in new_pairs]
    embeddings = embedder.encode(new_texts).tolist()
    collection.add(documents=new_texts, embeddings=embeddings, ids=new_ids)
    return len(new_pairs), len(text)


# ============================================================
#  RETRIEVAL
# ============================================================
def retrieve_context(query: str, top_k: int = 8, threshold: float = 2.0) -> tuple:
    total = collection.count()
    if total == 0:
        return "", False

    q_emb   = embedder.encode([query]).tolist()
    results = collection.query(
        query_embeddings=q_emb,
        n_results=min(top_k, total),
        include=["documents", "distances"]
    )
    docs      = results["documents"][0]
    distances = results["distances"][0]
    relevant  = [d for d, dist in zip(docs, distances) if dist < threshold]

    if not relevant:
        return "", False
    return "\n\n---\n\n".join(relevant), True

def get_all_chunks(limit: int = 30) -> str:
    total = collection.count()
    if total == 0:
        return ""
    result = collection.get(limit=min(limit, total))
    return "\n\n---\n\n".join(result["documents"])


# ============================================================
#  GEMINI
# ============================================================
def ask_gemini(prompt: str) -> str:
    client   = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=prompt,
    )
    return response.text


# ============================================================
#  HYBRID ANSWER LOGIC
# ============================================================
SUMMARY_KEYWORDS = [
    "summarize", "summary", "summarise", "summarization",
    "what is this pdf", "what is this document", "what does this document",
    "explain this", "what is this about", "tell me about this",
    "overview", "what is in this", "what does it say",
    "main points", "key points", "what does the pdf", "brief"
]

def hybrid_answer(question: str, history: list) -> tuple:
    total_docs   = collection.count()
    history_text = ""
    for msg in history[-6:]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_text += f"{role}: {msg['content']}\n"

    is_summary = any(kw in question.lower() for kw in SUMMARY_KEYWORDS)

    # Summary request → grab all chunks
    if is_summary and total_docs > 0:
        context = get_all_chunks(limit=30)
        prompt  = f"""You are a helpful assistant. Summarize the document below clearly and in a structured way.
Include: main topic, key points, and important details.

DOCUMENT:
{context}

Request: {question}
Summary:"""
        return ask_gemini(prompt), "rag", context

    # Specific question → search chunks
    context, found = retrieve_context(question)
    if found:
        prompt = f"""You are a helpful assistant. Answer using the document context below.

CONVERSATION:
{history_text}

CONTEXT:
{context}

Question: {question}
Answer:"""
        return ask_gemini(prompt), "rag", context

    # No match → general knowledge
    prompt = f"""You are a knowledgeable assistant. Answer using your general knowledge.

CONVERSATION:
{history_text}

Question: {question}
Answer:"""
    return ask_gemini(prompt), "llm", ""


# ============================================================
#  SESSION STATE INIT
# ============================================================
if "session_id" not in st.session_state:
    st.session_state.session_id = datetime.datetime.now().strftime("%Y%m%d%H%M%S%f")
if "messages"  not in st.session_state: st.session_state.messages  = []
if "contexts"  not in st.session_state: st.session_state.contexts  = []
if "modes"     not in st.session_state: st.session_state.modes     = []
if "ingested"  not in st.session_state: st.session_state.ingested  = []
if "show_opts" not in st.session_state: st.session_state.show_opts = False


# ============================================================
#  SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown('<div class="sidebar-title">✦ Hybrid AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-sub">RAG + General Knowledge</div>', unsafe_allow_html=True)

    # ── New Chat button ──────────────────────────────────────
    if st.button("✦ New Chat"):
        save_current_session()
        st.session_state.session_id = datetime.datetime.now().strftime("%Y%m%d%H%M%S%f")
        st.session_state.messages   = []
        st.session_state.contexts   = []
        st.session_state.modes      = []
        st.session_state.ingested   = []
        st.rerun()

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Chat History ─────────────────────────────────────────
    st.markdown('<div class="section-label">Chat History</div>', unsafe_allow_html=True)

    all_sessions = load_all_sessions()

    if not all_sessions:
        st.markdown('<span style="font-size:0.8rem; color:#bbb;">No past chats yet.</span>', unsafe_allow_html=True)
    else:
        for s in all_sessions[:15]:  # show latest 15
            is_active = s["id"] == st.session_state.session_id
            col1, col2 = st.columns([5, 1])

            with col1:
                css_class = "hist-active" if is_active else "hist-btn"
                st.markdown(f'<div class="{css_class}">', unsafe_allow_html=True)
                if st.button(f"{'▶ ' if is_active else ''}{s['title']}", key=f"hist_{s['id']}"):
                    if not is_active:
                        save_current_session()
                        load_session(s["id"])
                        st.rerun()
                st.markdown('</div>', unsafe_allow_html=True)

            with col2:
                if st.button("✕", key=f"del_{s['id']}"):
                    delete_session(s["id"])
                    if is_active:
                        st.session_state.messages = []
                        st.session_state.contexts = []
                        st.session_state.modes    = []
                    st.rerun()

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Status ───────────────────────────────────────────────
    st.markdown('<div class="section-label">Status</div>', unsafe_allow_html=True)
    if api_key:
        st.markdown('<span class="pill-ok">✓ Gemini connected</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="pill-err">✗ API key missing</span>', unsafe_allow_html=True)

    doc_count = collection.count()
    if doc_count > 0:
        st.markdown(f'<span class="pill-ok">✓ {doc_count} chunks in DB</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="pill-info">ℹ No documents yet</span>', unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── File Upload ──────────────────────────────────────────
    st.markdown('<div class="section-label">Upload Documents</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "PDF or TXT", type=["pdf", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    if uploaded_files:
        for uf in uploaded_files:
            if uf.name not in st.session_state.ingested:
                with st.spinner(f"Processing {uf.name}…"):
                    n, text_len = ingest_file(uf)
                st.session_state.ingested.append(uf.name)
                if n > 0:
                    st.success(f"✓ {uf.name} — {n} chunks added")
                elif text_len == 0:
                    st.error(f"✗ {uf.name} — could not read text")
                else:
                    st.info(f"↩ {uf.name} already in DB")

    if st.session_state.ingested:
        for fname in st.session_state.ingested:
            st.markdown(f'<span class="pill-info">📄 {fname}</span>', unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Options ──────────────────────────────────────────────
    show_context = st.toggle("Show retrieved context", value=False)
    show_mode    = st.toggle("Show answer mode", value=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.session_state.contexts = []
        st.session_state.modes    = []
        st.rerun()

    if st.button("🗄️ Clear Vector DB"):
        try:
            c = chromadb.PersistentClient(path="./chroma_db")
            c.delete_collection("hybrid_docs")
            st.session_state.ingested = []
            st.cache_resource.clear()
            st.rerun()
        except Exception as e:
            st.error(f"Error: {e}")


# ============================================================
#  MAIN CHAT
# ============================================================
if not st.session_state.messages:
    st.markdown("""
    <div class="welcome">
        <div class="welcome-icon">✦</div>
        <div class="welcome-title">Hybrid AI Assistant</div>
        <div class="welcome-sub">
            Upload a PDF or TXT and ask questions about it —<br>
            or ask anything. I'll automatically pick the right source.<br><br>
            <span style="font-size:0.82rem; color:#bbb;">Your chats are saved in the sidebar.</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

for i, msg in enumerate(st.session_state.messages):
    if msg["role"] == "user":
        st.markdown(f'<div class="user-row"><div class="user-bub">{msg["content"]}</div></div>', unsafe_allow_html=True)
    else:
        idx = i // 2
        mode_badge = ""
        if show_mode and idx < len(st.session_state.modes):
            m = st.session_state.modes[idx]
            mode_badge = (
                '<span class="mode-rag">📄 From documents</span><br>' if m == "rag"
                else '<span class="mode-llm">🌐 General knowledge</span><br>'
            )
        st.markdown(f"""
        <div class="bot-row">
            <div class="bot-avatar">✦</div>
            <div class="bot-bub">{mode_badge}{msg["content"]}</div>
        </div>""", unsafe_allow_html=True)

        if show_context and idx < len(st.session_state.contexts) and st.session_state.contexts[idx]:
            with st.expander("📄 Retrieved context", expanded=False):
                st.markdown(f'<div class="ctx-box">{st.session_state.contexts[idx]}</div>', unsafe_allow_html=True)


# ============================================================
#  CHAT INPUT
# ============================================================
if question := st.chat_input("Ask about your documents or anything else…"):
    if not api_key:
        st.error("❌ API key not found. Set GOOGLE_API_KEY in your environment or .env file.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})

        with st.spinner("Thinking…"):
            try:
                answer, mode, context = hybrid_answer(question, st.session_state.messages[:-1])
            except Exception as e:
                answer, mode, context = f"⚠️ Error: {str(e)}", "llm", ""

        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.session_state.contexts.append(context)
        st.session_state.modes.append(mode)

        # Auto-save session after every message
        save_current_session()

        st.rerun()