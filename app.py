import streamlit as st
from dotenv import load_dotenv

from rag.document_processor import load_and_split_pdfs
from rag.vector_store import create_vector_store, get_retriever
from rag.chain import create_rag_chain, build_history

load_dotenv()

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PDF Q&A Bot",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .stApp { background: linear-gradient(135deg, #0d0d1a 0%, #111827 60%, #0f172a 100%); }
  #MainMenu, footer, header { visibility: hidden; }

  [data-testid="stSidebar"] {
    background: rgba(255,255,255,0.03);
    border-right: 1px solid rgba(255,255,255,0.08);
  }

  .hero-title {
    font-size: 2.6rem; font-weight: 900; text-align: center;
    background: linear-gradient(135deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 2px;
  }
  .hero-sub {
    text-align: center; color: rgba(255,255,255,0.38);
    font-size: 0.92rem; margin-top: 0; margin-bottom: 6px;
  }
  .badges { display:flex; justify-content:center; gap:8px; flex-wrap:wrap; margin-bottom:18px; }
  .badge {
    background: rgba(255,255,255,0.07); border: 1px solid rgba(255,255,255,0.12);
    border-radius: 999px; padding: 3px 12px; font-size: 0.75rem; color: rgba(255,255,255,0.6);
  }

  .bubble-user {
    background: linear-gradient(135deg, #7c3aed, #2563eb);
    color: #fff; padding: 11px 16px;
    border-radius: 18px 18px 4px 18px;
    margin: 6px 0 6px auto; max-width: 78%;
    box-shadow: 0 4px 18px rgba(124,58,237,0.35);
    font-size: 0.95rem; line-height: 1.5;
  }
  .bubble-bot {
    background: rgba(255,255,255,0.06); color: #e2e8f0;
    border: 1px solid rgba(255,255,255,0.1);
    padding: 11px 16px; border-radius: 18px 18px 18px 4px;
    margin: 6px 0; max-width: 85%;
    box-shadow: 0 4px 14px rgba(0,0,0,0.25);
    font-size: 0.95rem; line-height: 1.55;
  }
  .bubble-label { font-size: 0.7rem; color: rgba(255,255,255,0.3); margin-bottom: 2px; }

  .src-chip {
    display: inline-block;
    background: rgba(124,58,237,0.15); border: 1px solid rgba(124,58,237,0.35);
    border-radius: 8px; padding: 6px 12px; margin: 3px 0;
    font-size: 0.8rem; color: #c4b5fd;
  }
  .src-snippet { color: rgba(255,255,255,0.45); font-size:0.78rem; margin-top:3px; }

  .empty-state { text-align:center; padding: 70px 20px; color: rgba(255,255,255,0.22); }
  .empty-icon { font-size: 3.5rem; }
  .empty-text { font-size: 1.05rem; margin-top:12px; }
  .empty-hint { font-size:0.82rem; margin-top:6px; color:rgba(255,255,255,0.14); }

  hr { border:none; border-top:1px solid rgba(255,255,255,0.08); margin:14px 0; }

  .stButton > button {
    background: linear-gradient(135deg, #7c3aed, #2563eb) !important;
    color: #fff !important; border: none !important;
    border-radius: 10px !important; font-weight: 600 !important;
    transition: all .25s ease;
  }
  .stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(124,58,237,0.4) !important;
  }

  [data-testid="metric-container"] {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 10px; padding: 10px;
  }
  [data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.02);
    border: 2px dashed rgba(124,58,237,0.45) !important;
    border-radius: 12px;
  }
  .stSpinner > div { border-top-color: #7c3aed !important; }
  .streamlit-expanderHeader {
    background: rgba(255,255,255,0.04) !important;
    border-radius: 8px !important;
    color: rgba(255,255,255,0.6) !important;
  }
</style>
""", unsafe_allow_html=True)


# ── Session state ──────────────────────────────────────────────────────────
def init_state():
    defaults = {
        "chat_history": [],
        "vector_store": None,
        "rag_chain": None,
        "pdf_names": [],
        "total_chunks": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ── Sidebar ────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown("## 📚 PDF Q&A Bot")
        st.markdown(
            "<span style='color:rgba(255,255,255,0.4);font-size:0.82rem'>"
            "RAG · FAISS · OpenRouter LLaMA 3.3</span>",
            unsafe_allow_html=True,
        )
        st.markdown("---")

        st.markdown("### 📁 Upload PDFs")
        uploaded = st.file_uploader(
            "Drop PDFs here",
            type=["pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        if uploaded:
            c1, c2 = st.columns(2)
            with c1:
                process = st.button("⚡ Process", use_container_width=True)
            with c2:
                clear = st.button("🗑️ Clear", use_container_width=True)

            if clear:
                for k in ["chat_history", "pdf_names"]:
                    st.session_state[k] = []
                for k in ["vector_store", "rag_chain"]:
                    st.session_state[k] = None
                st.session_state.total_chunks = 0
                st.rerun()

            if process:
                with st.spinner("Chunking + Embedding into FAISS…"):
                    docs = load_and_split_pdfs(uploaded)
                    vs = create_vector_store(docs)
                    retriever = get_retriever(vs)
                    st.session_state.vector_store = vs
                    st.session_state.rag_chain = create_rag_chain(retriever)
                    st.session_state.pdf_names = [f.name for f in uploaded]
                    st.session_state.total_chunks = len(docs)
                    st.session_state.chat_history = []
                st.success("✅ Ready to answer questions!")

        st.markdown("---")

        if st.session_state.pdf_names:
            st.markdown("### 📊 Knowledge Base")
            c1, c2 = st.columns(2)
            c1.metric("PDFs", len(st.session_state.pdf_names))
            c2.metric("Chunks", st.session_state.total_chunks)
            st.markdown("**Loaded:**")
            for name in st.session_state.pdf_names:
                st.markdown(
                    f"<span style='color:#a78bfa;font-size:0.85rem'>📄 {name}</span>",
                    unsafe_allow_html=True,
                )
            st.markdown("---")

        st.markdown("### ⚙️ Config")
        st.markdown(
            "<span style='color:rgba(255,255,255,0.45);font-size:0.82rem'>"
            "🧠 LLM — LLaMA 3.3-70B (free)<br>"
            "🌐 Provider — OpenRouter<br>"
            "🔢 Embeddings — MiniLM-L6-v2<br>"
            "🗄️ Vector DB — FAISS (local)<br>"
            "🔍 Retriever — Top-4 similarity"
            "</span>",
            unsafe_allow_html=True,
        )


# ── Main chat area ─────────────────────────────────────────────────────────
def render_main():
    st.markdown('<div class="hero-title">📚 PDF Q&amp;A Bot</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-sub">Upload PDFs · Ask Anything · Get Cited Answers · Powered by RAG + FAISS</div>',
        unsafe_allow_html=True,
    )
    st.markdown("""
    <div class="badges">
      <span class="badge">🦙 LLaMA 3.3-70B Free</span>
      <span class="badge">🌐 OpenRouter</span>
      <span class="badge">🔗 LangChain</span>
      <span class="badge">🗄️ FAISS</span>
      <span class="badge">🤗 MiniLM Embeddings</span>
      <span class="badge">💬 Chat Memory</span>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    # Chat history
    if not st.session_state.chat_history:
        if st.session_state.rag_chain:
            st.markdown("""
            <div class="empty-state">
              <div class="empty-icon">✅</div>
              <div class="empty-text">PDFs loaded! Ask me anything about your documents.</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="empty-state">
              <div class="empty-icon">📄</div>
              <div class="empty-text">Upload PDFs from the sidebar to get started</div>
              <div class="empty-hint">Multiple PDFs · Cited answers · Conversation memory</div>
            </div>""", unsafe_allow_html=True)

    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(
                f'<div class="bubble-label" style="text-align:right">You</div>'
                f'<div class="bubble-user">{msg["content"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="bubble-label">Assistant</div>'
                f'<div class="bubble-bot">{msg["content"]}</div>',
                unsafe_allow_html=True,
            )
            if msg.get("sources"):
                with st.expander(f"📎 {len(msg['sources'])} source(s) cited", expanded=False):
                    for src in msg["sources"]:
                        st.markdown(
                            f'<div class="src-chip">📄 <b>{src["file"]}</b>'
                            f' &nbsp;·&nbsp; Page {src["page"]}'
                            f'<div class="src-snippet">{src["snippet"]}</div></div>',
                            unsafe_allow_html=True,
                        )

    st.markdown("---")

    # Input form
    with st.form("chat_form", clear_on_submit=True):
        c1, c2 = st.columns([6, 1])
        with c1:
            question = st.text_input(
                "question",
                placeholder="Ask anything about your uploaded documents…",
                label_visibility="collapsed",
            )
        with c2:
            send = st.form_submit_button("Send →", use_container_width=True)

    if send and question:
        if not st.session_state.rag_chain:
            st.warning("⚠️ Please upload and process PDFs first.")
            return

        st.session_state.chat_history.append({"role": "user", "content": question})

        with st.spinner("Retrieving from FAISS + Thinking…"):
            result = st.session_state.rag_chain.invoke({
                "input": question,
                "chat_history": build_history(st.session_state.chat_history[:-1]),
            })
            answer = result.get("answer", "No answer returned.")
            raw_sources = result.get("context", [])

        sources, seen = [], set()
        for doc in raw_sources:
            key = (doc.metadata.get("source_file", "?"), doc.metadata.get("page", 0))
            if key not in seen:
                seen.add(key)
                sources.append({
                    "file": doc.metadata.get("source_file", "Unknown"),
                    "page": doc.metadata.get("page", 0) + 1,
                    "snippet": doc.page_content[:160] + "…",
                })

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
        })
        st.rerun()


# ── Entry ──────────────────────────────────────────────────────────────────
def main():
    init_state()
    render_sidebar()
    render_main()


if __name__ == "__main__":
    main()
