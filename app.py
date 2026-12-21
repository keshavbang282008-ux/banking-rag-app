import hashlib
import json
import os
import time
import requests
import streamlit as st
from pypdf import PdfReader
from pinecone import Pinecone
from streamlit_local_storage import LocalStorage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter

st.set_page_config(page_title="Indian Banking Annual Report RAG", layout="wide")

INDEX_NAME = "banking-annual-reports"
NAMESPACE = "__default__"
PINECONE_API_VERSION = "2026-07"
STORAGE_KEY = "banking_rag_chat_history"
MAX_SAVED_MESSAGES = 50  # Keeps the latest 25 Q&A pairs safely within browser storage limits


def get_secret(key: str) -> str:
    if key in st.secrets:
        return st.secrets[key]
    val = os.getenv(key)
    if val:
        return val
    st.error(f"Missing secret: `{key}`. Add it in Streamlit Cloud → Settings → Secrets.")
    st.stop()


@st.cache_resource
def init_clients():
    google_api_key = get_secret("GOOGLE_API_KEY")
    pinecone_api_key = get_secret("PINECONE_API_KEY")

    os.environ["GOOGLE_API_KEY"] = google_api_key
    pc = Pinecone(api_key=pinecone_api_key)
    host = pc.describe_index(INDEX_NAME).host.replace("https://", "").rstrip("/")

    headers = {
        "Api-Key": pinecone_api_key,
        "Content-Type": "application/json",
        "X-Pinecone-Api-Version": PINECONE_API_VERSION,
    }

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    return host, headers, llm


host, headers, llm = init_clients()
SEARCH_URL = f"https://{host}/namespaces/{NAMESPACE}/documents/search"
UPSERT_URL = f"https://{host}/namespaces/{NAMESPACE}/documents/upsert"

# --- Browser LocalStorage Setup ---
localS = LocalStorage()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "history_hydrated" not in st.session_state:
    st.session_state.history_hydrated = False
if "save_counter" not in st.session_state:
    st.session_state.save_counter = 0

if not st.session_state.history_hydrated and not st.session_state.messages:
    saved_raw = localS.getItem(STORAGE_KEY)
    if saved_raw is not None:
        try:
            parsed = json.loads(saved_raw) if isinstance(saved_raw, str) else saved_raw
            if isinstance(parsed, list):
                st.session_state.messages = parsed
        except (json.JSONDecodeError, TypeError):
            pass
        st.session_state.history_hydrated = True


def save_chat_history(messages):
    st.session_state.save_counter += 1
    trimmed = messages[-MAX_SAVED_MESSAGES:]
    payload = json.dumps(trimmed)
    try:
        localS.setItem(
            STORAGE_KEY,
            payload,
            key=f"save_chat_{st.session_state.save_counter}",
        )
    except TypeError:
        localS.setItem(STORAGE_KEY, payload)


def pinecone_hybrid_search(query: str, top_k_each: int = 80, final_k: int = 80):
    """Runs semantic + BM25 search on Pinecone and merges with Reciprocal Rank Fusion."""
    include_fields = ["chunk_text", "source", "page"]

    # 1. Semantic search (Pinecone llama-text-embed-v2)
    sem_payload = {
        "top_k": top_k_each,
        "score_by": [{"type": "embed", "fields": ["chunk_text"], "query": query}],
        "include_fields": include_fields,
    }
    sem_resp = requests.post(SEARCH_URL, headers=headers, json=sem_payload, timeout=30)
    sem_resp.raise_for_status()
    sem_matches = sem_resp.json().get("matches", [])

    # 2. Full-text BM25 search
    bm25_matches = []
    try:
        bm25_payload = {
            "top_k": top_k_each,
            "score_by": [{"type": "text", "fields": ["chunk_text"], "query": query}],
            "include_fields": include_fields,
        }
        bm25_resp = requests.post(SEARCH_URL, headers=headers, json=bm25_payload, timeout=30)
        if bm25_resp.ok:
            bm25_matches = bm25_resp.json().get("matches", [])
    except requests.RequestException:
        pass

    # 3. Reciprocal Rank Fusion (RRF)
    scores, doc_map = {}, {}
    k_rrf = 60
    for matches in (sem_matches, bm25_matches):
        for rank, m in enumerate(matches):
            doc_id = m.get("_id")
            if not doc_id:
                continue
            doc_map[doc_id] = m
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rank + k_rrf)

    ranked_ids = sorted(scores, key=lambda x: scores[x], reverse=True)[:final_k]
    return [doc_map[i] for i in ranked_ids]


def format_context(matches) -> str:
    blocks = []
    for m in matches:
        source = m.get("source", "Unknown")
        try:
            page_num = int(float(m.get("page", 0))) + 1
        except (ValueError, TypeError):
            page_num = 1
        text = m.get("chunk_text", "")
        blocks.append(f"[Source: {source}, Page: {page_num}]\n{text}")
    return "\n\n".join(blocks)


def ingest_pdf_to_pinecone(uploaded_file) -> int:
    reader = PdfReader(uploaded_file)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    docs, seen = [], set()
    for page_idx, page in enumerate(reader.pages):
        raw_text = (page.extract_text() or "").strip()
        if not raw_text:
            continue
        for chunk in splitter.split_text(raw_text):
            clean = chunk.strip()
            if not clean:
                continue
            doc_id = hashlib.md5(
                f"{uploaded_file.name}|{page_idx}|{clean}".encode("utf-8")
            ).hexdigest()
            if doc_id in seen:
                continue
            seen.add(doc_id)
            docs.append({
                "_id": doc_id,
                "chunk_text": clean[:8000],
                "source": uploaded_file.name,
                "page": page_idx,
            })

    if not docs:
        return 0

    progress = st.sidebar.progress(0, text="Uploading chunks to Pinecone...")
    batch_size = 64
    for i in range(0, len(docs), batch_size):
        batch = docs[i : i + batch_size]
        for attempt in range(1, 6):
            resp = requests.post(
                UPSERT_URL, headers=headers, json={"documents": batch}, timeout=60
            )
            if resp.status_code in (200, 202):
                break
            if resp.status_code == 429:
                wait = int(resp.headers.get("Retry-After", 15 * attempt))
                time.sleep(wait)
                continue
            resp.raise_for_status()
        done = min(i + batch_size, len(docs))
        progress.progress(done / len(docs), text=f"Uploaded {done} / {len(docs)} chunks")

    progress.empty()
    return len(docs)


PROMPT = ChatPromptTemplate.from_template("""
You are a senior Indian banking equity research analyst.
The knowledge base contains annual reports from multiple Indian banks.
Answer the question using ONLY the provided annual report excerpts.

Rules:
1. Always identify each bank by name using the source label on each excerpt. Never merge or confuse figures across different banks.
2. When comparing banks (e.g., Net Profit, revenue, ROE, NPA), create a clean bullet list or table with one entry per bank showing its exact figure, fiscal year, source file name, and page number.
3. If the metric asked for does not apply to banks (such as EBITDA), explicitly explain why banks do not report it and suggest the banking equivalent (e.g., Operating Profit / PPOP or Net Profit).
4. If any requested bank is missing from the provided excerpts, state clearly which bank(s) are missing instead of declaring a single overall winner.

Context:
{context}

Question:
{question}
""")

chain = PROMPT | llm | StrOutputParser()

# --- Sidebar: Add New Annual Report & Clear History ---
st.sidebar.header("Add New Annual Report")
uploaded_pdf = st.sidebar.file_uploader("Upload a bank PDF", type=["pdf"])
if st.sidebar.button("Add to Knowledge Base", disabled=uploaded_pdf is None):
    try:
        with st.spinner(f"Processing {uploaded_pdf.name}..."):
            count = ingest_pdf_to_pinecone(uploaded_pdf)
        st.sidebar.success(f"Added {count} chunks from {uploaded_pdf.name} to Pinecone!")
    except Exception as e:
        st.sidebar.error(f"Upload failed: {e}")

st.sidebar.divider()
st.sidebar.header("Chat History")
if st.sidebar.button("Clear Chat History", use_container_width=True):
    st.session_state.messages = []
    st.session_state.history_hydrated = True
    save_chat_history([])
    st.sidebar.success("Chat history cleared.")

# --- Main App ---
st.title("Indian Banking Annual Report RAG")

tab_chat, tab_history = st.tabs(["💬 Chat", "📜 History"])

with tab_chat:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

# Top-level chat_input stays pinned to the bottom of the screen
if user_query := st.chat_input("Ask a question about the banks (e.g., Compare Net Profit)..."):
    st.session_state.history_hydrated = True
    st.session_state.messages.append({"role": "user", "content": user_query})

    with tab_chat:
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Searching annual reports..."):
                matches = pinecone_hybrid_search(user_query)
                context = format_context(matches)
                answer = chain.invoke({"context": context, "question": user_query})
            st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
    save_chat_history(st.session_state.messages)

with tab_history:
    if not st.session_state.messages:
        st.info("No questions asked yet.")
    else:
        for i in range(0, len(st.session_state.messages), 2):
            q = st.session_state.messages[i]["content"]
            a = st.session_state.messages[i + 1]["content"] if i + 1 < len(st.session_state.messages) else ""
            with st.expander(q):
                st.markdown(a)