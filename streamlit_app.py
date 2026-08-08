from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import streamlit as st
from openai import OpenAI

APP_TITLE = "Stetson Law OCPD Assistant"
DEFAULT_DATA_FILE = Path("data/stetson_ocpd_pages.json")
SAMPLE_DATA_FILE = Path("data/sample_ocpd_pages.json")
CHAT_MODEL = "gpt-3.5-turbo"
EMBEDDING_MODEL = "text-embedding-3-small"


st.set_page_config(page_title=APP_TITLE, page_icon="💼")
st.title(f"💼 {APP_TITLE}")
st.write(
    "Ask questions about Stetson University College of Law's Office of Career and Professional "
    "Development (OCPD). Provide an OpenAI API key to enable retrieval-augmented answers."
)


@st.cache_data(show_spinner=False)
def _load_json_file(path_str: str) -> List[Dict[str, Any]]:
    path = Path(path_str)
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _normalise_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalised: List[Dict[str, Any]] = []
    for index, record in enumerate(records):
        content = (record.get("content") or "").strip()
        if not content:
            continue
        url = record.get("url", "").strip()
        title = (record.get("heading") or record.get("title") or "Untitled section").strip()
        normalised.append(
            {
                "id": record.get("id") or f"{url or 'section'}-{index}",
                "title": title,
                "url": url,
                "content": content,
            }
        )
    return normalised


def load_documents() -> tuple[List[Dict[str, Any]], str, str, str | None]:
    """Load documents either from an uploaded JSON file or from disk."""

    uploaded_file = st.sidebar.file_uploader(
        "Upload OCPD JSON data", type=["json"], help="Use scripts/ocpd_scraper.py to collect data."
    )
    if uploaded_file is not None:
        try:
            records = json.load(uploaded_file)
        except json.JSONDecodeError as exc:  # pragma: no cover - defensive
            st.sidebar.error(f"Could not read uploaded file: {exc}")
            return [], "uploaded", "uploaded dataset (invalid)", "The uploaded file is not valid JSON."
        return _normalise_records(records), f"uploaded:{uploaded_file.name}", f"uploaded file **{uploaded_file.name}**", None

    if DEFAULT_DATA_FILE.exists():
        records = _load_json_file(str(DEFAULT_DATA_FILE))
        return _normalise_records(records), f"path:{DEFAULT_DATA_FILE}", f"default dataset `{DEFAULT_DATA_FILE}`", None

    if SAMPLE_DATA_FILE.exists():
        records = _load_json_file(str(SAMPLE_DATA_FILE))
        message = (
            "Sample placeholder data loaded. Run `python scripts/ocpd_scraper.py` to collect the real OCPD content "
            "and replace this file."
        )
        return _normalise_records(records), f"path:{SAMPLE_DATA_FILE}", f"sample dataset `{SAMPLE_DATA_FILE}`", message

    return [], "", "no dataset", "No dataset found. Upload scraped JSON data to enable grounded answers."


def ensure_embeddings(client: OpenAI, documents: List[Dict[str, Any]], source_id: str) -> np.ndarray | None:
    """Compute embeddings for the provided documents and cache them in session state."""

    if "retriever" not in st.session_state:
        st.session_state.retriever = {}

    retriever = st.session_state.retriever
    if retriever.get("source_id") != source_id:
        retriever.clear()
        retriever["source_id"] = source_id

    if not documents:
        retriever["embeddings"] = None
        retriever["documents"] = []
        return None

    if retriever.get("embeddings") is None:
        with st.spinner("Building embeddings index…"):
            response = client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=[doc["content"] for doc in documents],
            )
        retriever["embeddings"] = np.array([item.embedding for item in response.data], dtype="float32")
        retriever["documents"] = documents
    return retriever.get("embeddings")


def retrieve_context(
    client: OpenAI,
    documents: List[Dict[str, Any]],
    embeddings: np.ndarray | None,
    query: str,
    top_k: int = 4,
) -> List[Dict[str, Any]]:
    if embeddings is None or len(documents) == 0:
        return []

    response = client.embeddings.create(model=EMBEDDING_MODEL, input=[query])
    query_embedding = np.array(response.data[0].embedding, dtype="float32")
    doc_embeddings = embeddings
    doc_norms = np.linalg.norm(doc_embeddings, axis=1)
    query_norm = np.linalg.norm(query_embedding)
    if query_norm == 0 or np.any(doc_norms == 0):  # pragma: no cover - defensive
        return []

    scores = (doc_embeddings @ query_embedding) / (doc_norms * query_norm)
    top_indices = np.argsort(scores)[::-1][:top_k]

    results: List[Dict[str, Any]] = []
    for index in top_indices:
        doc = documents[index]
        score = float(scores[index])
        snippet = doc["content"]
        if len(snippet) > 400:
            snippet = snippet[:400].rstrip() + "…"
        results.append(
            {
                "doc": doc,
                "score": score,
                "snippet": snippet,
            }
        )
    return results


def build_context_block(items: List[Dict[str, Any]]) -> str:
    if not items:
        return ""
    blocks = []
    for item in items:
        doc = item["doc"]
        label = doc["title"]
        url = doc.get("url")
        header = f"{label} ({url})" if url else label
        blocks.append(f"{header}\n{doc['content']}")
    return "\n\n".join(blocks)


def render_sources(items: List[Dict[str, Any]]) -> None:
    if not items:
        return
    with st.expander("Source snippets"):
        for item in items:
            doc = item["doc"]
            title = doc["title"]
            url = doc.get("url")
            score = item["score"]
            snippet = item["snippet"]
            label = f"**{title}**"
            if url:
                label = f"**[{title}]({url})**"
            st.markdown(f"{label} — similarity {score:.2f}")
            st.write(snippet)


def reset_conversation() -> None:
    st.session_state.messages = []


openai_api_key = st.text_input("OpenAI API Key", type="password")
if not openai_api_key:
    st.info("Add your OpenAI API key to start the assistant.", icon="🗝️")

client = OpenAI(api_key=openai_api_key) if openai_api_key else None

st.sidebar.header("Knowledge base")
documents, source_id, source_label, sidebar_message = load_documents()
if sidebar_message:
    st.sidebar.warning(sidebar_message)
if documents:
    st.sidebar.success(f"Loaded {len(documents)} sections from {source_label}.")
else:
    st.sidebar.info("Upload a dataset to unlock grounded answers.")

if st.sidebar.button("Clear conversation"):
    reset_conversation()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            render_sources(message["sources"])

prompt = st.chat_input("Ask about OCPD services, policies, or resources…")

if prompt and openai_api_key and client:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    embeddings = ensure_embeddings(client, documents, source_id)
    context_items = retrieve_context(client, documents, embeddings, prompt)
    context_block = build_context_block(context_items)

    conversation_history = [
        {"role": msg["role"], "content": msg["content"]}
        for msg in st.session_state.messages
        if msg["role"] in {"user", "assistant"}
    ]

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant for Stetson University College of Law's Office of Career and Professional "
                "Development. Answer questions using only the provided context. If the context does not contain the "
                "answer, explain that you do not have that information. Include relevant URLs when they are available."
            ),
        }
    ]

    if context_block:
        messages.append({"role": "system", "content": f"Context information:\n{context_block}"})
    else:
        messages.append(
            {
                "role": "system",
                "content": (
                    "No reference material is available for this request. You must clearly state when you cannot locate "
                    "the answer in the provided resources."
                ),
            }
        )

    messages.extend(conversation_history)

    with st.chat_message("assistant"):
        try:
            response = client.chat.completions.create(
                model=CHAT_MODEL,
                messages=messages,
                temperature=0,
            )
        except Exception as exc:  # pragma: no cover - network failure feedback
            st.error(f"OpenAI request failed: {exc}")
            st.session_state.messages.pop()
        else:
            answer = response.choices[0].message.content
            st.markdown(answer)
            render_sources(context_items)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": context_items,
                }
            )
elif prompt and not openai_api_key:
    st.warning("Please provide an OpenAI API key to use the assistant.")
