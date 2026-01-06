import os
import hashlib
from typing import List, Any, Tuple
from pathlib import Path
import re

from langchain_ollama import ChatOllama
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_chroma import Chroma

# from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_core.prompts import ChatPromptTemplate


DEFAULT_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_store")
DEFAULT_EMBED_MODEL = os.getenv(
    "EMBEDDINGS_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")
DEFAULT_OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

_INDEX_ROOT = Path("data/chroma")
_INDEX_ROOT.mkdir(parents=True, exist_ok=True)

_RETRIEVER_CACHE = {}


def get_llm(
    model_name: str = DEFAULT_OLLAMA_MODEL,
    temperature: float = 0.2,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
) -> ChatOllama:
    """
    Local/free LLM served by an Ollama server.
    - model_name: e.g. llama3.1, mistral, phi3, qwen2.5
    - base_url: e.g. http://localhost:11434 (Docker compose: http://ollama:11434)
    """
    return ChatOllama(
        model=model_name,
        temperature=temperature,
        base_url=base_url,
        num_predict=128,  # cap tokens try (64-256)
        keep_alive="1h",  # keep model loaded
    )


def get_embeddings(model_name: str = DEFAULT_EMBED_MODEL) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=model_name)


def load_and_split_pdf(
    file_path: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> List[Any]:
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    return splitter.split_documents(docs)


def _fingerprint(path: str) -> str:
    """
    Stable collection name per file, changes when file changes.
    """
    h = hashlib.sha256()
    abspath = os.path.abspath(path)
    h.update(abspath.encode("utf-8"))
    try:
        h.update(str(os.path.getmtime(path)).encode("utf-8"))
        h.update(str(os.path.getsize(path)).encode("utf-8"))
    except FileNotFoundError:
        pass
    return h.hexdigest()[:16]


def build_retriever(
    file_path: str,
    persist_dir: str = DEFAULT_PERSIST_DIR,
    collection_prefix: str = "pdf",
    k: int = 2,
) -> Any:
    """
    Build-once, reuse-many retriever.
    - First time for a PDF: chunk + embed + build Chroma index (slow)
    - Next times: load Chroma from disk (fast)
    """
    fp = _fingerprint(file_path)

    # In-memory cache (fastest within the same session)
    cache_key = (fp, k, persist_dir)
    if cache_key in _RETRIEVER_CACHE:
        return _RETRIEVER_CACHE[cache_key]

    # Persist each PDF into its own directory to make reload reliable
    pdf_persist_dir = Path(persist_dir) / f"{collection_prefix}_{fp}"
    marker = pdf_persist_dir / ".built"

    embeddings = get_embeddings()
    pdf_persist_dir.mkdir(parents=True, exist_ok=True)

    print("CHROMA DIR:", pdf_persist_dir)
    print("MARKER EXISTS:", marker.exists())

    if marker.exists():
        # LOAD existing Chroma index (no re-embedding)
        print("LOADING existing Chroma index...")
        vectordb = Chroma(
            persist_directory=str(pdf_persist_dir),
            embedding_function=embeddings,
            collection_name=f"{collection_prefix}_{fp}",
        )
    else:
        # BUILD new index
        print("BUILDING Chroma index (first time for this PDF)...")
        chunks = load_and_split_pdf(file_path)
        vectordb = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=str(pdf_persist_dir),
            collection_name=f"{collection_prefix}_{fp}",
        )
        marker.write_text("ok", encoding="utf-8")

    retriever = vectordb.as_retriever(search_kwargs={"k": k})
    _RETRIEVER_CACHE[cache_key] = retriever
    return retriever


def _retrieve_docs(retriever: Any, query: str) -> List[Any]:
    """
    Compatibility helper across LangChain versions.
    """
    if hasattr(retriever, "invoke"):
        return retriever.invoke(query)
    if hasattr(retriever, "get_relevant_documents"):
        return retriever.get_relevant_documents(query)
    raise TypeError("Retriever does not support invoke() or get_relevant_documents().")


def _docs_to_context_and_sources(docs: List[Any]) -> Tuple[str, List[str]]:
    sources = []
    chunks = []
    for d in docs:
        meta = getattr(d, "metadata", {}) or {}
        page = meta.get("page", None)
        page_tag = f"(page {page + 1}) " if page is not None else ""
        chunks.append(page_tag + (getattr(d, "page_content", "") or ""))
        if page is not None:
            sources.append(f"p. {page + 1}")

    return "\n\n---\n\n".join(chunks), sorted(set(sources))


def answer_question(
    file_path: str,
    question: str,
    model_name: str = DEFAULT_OLLAMA_MODEL,
    temperature: float = 0.2,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    k: int = 4,
) -> Tuple[str, List[str]]:
    """
    Returns: (answer_text, sources_list) where sources are like ["p. 1", "p. 2"].
    This implementation avoids LangChain "chains" modules for maximum compatibility.
    """
    llm = get_llm(model_name=model_name, temperature=temperature, base_url=base_url)
    retriever = build_retriever(file_path, k=k)

    docs = _retrieve_docs(retriever, question)
    context, sources = _docs_to_context_and_sources(docs)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful QA assistant. Use ONLY the provided context to answer. "
                "If the answer isn't in the context, say you don't know. "
                "Keep the answer concise.",
            ),
            ("human", "Context:\n{context}\n\nQuestion: {question}"),
        ]
    )

    messages = prompt.format_messages(context=context, question=question)
    resp = llm.invoke(messages)
    answer = getattr(resp, "content", str(resp)).strip()
    return answer, sources


def summarize_pdf(
    file_path: str,
    model_name: str = DEFAULT_OLLAMA_MODEL,
    temperature: float = 0.2,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    k: int = 6,
) -> Tuple[str, List[str]]:
    """
    Retrieval-augmented summarization. Returns: (summary_text, sources_list).
    """
    llm = get_llm(model_name=model_name, temperature=temperature, base_url=base_url)
    retriever = build_retriever(file_path, k=k)

    docs = _retrieve_docs(retriever, "Summarize the document.")
    context, sources = _docs_to_context_and_sources(docs)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Summarize the document based ONLY on the provided context. "
                "Return: (1) 5-bullet executive summary, (2) key terms, (3) open questions.",
            ),
            ("human", "Context:\n{context}\n\nTask: Summarize the document."),
        ]
    )

    messages = prompt.format_messages(context=context)
    resp = llm.invoke(messages)
    summary = getattr(resp, "content", str(resp)).strip()
    return summary, sources


def retrieve_evidence(
    file_path: str, query: str, k: int = 2, max_chars: int = 350
) -> List[str]:
    retriever = build_retriever(file_path, k=k)

    # Compatible retrieval across LC versions
    if hasattr(retriever, "invoke"):
        docs = retriever.invoke(query)
    else:
        docs = retriever.get_relevant_documents(query)

    evidence = []
    for d in docs:
        meta = getattr(d, "metadata", {}) or {}
        page = meta.get("page", None)
        page_str = f"p. {page + 1}" if isinstance(page, int) else "p. ?"
        text = getattr(d, "page_content", "") or ""
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) > max_chars:
            text = text[:max_chars] + "…"
        evidence.append(f"{page_str}: {text}")
    return evidence
