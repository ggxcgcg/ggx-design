"""
ggx的设计 - PDF Chat with Source Citations
Supports: Ollama (local) or OpenAI-compatible API
"""

import os
import re
import json
import hashlib
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np
from flask import Flask, request, jsonify, render_template

# --- Config ---
WORK_DIR = Path(__file__).parent
UPLOAD_DIR = Path(os.environ.get("UPLOAD_DIR", WORK_DIR / "uploads"))
DATA_DIR = Path(os.environ.get("DATA_DIR", WORK_DIR / "data"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

# LLM providers (priority: explicit env > DeepSeek > Ollama)
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com")
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", "deepseek-chat")

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

ENABLE_OLLAMA = os.environ.get("ENABLE_OLLAMA", "1") == "1"
ENABLE_OPENAI = os.environ.get("ENABLE_OPENAI", "1") == "1"

CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "100"))
TOP_K = int(os.environ.get("TOP_K", "5"))

# Production settings
DEBUG = os.environ.get("FLASK_DEBUG", "0") == "1"
SECRET_KEY = os.environ.get("SECRET_KEY", os.urandom(24).hex())

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50MB max upload

# ============================================================
# PDF Extraction
# ============================================================
def extract_text_from_pdf(filepath: str) -> List[Dict]:
    """Extract text from PDF, returning list of {page, text}."""
    try:
        import pdfplumber
        pages = []
        with pdfplumber.open(filepath) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text()
                if text and text.strip():
                    pages.append({"page": i + 1, "text": text.strip()})
        if pages:
            return pages
    except Exception as e:
        print(f"pdfplumber failed: {e}, trying PyPDF2...")

    try:
        from PyPDF2 import PdfReader
        reader = PdfReader(filepath)
        pages = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                pages.append({"page": i + 1, "text": text.strip()})
        return pages
    except Exception as e:
        raise RuntimeError(f"Failed to extract text from PDF: {e}")


def chunk_text(pages: List[Dict], chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[Dict]:
    """Split pages into overlapping chunks, preserving page numbers."""
    chunks = []
    for page_info in pages:
        text = page_info["text"]
        page_num = page_info["page"]
        if len(text) <= chunk_size:
            chunks.append({"page": page_num, "text": text, "chunk_id": len(chunks)})
        else:
            start = 0
            while start < len(text):
                end = min(start + chunk_size, len(text))
                chunk_text_slice = text[start:end]
                if chunk_text_slice.strip():
                    chunks.append({
                        "page": page_num,
                        "text": chunk_text_slice.strip(),
                        "chunk_id": len(chunks)
                    })
                start += chunk_size - overlap
    return chunks


# ============================================================
# Embeddings
# ============================================================
_embedding_model = None

def get_embedding_model():
    """Lazy-load the embedding model."""
    global _embedding_model
    if _embedding_model is None:
        try:
            from sentence_transformers import SentenceTransformer
            import os as _os
            # Force offline mode to avoid HF network check (model already cached)
            _os.environ.setdefault("HF_HUB_OFFLINE", "1")
            _os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            logger.info("Loading embedding model (all-MiniLM-L6-v2, offline mode)...")
            _embedding_model = SentenceTransformer(
                "all-MiniLM-L6-v2",
                local_files_only=True
            )
            logger.info("Embedding model loaded from cache.")
        except Exception as e:
            logger.warning(f"SentenceTransformer failed: {e}")
            logger.info("Will use Ollama embeddings as fallback.")
            _embedding_model = "ollama"
    return _embedding_model


def compute_embeddings(texts: List[str]) -> np.ndarray:
    """Compute embeddings for a list of texts."""
    model = get_embedding_model()
    if model == "ollama":
        return _ollama_embed(texts)
    return model.encode(texts, show_progress_bar=False, convert_to_numpy=True)


def _ollama_embed(texts: List[str]) -> np.ndarray:
    """Use Ollama API for embeddings."""
    import requests
    embeddings = []
    for text in texts:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/embeddings",
            json={"model": "nomic-embed-text", "prompt": text},
            timeout=60
        )
        resp.raise_for_status()
        embeddings.append(resp.json()["embedding"])
    return np.array(embeddings, dtype=np.float32)


# ============================================================
# Vector Store (ChromaDB)
# ============================================================
_chroma_client = None
_collection = None

def get_chroma_collection(doc_id: str = "default"):
    """Get or create a ChromaDB collection for a document.
    Returns None if ChromaDB is unavailable — caller should fall back to numpy."""
    global _chroma_client
    try:
        import chromadb
        if _chroma_client is None:
            chroma_path = str(DATA_DIR / "chromadb")
            _chroma_client = chromadb.PersistentClient(path=chroma_path)
        collection_name = f"doc_{_sanitize_name(doc_id)}"
        return _chroma_client.get_or_create_collection(collection_name)
    except Exception as e:
        print(f"  ChromaDB unavailable ({e}), using in-memory fallback")
        return None


def _sanitize_name(name: str) -> str:
    return re.sub(r'[^a-zA-Z0-9_-]', '_', name)[:60]


def index_document(filepath: str, doc_id: str) -> int:
    """Index a PDF document: extract, chunk, embed, store. Returns chunk count."""
    print(f"Indexing: {filepath} (doc_id={doc_id})")
    pages = extract_text_from_pdf(filepath)
    print(f"  Extracted {len(pages)} pages")
    chunks = chunk_text(pages)
    print(f"  Created {len(chunks)} chunks")

    if not chunks:
        raise ValueError("No text could be extracted from this PDF.")

    texts = [c["text"] for c in chunks]
    embeddings = compute_embeddings(texts)

    # Prefer numpy fallback if ChromaDB is unreliable
    chroma_ok = False
    collection = get_chroma_collection(doc_id)
    if collection is not None:
        try:
            # Clear old data by dropping and recreating collection
            col_name = collection.name
            try:
                _chroma_client.delete_collection(col_name)
            except Exception:
                pass  # Collection might not exist yet
            collection = _chroma_client.get_or_create_collection(col_name)
            # Add with explicit embeddings so ChromaDB doesn't use its own embedder
            collection.add(
                ids=[str(c["chunk_id"]) for c in chunks],
                documents=texts,
                embeddings=embeddings.tolist(),
                metadatas=[{"page": int(c["page"]), "chunk_id": int(c["chunk_id"])} for c in chunks]
            )
            print(f"  Stored in ChromaDB ({collection.count()} docs)")
            chroma_ok = True
        except Exception as e:
            print(f"  ChromaDB failed: {e}, using numpy fallback")

    if not chroma_ok:
        _store_fallback(doc_id, chunks, embeddings)
        print(f"  Stored in numpy memory ({len(chunks)} chunks)")

    # Save chunk metadata for source display
    chunks_file = DATA_DIR / f"{_sanitize_name(doc_id)}_chunks.json"
    with open(chunks_file, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print(f"  Indexed {len(chunks)} chunks successfully.")
    return len(chunks)


# In-memory fallback storage
_fallback_store: Dict[str, Tuple[List[Dict], np.ndarray]] = {}

def _store_fallback(doc_id: str, chunks: List[Dict], embeddings: np.ndarray):
    _fallback_store[doc_id] = (chunks, embeddings)


# ============================================================
# Retrieval
# ============================================================
def retrieve_relevant_chunks(query: str, doc_id: str, top_k: int = TOP_K) -> List[Dict]:
    """Find most relevant chunks for a query."""
    collection = get_chroma_collection(doc_id)

    if collection is not None:
        try:
            query_emb = compute_embeddings([query])[0]
            count = collection.count()
            if count > 0:
                results = collection.query(
                    query_embeddings=[query_emb.tolist()],
                    n_results=min(top_k, count)
                )
                chunks = []
                if results["ids"] and results["ids"][0]:
                    for i, chunk_id in enumerate(results["ids"][0]):
                        metadata = results["metadatas"][0][i] if results["metadatas"] else {}
                        doc_text = results["documents"][0][i] if results["documents"] else ""
                        chunks.append({
                            "chunk_id": int(chunk_id),
                            "page": metadata.get("page", "?"),
                            "text": doc_text,
                            "score": float(results["distances"][0][i]) if results.get("distances") else 0.0
                        })
                if chunks:
                    return chunks
        except Exception as e:
            print(f"  ChromaDB query failed: {e}, trying fallback")

    # Use numpy fallback store
    if doc_id in _fallback_store:
        all_chunks, all_embeddings = _fallback_store[doc_id]
        query_emb = compute_embeddings([query])[0]
        similarities = np.dot(all_embeddings, query_emb) / (
            np.linalg.norm(all_embeddings, axis=1) * np.linalg.norm(query_emb) + 1e-10
        )
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        results = []
        for idx in top_indices:
            if similarities[idx] > 0.1:
                results.append({
                    "chunk_id": all_chunks[idx]["chunk_id"],
                    "page": all_chunks[idx]["page"],
                    "text": all_chunks[idx]["text"],
                    "score": float(similarities[idx])
                })
        return results

    return []


# ============================================================
# LLM Chat
# ============================================================
def call_llm(messages: List[Dict], model: str = None) -> str:
    """Send chat to LLM. Tries OpenAI-compatible API first, then Ollama."""
    if model is None or model == "":
        model = DEFAULT_MODEL

    # Try OpenAI-compatible API first (DeepSeek, OpenAI, etc.)
    if ENABLE_OPENAI and OPENAI_API_KEY:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
            resp = client.chat.completions.create(
                model=model or "deepseek-chat",
                messages=messages,
                temperature=0.3
            )
            return resp.choices[0].message.content
        except Exception as e:
            logger.warning(f"OpenAI/DeepSeek API failed: {e}")

    # Try local Ollama
    if ENABLE_OLLAMA:
        try:
            import requests
            # Map API model names to local Ollama models
            ollama_model = model or "qwen2.5:3b"
            if ollama_model in ("deepseek-chat", "gpt-4o-mini", "gpt-3.5-turbo", ""):
                ollama_model = "qwen2.5:3b"
            resp = requests.post(
                f"{OLLAMA_BASE_URL}/api/chat",
                json={
                    "model": ollama_model,
                    "messages": messages,
                    "stream": False,
                    "options": {"temperature": 0.3, "num_gpu": 0}
                },
                timeout=120
            )
            if resp.status_code == 200:
                return resp.json()["message"]["content"]
            else:
                raise RuntimeError(f"Ollama returned {resp.status_code}: {resp.text[:200]}")
        except Exception as e:
            logger.warning(f"Ollama call failed: {e}")

    raise RuntimeError(
        "No LLM available. Set DEEPSEEK_API_KEY (or OPENAI_API_KEY) for cloud API, "
        "or ensure Ollama is running locally with a model pulled."
    )


def build_rag_prompt(query: str, chunks: List[Dict]) -> Tuple[str, str]:
    """Build a RAG prompt with source citations."""
    context_parts = []
    sources = []
    for i, chunk in enumerate(chunks):
        source_tag = f"[{i+1}]"
        context_parts.append(f"{source_tag} (Page {chunk['page']}): {chunk['text']}")
        sources.append({
            "ref": i + 1,
            "page": chunk["page"],
            "text_preview": chunk["text"][:200] + ("..." if len(chunk["text"]) > 200 else ""),
            "score": round(chunk.get("score", 0), 4)
        })

    context = "\n\n".join(context_parts)

    system_prompt = (
        "You are a helpful document assistant. Answer the user's question based ONLY on "
        "the provided document excerpts. If the excerpts don't contain the answer, say so clearly. "
        "ALWAYS cite your sources using the reference numbers in brackets, e.g. [1], [2]. "
        "Provide direct quotes when helpful."
    )

    user_prompt = (
        f"Document excerpts:\n\n{context}\n\n"
        f"Question: {query}\n\n"
        f"Answer (with source citations like [1], [2]):"
    )

    return user_prompt, sources


# ============================================================
# Flask Routes
# ============================================================
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/upload", methods=["POST"])
def api_upload():
    """Upload a PDF and index it."""
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF files are supported"}), 400

    # Save file
    filename = file.filename.rsplit(".", 1)[0]
    doc_id = hashlib.md5(filename.encode()).hexdigest()[:12]
    filepath = UPLOAD_DIR / f"{doc_id}.pdf"
    file.save(str(filepath))

    try:
        chunk_count = index_document(str(filepath), doc_id)
        return jsonify({
            "success": True,
            "doc_id": doc_id,
            "filename": file.filename,
            "chunks": chunk_count
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/chat", methods=["POST"])
def api_chat():
    """Chat with documents using RAG."""
    data = request.get_json()
    query = data.get("query", "").strip()
    doc_id = data.get("doc_id", "").strip()
    model = data.get("model", "").strip() or None

    if not query:
        return jsonify({"error": "No query provided"}), 400
    if not doc_id:
        return jsonify({"error": "No document selected"}), 400

    # Retrieve relevant chunks
    chunks = retrieve_relevant_chunks(query, doc_id)
    if not chunks:
        return jsonify({
            "answer": "I couldn't find any relevant information in the uploaded document to answer this question.",
            "sources": [],
            "chunks_found": 0
        })

    # Build RAG prompt
    rag_prompt, sources = build_rag_prompt(query, chunks)

    # Get LLM response
    try:
        messages = [
            {"role": "system", "content": "You are a helpful document assistant."},
            {"role": "user", "content": rag_prompt}
        ]
        answer = call_llm(messages, model)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    return jsonify({
        "answer": answer,
        "sources": sources,
        "chunks_found": len(chunks)
    })


@app.route("/api/models", methods=["GET"])
def api_models():
    """List available Ollama models."""
    try:
        import requests
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=10)
        if resp.status_code == 200:
            models = [m["name"] for m in resp.json().get("models", [])]
            return jsonify({"models": models, "provider": "ollama"})
    except Exception:
        pass

    # Check OpenAI
    if OPENAI_API_KEY:
        return jsonify({
            "models": [os.environ.get("DEFAULT_MODEL", "gpt-4o-mini")],
            "provider": "openai"
        })

    return jsonify({"models": [], "provider": "none"})


@app.route("/api/check", methods=["GET"])
def api_check():
    """Health check - what's available?"""
    status = {
        "ollama": False,
        "openai": bool(OPENAI_API_KEY),
        "embedding_model": "unknown"
    }

    try:
        import requests
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        status["ollama"] = resp.status_code == 200
    except Exception:
        pass

    try:
        from sentence_transformers import SentenceTransformer
        status["embedding_model"] = "sentence-transformers (all-MiniLM-L6-v2)"
    except Exception:
        status["embedding_model"] = "ollama (nomic-embed-text) or fallback"

    return jsonify(status)


if __name__ == "__main__":
    logger.info("=" * 50)
    logger.info("  ggx的设计")
    logger.info(f"  OpenAI API: {'configured' if OPENAI_API_KEY else 'not set'} ({OPENAI_BASE_URL})")
    logger.info(f"  Ollama:     {OLLAMA_BASE_URL} ({'enabled' if ENABLE_OLLAMA else 'disabled'})")
    logger.info(f"  URL:        http://localhost:{os.environ.get('PORT', '5000')}")
    logger.info("=" * 50)
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=DEBUG)
