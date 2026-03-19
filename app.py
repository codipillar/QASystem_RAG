from __future__ import annotations

import os
import uuid
import io
import logging
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np
import faiss
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from openai import OpenAI
import PyPDF2
import docx
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Config ─────────────────────────────────────────────────────────────────────
OPENAI_API_KEY  = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL    = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
EMBED_MODEL     = "text-embedding-3-small"   # OpenAI embedding — no local model needed
EMBED_DIM       = 1536
CHUNK_SIZE      = 800    # characters
CHUNK_OVERLAP   = 150
TOP_K           = 6      # chunks retrieved per query
SIMILARITY_THRESHOLD = 0.25

# ── App & global state ─────────────────────────────────────────────────────────
app = FastAPI(title="Document Q&A")
Path("static").mkdir(exist_ok=True)

# In-memory stores (reset on restart; good for MVP)
documents: Dict[str, dict] = {}   # doc_id -> {name, chunk_count}
chunks: List[dict]          = []   # [{doc_id, text, chunk_idx}]
faiss_index: Optional[faiss.IndexFlatIP] = None

if OPENAI_API_KEY:
    openai_client = OpenAI(api_key=OPENAI_API_KEY)
else:
    openai_client = None
    logger.warning("OPENAI_API_KEY not set — /upload and /ask endpoints will not work.")


# ── Helpers ────────────────────────────────────────────────────────────────────

def init_faiss() -> faiss.IndexFlatIP:
    """Inner-product index (cosine similarity on L2-normalised vectors)."""
    return faiss.IndexFlatIP(EMBED_DIM)


def embed(texts: List[str]) -> np.ndarray:
    """Call OpenAI embeddings API and return L2-normalised float32 array."""
    response = openai_client.embeddings.create(
        model=EMBED_MODEL,
        input=texts,
    )
    vecs = np.array([d.embedding for d in response.data], dtype="float32")
    faiss.normalize_L2(vecs)
    return vecs


def chunk_text(text: str) -> List[str]:
    """Split text into overlapping fixed-size chunks."""
    pieces = []
    start  = 0
    text   = text.strip()
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        pieces.append(text[start:end].strip())
        if end == len(text):
            break
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return [p for p in pieces if len(p) > 30]   # drop tiny fragments


def extract_text(filename: str, data: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        reader = PyPDF2.PdfReader(io.BytesIO(data))
        return "\n".join(p.extract_text() or "" for p in reader.pages)
    elif ext == ".docx":
        doc = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs)
    else:
        return data.decode("utf-8", errors="replace")


def rebuild_index() -> None:
    """Rebuild FAISS index from all current chunks."""
    global faiss_index
    faiss_index = init_faiss()
    if not chunks:
        return
    vecs = embed([c["text"] for c in chunks])
    faiss_index.add(vecs)


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/", response_class=FileResponse)
def root():
    return FileResponse("static/index.html")


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    if not openai_client:
        raise HTTPException(503, "OPENAI_API_KEY is not configured on the server.")

    allowed = {".pdf", ".txt", ".md", ".docx", ".csv"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Allowed: {', '.join(allowed)}")

    data = await file.read()
    if len(data) > 20 * 1024 * 1024:
        raise HTTPException(400, "File too large (max 20 MB).")

    text = extract_text(file.filename, data)
    if not text.strip():
        raise HTTPException(400, "Could not extract any text from the file.")

    doc_id     = str(uuid.uuid4())
    doc_chunks = chunk_text(text)

    for i, chunk_val in enumerate(doc_chunks):
        chunks.append({"doc_id": doc_id, "chunk_idx": i, "text": chunk_val})

    documents[doc_id] = {
        "id":          doc_id,
        "name":        file.filename,
        "chunk_count": len(doc_chunks),
    }

    rebuild_index()

    logger.info("Uploaded '%s' → %d chunks (total: %d)", file.filename, len(doc_chunks), len(chunks))
    return {"id": doc_id, "name": file.filename, "chunks": len(doc_chunks)}


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str):
    if doc_id not in documents:
        raise HTTPException(404, "Document not found.")

    global chunks
    chunks = [c for c in chunks if c["doc_id"] != doc_id]
    del documents[doc_id]
    rebuild_index()
    return {"deleted": doc_id}


@app.get("/documents")
def list_documents():
    return list(documents.values())


class QuestionRequest(BaseModel):
    question: str


@app.post("/ask")
def ask_question(req: QuestionRequest):
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty.")

    if not openai_client:
        raise HTTPException(503, "OPENAI_API_KEY is not configured on the server.")

    if not chunks:
        return {
            "answer":  "No documents have been uploaded yet. Please upload at least one document first.",
            "sources": [],
        }

    # ── Retrieve top-k relevant chunks ──────────────────────────────────────
    query_vec = embed([req.question])
    k         = min(TOP_K, len(chunks))
    distances, indices = faiss_index.search(query_vec, k)

    retrieved = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx != -1 and float(dist) >= SIMILARITY_THRESHOLD:
            retrieved.append(chunks[idx])

    if not retrieved:
        return {
            "answer":  "I don't have information about this in the uploaded documents.",
            "sources": [],
        }

    # ── Build context ─────────────────────────────────────────────────────────
    context_parts = []
    seen_docs: Set[str] = set()
    for c in retrieved:
        doc_name = documents.get(c["doc_id"], {}).get("name", "unknown")
        context_parts.append(f"[{doc_name}]\n{c['text']}")
        seen_docs.add(c["doc_id"])

    context = "\n\n---\n\n".join(context_parts)

    # ── Strict RAG prompt ─────────────────────────────────────────────────────
    system_prompt = (
        "You are a precise document Q&A assistant. "
        "Your ONLY job is to answer questions based strictly on the context excerpts provided below. "
        "Rules you MUST follow:\n"
        "1. Answer ONLY using information explicitly present in the context.\n"
        "2. If the answer is not in the context, respond EXACTLY with: "
        "\"I don't have information about this in the uploaded documents.\"\n"
        "3. Do NOT use any external knowledge or make assumptions beyond the context.\n"
        "4. Keep answers concise and factual.\n"
        "5. If the context partially answers the question, provide what is available "
        "and note what is missing.\n"
    )

    user_prompt = f"Context:\n\n{context}\n\n---\n\nQuestion: {req.question}"

    response = openai_client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        temperature=0.0,
        max_tokens=1024,
    )

    answer  = response.choices[0].message.content.strip()
    sources = [
        {"doc_id": doc_id, "name": documents.get(doc_id, {}).get("name", "unknown")}
        for doc_id in seen_docs
    ]

    return {"answer": answer, "sources": sources}


# ── Mount static files last ────────────────────────────────────────────────────
app.mount("/static", StaticFiles(directory="static"), name="static")
