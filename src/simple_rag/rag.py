import os
import re
import time
import uuid
from multiprocessing import resource_tracker
from unittest import result

import numpy as np
import pymupdf
from fastembed import TextEmbedding
from openai import APIStatusError, OpenAI

# --- Configurations ---
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise RuntimeError("Please set the GROQ_API_KEY environment variable.")

EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # local, free — ONNX via fastembed, no torch
CHAT_MODEL = "openai/gpt-oss-120b"  # Groq, free tier
CHUNK_SIZE = 1024
CHUNK_OVERLAP = 200
TOP_K = 5
MAX_RETRIES = 3
SESSION_TTL_SECONDS = 3600  # 1 hour of inactivity before a session is purged
MAX_CHUNKS = 2000  # caps chunks per document (~2M chars, ~400-500 pages — a book)
DEV_MODE = os.environ.get("ENVIRONMENT", "production").lower() == "development"

client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=GROQ_API_KEY)
_embedder = TextEmbedding(model_name=EMBED_MODEL)

# Session-scoped document store:
#   session_documents[session_id][doc_id] = { "name", "chunks", "embeddings", "num_chunks" }
session_documents: dict[str, dict[str, dict]] = {}
# Tracks the last time each session was active (unix timestamp)
session_last_seen: dict[str, float] = {}


# ---------------------------------------------------------------------------
# 1. Extract text from a document (PDF or EPUB)
# ---------------------------------------------------------------------------
SUPPORTED_EXTENSIONS = {".pdf", ".epub"}


def extract_text_from_bytes(file_bytes: bytes, filename: str = "upload.pdf") -> str:
    doc=pymupdf.open(stream=file_bytes, filetype=filename)
    return "\n".join(page.get_text() for page in doc) # type: ignore

def extract_text_from_path(doc_path: str) -> str:
    doc=pymupdf.open(doc_path)
    return "\n".join(page.get_text() for page in doc) # type: ignore

# ---------------------------------------------------------------------------
# 2. Split text into overlapping chunks on sentence boundaries
# ---------------------------------------------------------------------------

def _split_sentences(text: str) -> list[str]:

    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])",text)

    #Further split on double-newlines (para boundaries)
    result: list[str]=[]
    for s in sentences:
        parts=re.split(r"\n{2,}", s)
        result.extend(p.strip() for p in parts if p.strip())

    return result

def chunk_text(text: str, size: int =CHUNK_SIZE, overlap: int =CHUNK_OVERLAP) -> list[str]:

    sentences=_split_sentences(text)

    if not sentences:
        return []

    chunks: list[str] = []
    current_chunk: list[str] = []
    current_length = 0

    for sentence in sentences:
        sentence_len = len(sentence)

        # If a single sentence is longer than the target size, add it as
        # its own chunk rather than dropping it.

        if sentence_len > size and current_chunk:

            chunks.append(" ".join(current_chunk))
            current_chunk = [sentence]
            current_length = sentence_len
            continue

        if current_length + sentence_len + 1 > size and current_chunk:
            chunks.append(" ".join(current_chunk))

            overlap_chunk: list[str] = []
            overlap_length = 0

            for s in reversed(current_chunk):
                if overlap_length + len(s) + 1 > overlap:
                    break


                overlap_chunk.insert(0, s)
                overlap_length += len(s) + 1
                
            current_chunk = overlap_chunk
            current_length = overlap_length

        current_chunk.append(sentence)
        current_length += sentence_len + 1

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks

# ---------------------------------------------------------------------------
# 3. Embed texts locally (fastembed, ONNX runtime, no API call)
# ---------------------------------------------------------------------------

def embed(texts: list[str], on_progress=None) -> list[list[float]]: # type: ignore

    embeddings=[]

    for i, vector in enumerate(_embedder.embed(texts), start=1):
        embeddings.append(vector)
        if on_progress:
            on_progress(i, len(texts))
        return embeddings


# ---------------------------------------------------------------------------
# 4. Retrieve top-k relevant chunks (cosine similarity)
# ---------------------------------------------------------------------------


def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def retrieve(
    query: str,
    chunks: list[str],
    chunk_embeddings: list[list[float]],
    top_k: int = TOP_K,
) -> list[str]:
    query_embedding = embed([query])[0]
    scores = [cosine_similarity(query_embedding, ce) for ce in chunk_embeddings]
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [chunks[i] for i in top_indices]