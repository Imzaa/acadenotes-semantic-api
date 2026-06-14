import os
import json
import re
import io

import numpy as np
import requests
from pypdf import PdfReader
from flask import Flask, request, jsonify

app = Flask(__name__)

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
HF_TOKEN = os.getenv("HF_TOKEN", "")

ENDPOINTS = []

custom_url = os.getenv("HF_EMBED_URL", "").strip()
if custom_url:
    ENDPOINTS.append(custom_url)

ENDPOINTS.extend([
    f"https://router.huggingface.co/hf-inference/models/{EMBED_MODEL}/pipeline/feature-extraction",
    f"https://router.huggingface.co/hf-inference/pipeline/feature-extraction/{EMBED_MODEL}",
    f"https://api-inference.huggingface.co/pipeline/feature-extraction/{EMBED_MODEL}",
])


def clean_text(text: str) -> str:
    text = text or ""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 150):
    text = clean_text(text)

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])

        if end >= len(text):
            break

        start = end - overlap

    return chunks


def normalize_vector(vector):
    vector = np.array(vector, dtype=float)
    norm = np.linalg.norm(vector)

    if norm == 0:
        return []

    return (vector / norm).astype(float).tolist()


def parse_hf_response(data):
    if isinstance(data, dict):
        if "error" in data:
            raise RuntimeError(data["error"])

        if "embedding" in data:
            data = data["embedding"]
        elif "embeddings" in data:
            data = data["embeddings"]
        else:
            raise RuntimeError(f"Unexpected HF response: {data}")

    arr = np.array(data, dtype=float)

    # HF feature extraction can return:
    # [384]
    # [[token vectors]]
    # [[[token vectors]]]
    # Average until it becomes one vector.
    while arr.ndim > 1:
        arr = arr.mean(axis=0)

    return normalize_vector(arr)


def hf_embed(text: str):
    headers = {
        "Content-Type": "application/json"
    }

    if HF_TOKEN:
        headers["Authorization"] = f"Bearer {HF_TOKEN}"

    payload = {
        "inputs": text,
        "options": {
            "wait_for_model": True
        }
    }

    errors = []

    for url in ENDPOINTS:
        try:
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=60
            )

            if response.status_code < 200 or response.status_code >= 300:
                errors.append(
                    f"{url} -> HTTP {response.status_code}: {response.text[:300]}"
                )
                continue

            data = response.json()
            vector = parse_hf_response(data)

            if vector:
                return vector

            errors.append(f"{url} -> Empty vector")

        except Exception as e:
            errors.append(f"{url} -> {str(e)}")

    raise RuntimeError("All embedding endpoints failed: " + " | ".join(errors))


def make_embedding(text: str):
    chunks = chunk_text(text)

    if not chunks:
        return []

    # Limit chunks so one PDF does not call HF too many times.
    chunks = chunks[:5]

    vectors = []

    for chunk in chunks:
        vector = hf_embed(chunk)

        if vector:
            vectors.append(vector)

    if not vectors:
        return []

    mean_vector = np.mean(np.array(vectors, dtype=float), axis=0)

    return normalize_vector(mean_vector)


def extract_pdf_text_from_bytes(pdf_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))

    texts = []

    for page in reader.pages:
        page_text = page.extract_text() or ""
        texts.append(page_text)

    return clean_text(" ".join(texts))


def cosine_similarity(a, b):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)

    if a.size == 0 or b.size == 0:
        return 0.0

    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def extract_snippet(raw_text: str, query: str):
    raw_text = clean_text(raw_text)

    if not raw_text:
        return ""

    words = re.findall(r"\w+", query.lower())
    words = [w for w in words if len(w) > 2]

    lower_text = raw_text.lower()
    position = -1

    for word in words:
        position = lower_text.find(word)

        if position != -1:
            break

    if position == -1:
        return raw_text[:250] + ("..." if len(raw_text) > 250 else "")

    start = max(0, position - 100)
    end = min(len(raw_text), position + 250)

    snippet = raw_text[start:end]

    if start > 0:
        snippet = "..." + snippet

    if end < len(raw_text):
        snippet += "..."

    return snippet


def count_words(raw_text: str, query: str):
    raw_text = raw_text.lower()
    words = re.findall(r"\w+", query.lower())
    words = [w for w in words if len(w) > 2]

    total = 0

    for word in words:
        total += raw_text.count(word)

    return total


def decode_vector(value):
    if value is None:
        return []

    if isinstance(value, list):
        return value

    if isinstance(value, str):
        value = value.strip()

        if value == "" or value == "[]":
            return []

        return json.loads(value)

    return []


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "ok",
        "message": "AcadeNotes Semantic API"
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "message": "AcadeNotes semantic API is running"
    })


@app.route("/embed-test", methods=["GET"])
def embed_test():
    try:
        vector = make_embedding("This is a test sentence for semantic search.")

        return jsonify({
            "status": "ok",
            "dimension": len(vector),
            "preview": vector[:5]
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e),
            "dimension": 0,
            "preview": []
        }), 500


@app.route("/embed", methods=["POST"])
def embed():
    try:
        data = request.get_json(force=True)
        text = clean_text(data.get("text", ""))

        if not text:
            return jsonify({
                "status": "error",
                "message": "text is required",
                "embedding": [],
                "dimension": 0
            }), 400

        vector = make_embedding(text)

        if not vector:
            return jsonify({
                "status": "error",
                "message": "Embedding returned empty vector",
                "embedding": [],
                "dimension": 0
            }), 500

        return jsonify({
            "status": "ok",
            "dimension": len(vector),
            "embedding": vector
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e),
            "embedding": [],
            "dimension": 0
        }), 500


@app.route("/extract-test", methods=["POST"])
def extract_test():
    try:
        if "file" not in request.files:
            return jsonify({
                "status": "error",
                "message": "PDF file is required",
                "raw_text": "",
                "text_length": 0
            }), 400

        uploaded_file = request.files["file"]
        pdf_bytes = uploaded_file.read()

        if not pdf_bytes:
            return jsonify({
                "status": "error",
                "message": "Uploaded PDF is empty",
                "raw_text": "",
                "text_length": 0
            }), 400

        raw_text = extract_pdf_text_from_bytes(pdf_bytes)

        return jsonify({
            "status": "ok" if raw_text else "error",
            "message": "Text extracted" if raw_text else "No readable text extracted from PDF",
            "file_name": uploaded_file.filename,
            "text_length": len(raw_text),
            "raw_text_preview": raw_text[:500],
            "raw_text": raw_text
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e),
            "raw_text": "",
            "text_length": 0
        }), 500


@app.route("/extract-embed", methods=["POST"])
def extract_embed():
    try:
        if "file" not in request.files:
            return jsonify({
                "status": "error",
                "message": "PDF file is required",
                "raw_text": "",
                "embedding": [],
                "dimension": 0
            }), 400

        uploaded_file = request.files["file"]
        pdf_bytes = uploaded_file.read()

        if not pdf_bytes:
            return jsonify({
                "status": "error",
                "message": "Uploaded PDF is empty",
                "raw_text": "",
                "embedding": [],
                "dimension": 0
            }), 400

        raw_text = extract_pdf_text_from_bytes(pdf_bytes)

        if not raw_text:
            return jsonify({
                "status": "error",
                "message": "No readable text extracted from PDF",
                "raw_text": "",
                "embedding": [],
                "dimension": 0
            }), 500

        vector = make_embedding(raw_text)

        if not vector:
            return jsonify({
                "status": "error",
                "message": "Text extracted, but embedding failed",
                "raw_text": raw_text,
                "text_length": len(raw_text),
                "embedding": [],
                "dimension": 0
            }), 500

        return jsonify({
            "status": "ok",
            "message": "PDF extracted and embedded successfully",
            "file_name": uploaded_file.filename,
            "raw_text": raw_text,
            "text_length": len(raw_text),
            "embedding": vector,
            "dimension": len(vector)
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e),
            "raw_text": "",
            "embedding": [],
            "dimension": 0
        }), 500


@app.route("/search", methods=["POST"])
def search():
    try:
        data = request.get_json(force=True)

        query = clean_text(data.get("query", ""))
        documents = data.get("documents", [])
        top_k = int(data.get("top_k", 10))
        min_score = float(data.get("min_score", 0.25))

        if len(query) < 2:
            return jsonify([])

        if not documents:
            return jsonify({
                "status": "error",
                "message": "documents array is required because Render cannot access your MySQL directly"
            }), 400

        query_embedding = make_embedding(query)

        if not query_embedding:
            return jsonify([])

        results = []

        for doc in documents:
            try:
                doc_embedding = decode_vector(
                    doc.get("vector_embedding") or doc.get("embedding")
                )
            except Exception:
                continue

            if not doc_embedding:
                continue

            score = cosine_similarity(query_embedding, doc_embedding)

            if score < min_score:
                continue

            raw_text = doc.get("raw_text") or ""
            snippet = extract_snippet(raw_text, query)

            results.append({
                "file_id": doc.get("file_id"),
                "file_name": doc.get("file_name") or "Unknown",
                "subject_code": doc.get("subject_code") or "",
                "description": doc.get("description") or "",
                "snippet": snippet,
                "context_sentences": [snippet],
                "score": round(score, 4),
                "word_count": count_words(raw_text, query),
            })

        results.sort(key=lambda x: x["score"], reverse=True)

        return jsonify(results[:top_k])

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port)
