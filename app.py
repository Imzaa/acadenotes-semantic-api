import os
import json
import re
import uuid
import numpy as np
import requests
import mysql.connector

from flask import Flask, request, jsonify

app = Flask(__name__)

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
HF_TOKEN = os.getenv("HF_TOKEN", "")

HF_EMBED_URL = f"https://api-inference.huggingface.co/pipeline/feature-extraction/{EMBED_MODEL}"


def get_db():
    return mysql.connector.connect(
        host=os.environ["DB_HOST"],
        port=int(os.getenv("DB_PORT", "3306")),
        user=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
        database=os.environ["DB_NAME"],
        connection_timeout=10,
    )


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


def hf_embed(text: str):
    headers = {}

    if HF_TOKEN:
        headers["Authorization"] = f"Bearer {HF_TOKEN}"

    payload = {
        "inputs": text,
        "options": {
            "wait_for_model": True
        }
    }

    response = requests.post(
        HF_EMBED_URL,
        headers=headers,
        json=payload,
        timeout=60
    )

    if response.status_code < 200 or response.status_code >= 300:
        raise RuntimeError(f"HF API error {response.status_code}: {response.text}")

    data = response.json()

    if isinstance(data, dict) and "error" in data:
        raise RuntimeError(data["error"])

    arr = np.array(data, dtype=float)

    # Hugging Face may return token embeddings.
    # Average them into one document vector.
    while arr.ndim > 1:
        arr = arr.mean(axis=0)

    return normalize_vector(arr)


def make_embedding(text: str):
    chunks = chunk_text(text)

    if not chunks:
        return []

    # Limit chunks so one PDF does not make too many API calls
    chunks = chunks[:5]

    vectors = []

    for chunk in chunks:
        try:
            vector = hf_embed(chunk)

            if vector:
                vectors.append(vector)

        except Exception as e:
            print(f"Embedding error: {e}")

    if not vectors:
        return []

    mean_vector = np.mean(np.array(vectors, dtype=float), axis=0)

    return normalize_vector(mean_vector)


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


@app.route("/db-test", methods=["GET"])
def db_test():
    try:
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("SELECT 1")
        cursor.fetchone()
        cursor.close()
        conn.close()

        return jsonify({
            "status": "ok",
            "message": "Database connection successful"
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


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
            "message": str(e)
        }), 500


@app.route("/index", methods=["POST"])
def index_file():
    data = request.get_json(force=True)

    file_id = data.get("file_id")
    raw_text = clean_text(data.get("raw_text", ""))

    if not file_id:
        return jsonify({"error": "file_id is required"}), 400

    if not raw_text:
        return jsonify({"error": "raw_text is empty"}), 400

    embedding = make_embedding(raw_text)

    if not embedding:
        return jsonify({"error": "embedding failed"}), 500

    embedding_json = json.dumps(embedding)

    try:
        conn = get_db()
        cursor = conn.cursor(dictionary=True)

        cursor.execute(
            "SELECT content_id FROM file_content WHERE file_id = %s",
            (file_id,)
        )

        existing = cursor.fetchone()

        if existing:
            cursor.execute(
                """
                UPDATE file_content
                SET raw_text = %s,
                    vector_embedding = %s
                WHERE file_id = %s
                """,
                (raw_text, embedding_json, file_id)
            )
        else:
            cursor.execute(
                """
                INSERT INTO file_content
                    (content_id, file_id, vector_embedding, raw_text)
                VALUES
                    (%s, %s, %s, %s)
                """,
                ("CONTENT_" + uuid.uuid4().hex[:16], file_id, embedding_json, raw_text)
            )

        conn.commit()
        cursor.close()
        conn.close()

        return jsonify({
            "status": "ok",
            "file_id": file_id,
            "dimension": len(embedding),
            "message": "File indexed successfully"
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


@app.route("/search", methods=["POST"])
def search():
    data = request.get_json(force=True)

    query = clean_text(data.get("query", ""))
    top_k = int(data.get("top_k", 10))
    min_score = float(data.get("min_score", 0.25))

    if len(query) < 2:
        return jsonify([])

    query_embedding = make_embedding(query)

    if not query_embedding:
        return jsonify([])

    try:
        conn = get_db()
        cursor = conn.cursor(dictionary=True)

        cursor.execute(
            """
            SELECT
                f.file_id,
                f.file_name,
                f.subject_code,
                f.description,
                f.file_path,
                fc.raw_text,
                fc.vector_embedding
            FROM file_content fc
            JOIN `file` f ON f.file_id = fc.file_id
            WHERE fc.vector_embedding IS NOT NULL
              AND fc.vector_embedding != ''
              AND fc.vector_embedding != '[]'
            """
        )

        rows = cursor.fetchall()
        cursor.close()
        conn.close()

        results = []

        for row in rows:
            try:
                doc_embedding = json.loads(row["vector_embedding"])
            except Exception:
                continue

            score = cosine_similarity(query_embedding, doc_embedding)

            if score < min_score:
                continue

            raw_text = row.get("raw_text") or ""
            snippet = extract_snippet(raw_text, query)

            results.append({
                "file_id": row["file_id"],
                "file_name": row["file_name"],
                "subject_code": row.get("subject_code") or "",
                "description": row.get("description") or "",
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
