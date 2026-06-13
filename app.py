import os
import json
import re
import uuid
import numpy as np
import mysql.connector

from flask import Flask, request, jsonify
from sentence_transformers import SentenceTransformer

app = Flask(__name__)

MODEL_NAME = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
model = SentenceTransformer(MODEL_NAME)


def get_db():
    return mysql.connector.connect(
        host=os.environ["DB_HOST"],
        port=int(os.getenv("DB_PORT", "3306")),
        user=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
        database=os.environ["DB_NAME"],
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


def make_embedding(text: str):
    chunks = chunk_text(text)

    if not chunks:
        return []

    vectors = model.encode(chunks, normalize_embeddings=True)

    mean_vector = np.mean(vectors, axis=0)
    norm = np.linalg.norm(mean_vector)

    if norm == 0:
        return []

    mean_vector = mean_vector / norm

    return mean_vector.astype(float).tolist()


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
    app.run(host="0.0.0.0", port=5000)