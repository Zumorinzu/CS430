"""Image Classifier web app: upload -> AI classification -> SQLite -> results + history page."""
import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone

from flask import Flask, g, jsonify, render_template, request, send_from_directory
from PIL import Image, UnidentifiedImageError

from classifier import ImageClassifier, ModelNotReady

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
DB_PATH = os.environ.get("DB_PATH", os.path.join(BASE_DIR, "classifier.db"))
ALLOWED = {"png", "jpg", "jpeg", "gif", "bmp", "webp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB
os.makedirs(UPLOAD_DIR, exist_ok=True)

_classifier = None
_model_error = None


def get_classifier():
    """Load the model lazily so the site still opens if it hasn't been downloaded yet."""
    global _classifier, _model_error
    if _classifier is None:
        try:
            _classifier = ImageClassifier()
            _model_error = None
        except ModelNotReady as e:
            _model_error = str(e)
            raise
    return _classifier


# ---------- database ----------
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_exc):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    with sqlite3.connect(DB_PATH) as db:
        db.execute(
            """CREATE TABLE IF NOT EXISTS predictions (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   filename TEXT NOT NULL,          -- saved file name in uploads/
                   original_name TEXT NOT NULL,     -- name the user uploaded
                   top_label TEXT NOT NULL,
                   top_confidence REAL NOT NULL,
                   results_json TEXT NOT NULL,      -- top-5 predictions as JSON
                   created_at TEXT NOT NULL
               )"""
        )


def row_to_dict(row):
    return {
        "id": row["id"],
        "image_url": f"/uploads/{row['filename']}",
        "original_name": row["original_name"],
        "top_label": row["top_label"],
        "top_confidence": row["top_confidence"],
        "results": json.loads(row["results_json"]),
        "created_at": row["created_at"],
    }


# ---------- routes ----------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/uploads/<path:name>")
def uploaded_file(name):
    return send_from_directory(UPLOAD_DIR, name)


@app.route("/api/status")
def status():
    try:
        get_classifier()
        return jsonify({"model_ready": True})
    except ModelNotReady as e:
        return jsonify({"model_ready": False, "message": str(e)})


@app.route("/api/classify", methods=["POST"])
def classify():
    file = request.files.get("image")
    if not file or not file.filename:
        return jsonify({"error": "Please choose an image file."}), 400
    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in ALLOWED:
        return jsonify({"error": f"Unsupported file type. Use: {', '.join(sorted(ALLOWED))}."}), 400

    try:
        image = Image.open(file.stream)
        image.load()
    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "That file could not be read as an image."}), 400

    try:
        results = get_classifier().predict(image, top_k=5)
    except ModelNotReady as e:
        return jsonify({"error": str(e)}), 503

    saved_name = f"{uuid.uuid4().hex}.{ext}"
    file.stream.seek(0)
    file.save(os.path.join(UPLOAD_DIR, saved_name))

    db = get_db()
    cur = db.execute(
        "INSERT INTO predictions (filename, original_name, top_label, top_confidence, results_json, created_at)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        (
            saved_name,
            os.path.basename(file.filename),
            results[0]["label"],
            results[0]["confidence"],
            json.dumps(results),
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
        ),
    )
    db.commit()
    row = db.execute("SELECT * FROM predictions WHERE id = ?", (cur.lastrowid,)).fetchone()
    return jsonify(row_to_dict(row)), 201


@app.route("/api/history")
def history():
    rows = get_db().execute("SELECT * FROM predictions ORDER BY id DESC").fetchall()
    return jsonify([row_to_dict(r) for r in rows])


@app.route("/api/history/<int:pred_id>", methods=["DELETE"])
def delete_prediction(pred_id):
    db = get_db()
    row = db.execute("SELECT filename FROM predictions WHERE id = ?", (pred_id,)).fetchone()
    if row is None:
        return jsonify({"error": "Not found."}), 404
    db.execute("DELETE FROM predictions WHERE id = ?", (pred_id,))
    db.commit()
    try:
        os.remove(os.path.join(UPLOAD_DIR, row["filename"]))
    except FileNotFoundError:
        pass
    return jsonify({"deleted": pred_id})


@app.errorhandler(413)
def too_large(_e):
    return jsonify({"error": "Image is too large (max 10 MB)."}), 413


init_db()

if __name__ == "__main__":
    app.run(debug=True, port=5000)
