"""Image Classifier web app: upload -> AI classification -> SQLite -> results + history page."""
import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone

from flask import Flask, g, jsonify, render_template, request, send_from_directory
from PIL import Image, UnidentifiedImageError

from classifier import ImageClassifier, ModelNotReady
from clip_classifier import ClipClassifier, clip_assets_present, describe_backend

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
DB_PATH = os.environ.get("DB_PATH", os.path.join(BASE_DIR, "classifier.db"))
ALLOWED = {"png", "jpg", "jpeg", "gif", "bmp", "webp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB
os.makedirs(UPLOAD_DIR, exist_ok=True)

_classifier = None
_model_error = None


def build_classifier():
    """CLASSIFIER_BACKEND = clip | mobilenet | auto (default: CLIP if it has been set up, else MobileNet)."""
    backend = os.environ.get("CLASSIFIER_BACKEND", "auto").lower()
    if backend == "clip" or (backend == "auto" and clip_assets_present()):
        return ClipClassifier()
    return ImageClassifier()


def get_classifier():
    """Load the model lazily so the site still opens if it hasn't been downloaded yet."""
    global _classifier, _model_error
    if _classifier is None:
        try:
            _classifier = build_classifier()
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
                   created_at TEXT NOT NULL,
                   model TEXT NOT NULL DEFAULT 'unknown'  -- which AI model made the prediction
               )"""
        )
        # upgrade databases created before the model column existed
        cols = [r[1] for r in db.execute("PRAGMA table_info(predictions)")]
        if "model" not in cols:
            db.execute("ALTER TABLE predictions ADD COLUMN model TEXT NOT NULL DEFAULT 'unknown'")


def row_to_dict(row):
    return {
        "id": row["id"],
        "image_url": f"/uploads/{row['filename']}",
        "original_name": row["original_name"],
        "top_label": row["top_label"],
        "top_confidence": row["top_confidence"],
        "results": json.loads(row["results_json"]),
        "created_at": row["created_at"],
        "model": row["model"],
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
        clf = get_classifier()
        return jsonify({"model_ready": True, "model_name": clf.name, "num_labels": clf.num_labels})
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
        clf = get_classifier()
        results = clf.predict(image, top_k=5)
    except ModelNotReady as e:
        return jsonify({"error": str(e)}), 503

    saved_name = f"{uuid.uuid4().hex}.{ext}"
    file.stream.seek(0)
    file.save(os.path.join(UPLOAD_DIR, saved_name))

    db = get_db()
    cur = db.execute(
        "INSERT INTO predictions (filename, original_name, top_label, top_confidence, results_json, created_at, model)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            saved_name,
            os.path.basename(file.filename),
            results[0]["label"],
            results[0]["confidence"],
            json.dumps(results),
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            getattr(clf, "name", "unknown"),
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
    print(f"\n>>> Model backend: {describe_backend()}\n>>> Project folder: {BASE_DIR}\n")
    app.run(debug=True, port=5000)
