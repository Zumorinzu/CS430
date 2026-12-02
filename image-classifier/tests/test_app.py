"""Tests for the upload -> classify -> save -> history workflow.

Uses a stand-in classifier so the tests run without downloading the real model.
Run from the project folder:  python tests/test_app.py
"""
import io
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

tmp = tempfile.mkdtemp()
os.environ["DB_PATH"] = os.path.join(tmp, "test.db")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import app as appmod  # noqa: E402
from classifier import ImageClassifier  # noqa: E402

appmod.UPLOAD_DIR = os.path.join(tmp, "uploads")
os.makedirs(appmod.UPLOAD_DIR, exist_ok=True)


class FakeClassifier:
    name = "Fake model"
    num_labels = 5

    def predict(self, image, top_k=5):
        return [{"label": f"fake label {i}", "confidence": 0.5 / (i + 1)} for i in range(top_k)]


appmod._classifier = FakeClassifier()
client = appmod.app.test_client()


def png_bytes(color=(200, 30, 30), size=(300, 200)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    buf.seek(0)
    return buf


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        sys.exit(1)


# preprocessing shape/dtype (real code, no model needed)
x = ImageClassifier.preprocess(Image.new("RGBA", (640, 300), (10, 200, 10, 255)))
check("preprocess shape is (1,3,224,224)", x.shape == (1, 3, 224, 224))
check("preprocess dtype float32", x.dtype == np.float32)

check("history starts empty", client.get("/api/history").get_json() == [])

r = client.post("/api/classify", data={"image": (png_bytes(), "red.png")}, content_type="multipart/form-data")
check("classify returns 201", r.status_code == 201)
body = r.get_json()
check("result has top label", body["top_label"] == "fake label 0" and len(body["results"]) == 5)
check("image file saved to disk", len(os.listdir(appmod.UPLOAD_DIR)) == 1)
check("saved image is served", client.get(body["image_url"]).status_code == 200)

h = client.get("/api/history").get_json()
check("history shows saved record", len(h) == 1 and h[0]["original_name"] == "red.png")
check("record remembers which model made it", h[0]["model"] == "Fake model")
check("status reports model name", client.get("/api/status").get_json()["model_name"] == "Fake model")

# persistence: a brand-new connection (as after an app restart) still sees the data
import sqlite3  # noqa: E402

n = sqlite3.connect(os.environ["DB_PATH"]).execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
check("record persisted in SQLite file", n == 1)

r = client.post("/api/classify", data={"image": (io.BytesIO(b"not an image"), "x.png")}, content_type="multipart/form-data")
check("corrupt image rejected with 400", r.status_code == 400)
r = client.post("/api/classify", data={"image": (io.BytesIO(b"hi"), "x.txt")}, content_type="multipart/form-data")
check("wrong extension rejected with 400", r.status_code == 400)
check("missing file rejected with 400", client.post("/api/classify", data={}).status_code == 400)

d = client.delete(f"/api/history/{body['id']}")
check("delete works", d.status_code == 200 and client.get("/api/history").get_json() == [])
check("delete removes file", os.listdir(appmod.UPLOAD_DIR) == [])
check("delete unknown id is 404", client.delete("/api/history/999").status_code == 404)

# without model files, the real loader should fail gracefully
appmod._classifier = None
r = client.post("/api/classify", data={"image": (png_bytes(), "a.png")}, content_type="multipart/form-data")
check("missing model returns 503 with message", r.status_code == 503 and "setup_model" in r.get_json()["error"])
check("status reports model not ready", client.get("/api/status").get_json()["model_ready"] is False)
check("index page loads", client.get("/").status_code == 200)

# CLIP backend requested but not set up -> clear 503 message, not a crash
appmod._classifier = None
os.environ["CLASSIFIER_BACKEND"] = "clip"
r = client.post("/api/classify", data={"image": (png_bytes(), "a.png")}, content_type="multipart/form-data")
check("CLIP not set up returns 503 pointing to setup_clip", r.status_code == 503 and "setup_clip" in r.get_json()["error"])
os.environ["CLASSIFIER_BACKEND"] = "auto"
check("auto backend falls back to MobileNet message", "setup_model" in client.get("/api/status").get_json()["message"])

# old database without the model column gets upgraded
import sqlite3 as _sq  # noqa: E402

old_db = os.path.join(tmp, "old.db")
c = _sq.connect(old_db)
c.execute("CREATE TABLE predictions (id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT NOT NULL, original_name TEXT NOT NULL, top_label TEXT NOT NULL, top_confidence REAL NOT NULL, results_json TEXT NOT NULL, created_at TEXT NOT NULL)")
c.commit(); c.close()
appmod.DB_PATH = old_db
appmod.init_db()
cols = [r[1] for r in _sq.connect(old_db).execute("PRAGMA table_info(predictions)")]
check("old database upgraded with model column", "model" in cols)

print("\nAll checks passed.")
