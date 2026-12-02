"""Run this from the project folder if the app is not using the model you expect:  python check_setup.py"""
import importlib
import json
import os

from clip_classifier import BASE_DIR, EMB_PATH, LABELS_PATH, MODELS_DIR, describe_backend

print("Project folder:", BASE_DIR)
print("CLASSIFIER_BACKEND environment variable:", os.environ.get("CLASSIFIER_BACKEND", "(not set)"))

print("\nFiles in models/:")
if os.path.isdir(MODELS_DIR):
    for name in sorted(os.listdir(MODELS_DIR)):
        print(f"  {name}  ({os.path.getsize(os.path.join(MODELS_DIR, name)):,} bytes)")
else:
    print("  (folder missing)")
print("  CLIP labels file present:    ", os.path.exists(LABELS_PATH))
print("  CLIP embeddings file present:", os.path.exists(EMB_PATH))
if os.path.exists(LABELS_PATH):
    with open(LABELS_PATH, encoding="utf-8") as f:
        labels = json.load(f)
    print(f"  CLIP label count: {len(labels):,}   sample: {labels[:3]} ... {labels[-3:]}")

print("\nPackages:")
for pkg in ("flask", "PIL", "numpy", "onnxruntime", "torch", "transformers", "nltk"):
    try:
        importlib.import_module(pkg)
        print(f"  {pkg}: ok")
    except ImportError:
        print(f"  {pkg}: MISSING")

print("\nThe app will use:", describe_backend())
print("\nIf this says CLIP but the page still shows the old 1,000-category text, an old copy of the app is still")
print("running (press Ctrl+C in its terminal, or close it) or you are starting app.py from a different folder.")
