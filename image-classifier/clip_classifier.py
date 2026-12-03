"""Zero-shot image classification with CLIP (open-source model from OpenAI, MIT license).

CLIP puts images and text in the same "meaning space". To classify, we compare the image's embedding with
the embedding of every label ("a photo of a {label}.") and pick the closest ones. Because labels are just
text, the label list can be 50,000+ long without retraining anything.

Label embeddings are computed once by `python setup_clip.py` and cached in models/.
"""
import json
import os

import numpy as np
from PIL import ImageOps

from classifier import ModelNotReady

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
EMB_PATH = os.path.join(MODELS_DIR, "clip_label_embeddings.npy")
LABELS_PATH = os.path.join(MODELS_DIR, "clip_labels.json")
CLIP_MODEL_NAME = os.environ.get("CLIP_MODEL_NAME", "openai/clip-vit-base-patch32")
LOGIT_SCALE = 100.0  # CLIP's learned temperature


def clip_assets_present():
    return os.path.exists(EMB_PATH) and os.path.exists(LABELS_PATH)


def describe_backend():
    """One line saying which model the app will use and why (shown at startup and by check_setup.py)."""
    backend = os.environ.get("CLASSIFIER_BACKEND", "auto").lower()
    if backend == "clip":
        return "CLIP (forced by CLASSIFIER_BACKEND=clip)"
    if backend not in ("auto", ""):
        return f"MobileNetV2, 1,000 categories (forced by CLASSIFIER_BACKEND={backend})"
    if clip_assets_present():
        return "CLIP (found the label files made by setup_clip.py)"
    return "MobileNetV2, 1,000 categories (CLIP label files not found in models/ - run setup_clip.py)"


def score_labels(image_emb, text_embs, labels, top_k=5, scale=LOGIT_SCALE):
    """Return the top_k labels for one image embedding.

    image_emb: (D,) vector. text_embs: (N, D) unit-length label vectors. Confidence is a softmax over ALL
    N labels, so with 50,000 labels even a good match gets a modest percentage.
    """
    image_emb = np.asarray(image_emb, dtype=np.float32)
    image_emb = image_emb / (np.linalg.norm(image_emb) + 1e-12)
    logits = scale * (text_embs @ image_emb)
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    k = min(top_k, len(labels))
    best = np.argpartition(-probs, k - 1)[:k]
    best = best[np.argsort(-probs[best])]
    return [{"label": labels[i], "confidence": float(probs[i])} for i in best]


def to_tensor(output):
    """Different `transformers` versions return a tensor or an output object; handle both."""
    if hasattr(output, "pooler_output"):
        return output.pooler_output
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


class ClipClassifier:
    def __init__(self):
        if not clip_assets_present():
            raise ModelNotReady(
                "CLIP label files not found. Run `python setup_clip.py` once to build them "
                "(or set CLASSIFIER_BACKEND=mobilenet to use the small model)."
            )
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
        except ImportError:
            raise ModelNotReady(
                "CLIP needs extra packages. Run `pip install -r requirements-clip.txt`."
            )
        try:
            self.model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).eval()
            self.processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
        except OSError as e:
            raise ModelNotReady(f"Could not load the CLIP model '{CLIP_MODEL_NAME}': {e}")
        self.torch = torch
        with open(LABELS_PATH, encoding="utf-8") as f:
            self.labels = json.load(f)
        self.text_embs = np.load(EMB_PATH).astype(np.float32)
        if self.text_embs.shape[1] != self.model.config.projection_dim:
            raise ModelNotReady(
                f"The saved label embeddings were made with a different CLIP model than '{CLIP_MODEL_NAME}'. "
                "Re-run `python setup_clip.py` with the same CLIP_MODEL_NAME you use to start the app."
            )
        if len(self.labels) != len(self.text_embs):
            raise ModelNotReady("CLIP label list and embeddings do not match. Re-run `python setup_clip.py`.")
        self.name = f"CLIP ({CLIP_MODEL_NAME.split('/')[-1]})"
        self.num_labels = len(self.labels)

    def predict(self, image, top_k=5):
        image = ImageOps.exif_transpose(image).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt")
        with self.torch.no_grad():
            feats = to_tensor(self.model.get_image_features(**inputs))
        return score_labels(feats[0].cpu().numpy(), self.text_embs, self.labels, top_k)
