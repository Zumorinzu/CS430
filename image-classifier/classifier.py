"""Image classification using an open-source pretrained model (MobileNetV2, ImageNet).

Runs locally with ONNX Runtime: no API key, no internet needed after setup.
Run `python setup_model.py` once to download the model and label files.
"""
import os
import numpy as np
from PIL import Image, ImageOps

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "mobilenetv2-12.onnx")
LABELS_PATH = os.path.join(BASE_DIR, "models", "imagenet_classes.txt")

# Standard ImageNet preprocessing values
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ModelNotReady(Exception):
    """Raised when the model or label file has not been downloaded yet."""


class ImageClassifier:
    def __init__(self, model_path=MODEL_PATH, labels_path=LABELS_PATH):
        if not os.path.exists(model_path) or not os.path.exists(labels_path):
            raise ModelNotReady(
                "Model files not found. Run `python setup_model.py` once to download them."
            )
        import onnxruntime as ort  # imported here so the app can start without it

        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        with open(labels_path, encoding="utf-8") as f:
            self.labels = [line.strip() for line in f if line.strip()]
        self.name = "MobileNetV2 (ImageNet)"
        self.num_labels = len(self.labels)

    @staticmethod
    def preprocess(image):
        """Resize to 256, center-crop 224, normalize, return NCHW float32."""
        image = ImageOps.exif_transpose(image).convert("RGB")
        w, h = image.size
        scale = 256 / min(w, h)
        image = image.resize((max(224, round(w * scale)), max(224, round(h * scale))), Image.BILINEAR)
        w, h = image.size
        left, top = (w - 224) // 2, (h - 224) // 2
        image = image.crop((left, top, left + 224, top + 224))
        arr = np.asarray(image, dtype=np.float32) / 255.0
        arr = (arr - MEAN) / STD
        return np.transpose(arr, (2, 0, 1))[np.newaxis, ...].astype(np.float32)

    def predict(self, image, top_k=5):
        """Return a list of {label, confidence} dicts, best first."""
        logits = self.session.run(None, {self.input_name: self.preprocess(image)})[0][0]
        exp = np.exp(logits - np.max(logits))
        probs = exp / exp.sum()
        best = np.argsort(probs)[::-1][:top_k]
        return [{"label": self.labels[i], "confidence": float(probs[i])} for i in best]
