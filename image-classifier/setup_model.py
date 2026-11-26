"""Download the open-source MobileNetV2 ONNX model and ImageNet class labels (one-time setup)."""
import os
import sys
import urllib.request

BASE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(BASE, "models")

FILES = {
    "mobilenetv2-12.onnx": [
        "https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx",
        "https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx",
    ],
    "imagenet_classes.txt": [
        "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt",
    ],
}


def download(name, urls):
    dest = os.path.join(MODELS, name)
    if os.path.exists(dest) and os.path.getsize(dest) > 10_000:
        print(f"{name}: already present")
        return True
    for url in urls:
        try:
            print(f"{name}: downloading from {url}")
            urllib.request.urlretrieve(url, dest)
            # a real model is megabytes; a tiny file is usually an error page or LFS pointer
            if os.path.getsize(dest) < 10_000 and name.endswith(".onnx"):
                print("  file too small, trying next source")
                continue
            print(f"  saved ({os.path.getsize(dest):,} bytes)")
            return True
        except Exception as e:  # noqa: BLE001
            print(f"  failed: {e}")
    return False


if __name__ == "__main__":
    os.makedirs(MODELS, exist_ok=True)
    ok = all([download(n, u) for n, u in FILES.items()])
    if not ok:
        print("\nCould not download everything. See README 'Manual model download'.")
        sys.exit(1)
    print("\nDone. Start the app with: python app.py")
