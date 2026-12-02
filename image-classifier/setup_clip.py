"""One-time setup for the CLIP backend.

1. Builds the label list (default 50,000 WordNet object names)  -> models/clip_labels.json
2. Downloads the open-source CLIP model (~600 MB, cached by Hugging Face)
3. Encodes every label as "a photo of a {label}."                 -> models/clip_label_embeddings.npy

Usage:  python setup_clip.py [number_of_labels]
Step 3 takes a few minutes on a laptop CPU; it only has to run once.
"""
import os
import sys
import time

import numpy as np

import build_labels
from clip_classifier import CLIP_MODEL_NAME, EMB_PATH, to_tensor

BATCH = 256


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 50000
    labels = build_labels.build(limit)

    try:
        import torch
        from transformers import AutoTokenizer, CLIPModel
    except ImportError:
        sys.exit("Missing packages. Run: pip install -r requirements-clip.txt")

    print(f"Loading {CLIP_MODEL_NAME} (first run downloads ~600 MB)...")
    model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).eval()
    tokenizer = AutoTokenizer.from_pretrained(CLIP_MODEL_NAME)

    prompts = [f"a photo of a {label}." for label in labels]
    chunks, start = [], time.time()
    with torch.no_grad():
        for i in range(0, len(prompts), BATCH):
            batch = tokenizer(prompts[i:i + BATCH], padding=True, truncation=True, max_length=77, return_tensors="pt")
            feats = to_tensor(model.get_text_features(**batch))
            feats = feats / feats.norm(dim=-1, keepdim=True)
            chunks.append(feats.cpu().numpy().astype(np.float16))
            done = min(i + BATCH, len(prompts))
            if (i // BATCH) % 10 == 0 or done == len(prompts):
                print(f"  encoded {done:,}/{len(prompts):,} labels ({time.time() - start:.0f}s)")

    os.makedirs(os.path.dirname(EMB_PATH), exist_ok=True)
    np.save(EMB_PATH, np.concatenate(chunks))
    print(f"\nSaved {EMB_PATH}\nDone. Start the app with: python app.py")


if __name__ == "__main__":
    main()
