"""One-time setup for the CLIP backend.

1. Builds candidate labels from WordNet (one per concept)         -> models/clip_candidates.json
2. Downloads the open-source CLIP model (~600 MB, cached by Hugging Face)
3. Encodes every candidate as "a photo of a {label}."              -> models/clip_candidate_embeddings.npy (cached)
4. Merges labels CLIP cannot tell apart (e.g. "ear lobe" into "ear") -> models/clip_labels.json + clip_label_embeddings.npy

Usage:
  python setup_clip.py                    # default: up to 50000 candidates, merge threshold 0.90
  python setup_clip.py --threshold 0.85   # more merging = fewer, broader categories (re-run takes seconds)
  python setup_clip.py --threshold 0.95   # less merging = more, finer categories
  python setup_clip.py 20000              # only the 20,000 most common candidates

Step 3 takes a few minutes the first time. It is cached, so changing --threshold afterwards is fast.
Look at models/clip_merges.json to see what was merged into what.
"""
import argparse
import hashlib
import json
import os
import random
import time

import numpy as np

import build_labels
from clip_classifier import CLIP_MODEL_NAME, EMB_PATH, LABELS_PATH, MODELS_DIR, to_tensor
from merge_labels import apply_merge

TEMPLATE = "a photo of a {}."
CAND_EMB_PATH = os.path.join(MODELS_DIR, "clip_candidate_embeddings.npy")
CACHE_META_PATH = os.path.join(MODELS_DIR, "clip_cache_meta.json")
MERGES_PATH = os.path.join(MODELS_DIR, "clip_merges.json")
BATCH = 256


def encode_labels(labels):
    """Encode labels with CLIP's text encoder. Returns unit-length float16 vectors, shape (N, D)."""
    try:
        import torch
        from transformers import AutoTokenizer, CLIPModel
    except ImportError:
        raise SystemExit("Missing packages. Run: pip install -r requirements-clip.txt")

    print(f"Loading {CLIP_MODEL_NAME} (first run downloads ~600 MB)...")
    model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).eval()
    tokenizer = AutoTokenizer.from_pretrained(CLIP_MODEL_NAME)

    prompts = [TEMPLATE.format(label) for label in labels]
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
    return np.concatenate(chunks)


def _signature(labels):
    return hashlib.md5(json.dumps(labels, ensure_ascii=False).encode("utf-8")).hexdigest()


def get_candidate_embeddings(labels, reencode=False, encode_fn=encode_labels):
    """Load cached candidate embeddings if they match these labels and this CLIP model, else encode."""
    meta = {"model": CLIP_MODEL_NAME, "template": TEMPLATE, "labels": _signature(labels)}
    if not reencode and os.path.exists(CAND_EMB_PATH) and os.path.exists(CACHE_META_PATH):
        try:
            with open(CACHE_META_PATH, encoding="utf-8") as f:
                cached = json.load(f)
            embs = np.load(CAND_EMB_PATH)
            if cached == meta and len(embs) == len(labels):
                print("Using cached label encodings (skip the slow step).")
                return embs
        except (OSError, ValueError):
            pass
    embs = encode_fn(labels)
    os.makedirs(os.path.dirname(CAND_EMB_PATH), exist_ok=True)
    np.save(CAND_EMB_PATH, embs)
    with open(CACHE_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f)
    return embs


def process(labels, threshold=0.90, reencode=False, encode_fn=encode_labels):
    """Encode (or load cached), merge overlapping labels, and save the files the app uses."""
    embs = get_candidate_embeddings(labels, reencode, encode_fn).astype(np.float32)
    kept_labels, kept_embs, groups = apply_merge(labels, embs, threshold)

    os.makedirs(os.path.dirname(EMB_PATH), exist_ok=True)
    np.save(EMB_PATH, kept_embs.astype(np.float16))
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(kept_labels, f, ensure_ascii=False)
    with open(MERGES_PATH, "w", encoding="utf-8") as f:
        json.dump(groups, f, ensure_ascii=False, indent=1)

    print(f"\nMerged {len(labels):,} candidates into {len(kept_labels):,} categories (threshold {threshold}).")
    if groups:
        biggest = sorted(groups.items(), key=lambda kv: -len(kv[1]))[:8]
        sample = random.Random(0).sample(sorted(groups.items()), min(8, len(groups)))
        print("\nLargest merges (check these are not too aggressive):")
        for kept, dropped in biggest:
            print(f"  {kept}  <-  {', '.join(dropped[:6])}{' ...' if len(dropped) > 6 else ''}")
        print("\nRandom merges:")
        for kept, dropped in sample:
            print(f"  {kept}  <-  {', '.join(dropped[:6])}{' ...' if len(dropped) > 6 else ''}")
    return kept_labels


def main():
    parser = argparse.ArgumentParser(description="Build the CLIP label set for the Image Classifier.")
    parser.add_argument("limit", nargs="?", type=int, default=50000, help="max candidate labels (default 50000)")
    parser.add_argument("--threshold", type=float, default=0.90,
                        help="merge labels at least this similar, 0-1 (default 0.90; lower = more merging)")
    parser.add_argument("--reencode", action="store_true", help="ignore the cache and re-encode all labels")
    args = parser.parse_args()

    labels = build_labels.build(args.limit)
    process(labels, args.threshold, args.reencode)
    print("\nDone. Restart the app with: python app.py")
    print("To merge more or less, re-run with --threshold (this reuses the cached encodings, so it is quick).")


if __name__ == "__main__":
    main()
