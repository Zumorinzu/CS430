"""Tests for the CLIP scoring math and the label-list builder, using fake data (no downloads needed).

Run from the project folder:  python tests/test_clip_logic.py
These do NOT test the real CLIP model or real WordNet; see README for how to try those on your machine.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from build_labels import clean_lemma, select_labels  # noqa: E402
from clip_classifier import score_labels, to_tensor  # noqa: E402


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        sys.exit(1)


# ---- scoring ----
rng = np.random.default_rng(0)
N, D = 50000, 512
embs = rng.normal(size=(N, D)).astype(np.float32)
embs /= np.linalg.norm(embs, axis=1, keepdims=True)
labels = [f"label {i}" for i in range(N)]

target = 31337
query = embs[target] * 3 + rng.normal(scale=0.01, size=D).astype(np.float32)  # unnormalized on purpose
res = score_labels(query, embs, labels, top_k=5)
check("50,000 labels: best match found", res[0]["label"] == "label 31337")
check("returns 5 results", len(res) == 5)
check("results sorted by confidence", all(res[i]["confidence"] >= res[i + 1]["confidence"] for i in range(4)))
check("confidences are valid probabilities", all(0 <= r["confidence"] <= 1 for r in res) and res[0]["confidence"] > 0.9)
check("top_k larger than labels is safe", len(score_labels(embs[0], embs[:3], labels[:3], top_k=5)) == 3)


class Out:  # pretend newer transformers output object
    pooler_output = "feats"


check("to_tensor handles tensor-like, tuple, and object", to_tensor("t") == "t" and to_tensor(("a", "b")) == "a" and to_tensor(Out()) == "feats")


# ---- label cleaning / selection with fake WordNet-like synsets ----
class Syn:
    def __init__(self, names, hypers=()):
        self.names, self.hypers = names, list(hypers)

    def lemma_names(self):
        return self.names

    def hypernyms(self):
        return self.hypers


check("clean_lemma skips genus entries", clean_lemma("genus_Canis") is None)
check("clean_lemma skips Latin binomials", clean_lemma("Canis_familiaris") is None)
check("clean_lemma skips names with digits", clean_lemma("catch_22") is None)
check("clean_lemma turns underscores into spaces", clean_lemma("golden_retriever") == "golden retriever")

fish = Syn(["fish"])
instrument = Syn(["musical_instrument"])
dog = Syn(["dog", "domestic_dog", "Canis_familiaris"])
bass_fish = Syn(["bass"], [fish])
bass_inst = Syn(["bass", "bass_guitar"], [instrument])
taxon = Syn(["genus_Canis"])
out = select_labels([dog, bass_fish, bass_inst, taxon, fish, instrument], limit=50, synonyms=True)

check("main names come before synonyms", out.index("dog") < out.index("domestic dog"))
default = select_labels([dog, bass_fish, bass_inst, taxon, fish, instrument], limit=50)
check("default keeps ONE label per concept (no synonyms)", "domestic dog" not in default and "bass guitar" not in default)
check("name_score picks the most common name", select_labels([dog], name_score=lambda n: {"domestic dog": 5}.get(n, 1)) == ["domestic dog"])
earlobe, ear_lobe = Syn(["earlobe"]), Syn(["ear_lobe"])
check("spelling variants collapse to the first", select_labels([earlobe, ear_lobe]) == ["earlobe"])
check("taxon-only synset dropped", not any("Canis" in x for x in out))
check("ambiguous word gets a hint", "bass (fish)" in out and "bass (musical instrument)" in out)
check("no duplicates", len(out) == len({x.lower() for x in out}))
check("limit is respected", len(select_labels([dog, bass_fish, bass_inst, fish, instrument], limit=3)) == 3)

# ---- merging overlapping labels ----
from merge_labels import apply_merge, merge_similar  # noqa: E402

rng2 = np.random.default_rng(1)
base = rng2.normal(size=(40, 64)).astype(np.float32)
rows, names = [], []
for c in range(40):  # 40 concepts, each written 3 ways (near-identical embeddings)
    for v in range(3):
        vec = base[c] + rng2.normal(scale=0.02, size=64).astype(np.float32)
        rows.append(vec / np.linalg.norm(vec))
        names.append(f"concept{c}" + ("" if v == 0 else f" variant{v}"))
rows = np.array(rows, dtype=np.float32)
kept, groups = apply_merge(names, rows, threshold=0.95, block=7)[0], apply_merge(names, rows, threshold=0.95, block=7)[2]
check("120 labels of 40 concepts merge to 40", len(kept) == 40)
check("the first (most important) name survives", all(" variant" not in k for k in kept))
check("merged-away names are recorded", groups["concept5"] == ["concept5 variant1", "concept5 variant2"])
k_small, _ = merge_similar(rows, threshold=0.95, block=7)
k_big, _ = merge_similar(rows, threshold=0.95, block=512)
check("result does not depend on block size", k_small == k_big)
k_none, _ = merge_similar(rows, threshold=0.9999, block=512)
check("very strict threshold merges nothing", len(k_none) == 120)

# ---- caching in setup_clip ----
import json as _json  # noqa: E402
import tempfile  # noqa: E402

import setup_clip  # noqa: E402

td = tempfile.mkdtemp()
for attr, name in [("CAND_EMB_PATH", "ce.npy"), ("CACHE_META_PATH", "cm.json"), ("MERGES_PATH", "mg.json"), ("EMB_PATH", "e.npy"), ("LABELS_PATH", "l.json")]:
    setattr(setup_clip, attr, os.path.join(td, name))
calls = []


def fake_encode(labels):
    calls.append(len(labels))
    return rows[: len(labels)].astype(np.float16)


out1 = setup_clip.process(names, 0.95, encode_fn=fake_encode)
out2 = setup_clip.process(names, -1.0, encode_fn=fake_encode)  # -1 merges everything
check("first run encodes, second run reuses the cache", calls == [120])
check("new threshold changes the result without re-encoding", len(out2) == 1 and len(out1) == 40)
check("saved label file matches saved embeddings", len(_json.load(open(setup_clip.LABELS_PATH))) == np.load(setup_clip.EMB_PATH).shape[0])
setup_clip.process(names, 0.95, reencode=True, encode_fn=fake_encode)
check("--reencode forces re-encoding", calls == [120, 120])
setup_clip.process(names[:60], 0.95, encode_fn=fake_encode)
check("different label list invalidates the cache", calls == [120, 120, 60])

# ---- backend description ----
from clip_classifier import describe_backend  # noqa: E402

os.environ["CLASSIFIER_BACKEND"] = "mobilenet"
check("describe_backend explains a forced MobileNet", "forced" in describe_backend() and "MobileNet" in describe_backend())
os.environ["CLASSIFIER_BACKEND"] = "auto"
check("describe_backend says to run setup when CLIP files missing", "setup_clip" in describe_backend() or "CLIP (found" in describe_backend())

print("\nAll checks passed.")
