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
out = select_labels([dog, bass_fish, bass_inst, taxon, fish, instrument], limit=50)

check("main names come before synonyms", out.index("dog") < out.index("domestic dog"))
check("taxon-only synset dropped", not any("Canis" in x for x in out))
check("ambiguous word gets a hint", "bass (fish)" in out and "bass (musical instrument)" in out)
check("no duplicates", len(out) == len({x.lower() for x in out}))
check("limit is respected", len(select_labels([dog, bass_fish, bass_inst, fish, instrument], limit=3)) == 3)

# ---- backend description ----
from clip_classifier import describe_backend  # noqa: E402

os.environ["CLASSIFIER_BACKEND"] = "mobilenet"
check("describe_backend explains a forced MobileNet", "forced" in describe_backend() and "MobileNet" in describe_backend())
os.environ["CLASSIFIER_BACKEND"] = "auto"
check("describe_backend says to run setup when CLIP files missing", "setup_clip" in describe_backend() or "CLIP (found" in describe_backend())

print("\nAll checks passed.")
