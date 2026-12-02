"""Build a list of ~50,000 concrete-object labels from WordNet (open-source English lexical database).

Used by setup_clip.py. Needs `pip install nltk` and downloads WordNet data the first time.

How the list is chosen
- Start from everything under WordNet's "physical_entity" (things you can photograph).
- Remove people (we don't want an app guessing what a person is).
- Drop scientific-name entries such as "genus Canis" or "Canis familiaris".
- Rank concepts by how often their words appear in WordNet's tagged text, so common things come first.
- Use each concept's main name first, then its synonyms, until the limit is reached.
- If the same word means different things (e.g. "bass"), add a hint: "bass (percussion instrument)".
"""
import json
import os
import re
import sys
from collections import Counter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LABELS_PATH = os.path.join(BASE_DIR, "models", "clip_labels.json")

TAXON_PREFIXES = (
    "genus_", "family_", "order_", "class_", "phylum_", "division_", "kingdom_",
    "subfamily_", "suborder_", "subclass_", "superfamily_", "tribe_", "subgenus_",
)
BINOMIAL = re.compile(r"^[A-Z][a-z]+_[a-z]+(_[a-z]+)?$")  # e.g. Canis_familiaris


def clean_lemma(name):
    """Turn a WordNet lemma name into display text, or None if it should be skipped."""
    if name.startswith(TAXON_PREFIXES) or BINOMIAL.match(name):
        return None
    if any(ch.isdigit() for ch in name):
        return None
    text = name.replace("_", " ").strip()
    return text if len(text) >= 2 else None


def _clean_names(synset):
    seen, out = set(), []
    for ln in synset.lemma_names():
        text = clean_lemma(ln)
        if text and text.lower() not in seen:
            seen.add(text.lower())
            out.append(text)
    return out


def select_labels(synsets, limit=50000):
    """Pick up to `limit` labels from an ordered list of synsets (most important first).

    Works with any objects that have .lemma_names() and .hypernyms(), which makes it easy to test.
    """
    primary, secondary = [], []
    for syn in synsets:
        names = _clean_names(syn)
        if not names:
            continue
        hint = None
        for hyper in syn.hypernyms():
            hyper_names = _clean_names(hyper)
            if hyper_names:
                hint = hyper_names[0]
                break
        primary.append((names[0], hint))
        secondary.extend((n, hint) for n in names[1:])

    ordered = primary + secondary
    counts = Counter(text.lower() for text, _ in ordered)

    labels, used = [], set()
    for text, hint in ordered:
        label = f"{text} ({hint})" if counts[text.lower()] > 1 and hint else text
        key = label.lower()
        if key in used:
            continue
        used.add(key)
        labels.append(label)
        if len(labels) >= limit:
            break
    return labels


def build(limit=50000):
    try:
        import nltk
        from nltk.corpus import wordnet as wn
    except ImportError:
        sys.exit("This step needs NLTK. Run: pip install -r requirements-clip.txt")

    nltk.download("wordnet", quiet=True)
    try:
        wn.ensure_loaded()
    except LookupError:
        sys.exit("Could not load WordNet data. Check your internet connection and try again.")

    def descendants(root):
        return set(root.closure(lambda s: s.hyponyms()))

    person = wn.synset("person.n.01")
    exclude = descendants(person) | {person}
    candidates = [s for s in descendants(wn.synset("physical_entity.n.01")) if s not in exclude]
    print(f"WordNet concepts under physical_entity (without people): {len(candidates):,}")

    def importance(syn):
        return (-sum(lem.count() for lem in syn.lemmas()), syn.name())

    candidates.sort(key=importance)
    labels = select_labels(candidates, limit)

    os.makedirs(os.path.dirname(LABELS_PATH), exist_ok=True)
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False)
    print(f"Saved {len(labels):,} labels to {LABELS_PATH}")
    if len(labels) < limit:
        print(f"Note: only {len(labels):,} usable labels were available (asked for {limit:,}).")
    return labels


if __name__ == "__main__":
    build(int(sys.argv[1]) if len(sys.argv) > 1 else 50000)
