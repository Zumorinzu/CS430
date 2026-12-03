"""Merge labels that CLIP cannot tell apart (synonyms and near-duplicates such as "ear lobe" / "earlobe").

Labels are processed from most to least important. A label is kept unless its text embedding is at least
`threshold` similar (cosine) to a label that was already kept; then it is merged into that one. So the most
common word of each group survives, e.g. "ear" absorbs "ear lobe", "outer ear", ...

Why this raises confidence: the percentages are a softmax over all labels, so near-identical labels split
the probability between them. Fewer overlapping labels means the right answer gets the whole share.
"""
import numpy as np


def merge_similar(embs, threshold=0.90, block=512):
    """Return (kept_indices, merged_into).

    embs: (N, D) unit-length vectors, rows ordered by importance (best first).
    merged_into: {dropped_index: kept_index}.
    """
    embs = np.asarray(embs, dtype=np.float32)
    n, d = embs.shape
    kept_mat = np.empty((n, d), dtype=np.float32)
    kept_idx = []
    merged_into = {}

    for start in range(0, n, block):
        chunk = embs[start:start + block]
        m = len(chunk)
        k = len(kept_idx)
        if k:
            sims = chunk @ kept_mat[:k].T  # similarity to labels kept in earlier blocks
            best = sims.argmax(axis=1)
            best_val = sims[np.arange(m), best]
        local = chunk @ chunk.T  # similarity within this block
        survivors = []  # positions inside this block that were kept
        for i in range(m):
            if k and best_val[i] >= threshold:
                merged_into[start + i] = kept_idx[best[i]]
                continue
            if survivors:
                s = local[i, survivors]
                j = int(s.argmax())
                if s[j] >= threshold:
                    merged_into[start + i] = start + survivors[j]
                    continue
            survivors.append(i)
        for i in survivors:
            kept_mat[len(kept_idx)] = chunk[i]
            kept_idx.append(start + i)
    return kept_idx, merged_into


def apply_merge(labels, embs, threshold=0.90, block=512):
    """Return (kept_labels, kept_embs, groups) where groups = {kept_label: [merged-away labels]}."""
    embs = np.asarray(embs, dtype=np.float32)
    keep, merged_into = merge_similar(embs, threshold, block)
    groups = {}
    for dropped, kept in merged_into.items():
        groups.setdefault(labels[kept], []).append(labels[dropped])
    return [labels[i] for i in keep], embs[keep], groups
