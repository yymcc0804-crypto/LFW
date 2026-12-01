"""Generate an exhaustive, deterministically ordered face verification protocol per split."""
from itertools import combinations

import numpy as np


def verification_pairs(clean_rows, masked_rows):
    """Use clean references and probes at the requested condition, excluding self pairs."""
    clean = {row["pair_id"]: row for row in clean_rows}
    probes = {row["pair_id"]: row for row in masked_rows}
    keys = sorted(clean.keys() & probes.keys())
    references, queries = np.triu_indices(len(keys), 1)
    identity = np.array([clean[key]["identity"] for key in keys])
    labels = identity[references] == identity[queries]
    if not labels.any() or labels.all():
        raise ValueError("Pair protocol needs positive and negative samples")
    return keys, references, queries, labels

