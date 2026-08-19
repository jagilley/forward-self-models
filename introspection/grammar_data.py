"""Random Hierarchy Model data generation.

The controlled substrate of the paper is the Random Hierarchy Model of Cagnetta
et al. (2024), a synthetic generative grammar producing sequences of length s^L
through L levels of composition. Each feature at a level has m rules, each
expanding it into an s-tuple of features one level down; a sequence is generated
by sampling a root feature and expanding recursively.

Its virtue for this experiment is that every token's latent ancestry is known
exactly, which supplies the ground-truth WORLD report target and lets the
residual's structure be checked against the true data-generating process.
"""

import numpy as np


def generate_rules_distinct(v, s, L, m, seed=0):
    """Sample composition rules with m DISTINCT s-tuples per feature.

    Returns a list of L arrays of shape (v, m, s): `rules[l][f, r, :]` is the
    s-tuple produced by rule r of feature f at level l. Level 0 is the top of the
    hierarchy, level L-1 the bottom (level-1 features -> leaf tokens).

    The m rules of each feature are sampled without replacement from the v^s
    possible s-tuples, so a feature never holds a repeated rule. This is the
    canonical RHM construction and it is what makes tuple-space occupancy
    m / v^(s-1) a controlled quantity.
    """
    rng = np.random.default_rng(seed)
    rules = []
    for _ in range(L):
        layer = np.empty((v, m, s), dtype=np.int64)
        for f in range(v):
            codes = rng.choice(v ** s, size=m, replace=False)  # m distinct tuples
            for i in range(s):
                layer[f, :, i] = (codes // (v ** i)) % v
        rules.append(layer)
    return rules


def generate_with_traces(rules, n_sequences, seed):
    """Leaf sequences plus the true latent feature and rule choice at every node.

    Returns `(leaves, level_features, level_rules)` where
      leaves            (n_seq, s^L) the generated token sequences
      level_features[l] (n_seq, s^l)  parent features at level l; [L] = the leaves
      level_rules[l]    (n_seq, s^l)  which of the m synonymous rules was chosen

    `level_features` is what makes the ground-truth WORLD target and the residual
    hierarchy-eta2 diagnostic possible; `level_rules` is what separates "which
    latent feature" from "which synonymous surface rule expressed it".
    """
    rng = np.random.default_rng(seed)
    L = len(rules)
    v, m, s = rules[0].shape
    level_features, level_rules = [], []
    current = rng.integers(0, v, size=(n_sequences, 1))
    for ell in range(L):
        level_features.append(current.copy())
        n_nodes = current.shape[1]
        rc = rng.integers(0, m, size=(n_sequences, n_nodes))
        level_rules.append(rc.copy())
        nxt = np.empty((n_sequences, n_nodes * s), dtype=np.int64)
        for j in range(n_nodes):
            nxt[:, j * s:(j + 1) * s] = rules[ell][current[:, j], rc[:, j]]
        current = nxt
    level_features.append(current.copy())
    return current, level_features, level_rules
