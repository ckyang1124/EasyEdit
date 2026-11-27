"""Measures how well acoustic similarity predicts Intra-Loc entanglement.

For every edit instance, the reliability (edited) clip and its Intra-Loc probe
clip are embedded with the LALM's own audio encoder (embed_audio.py). Their
raw cosine similarity (no centring) is the predictor; the paper's entangled
flag (0/1) is the outcome.

AUC = P(similarity of a random entangled probe > similarity of a random
non-entangled probe), ties counted as 1/2.
  * AUC ~ 0.5: entanglement is unrelated to acoustic similarity
    (category-level association).
  * AUC > 0.5: more similar probes are entangled more often
    (acoustic similarity).

The pooled "ALL" AUC is stratified by attribute: entangled and non-entangled
probes are only compared within the same attribute, because similarity levels
differ between attributes.

Usage:
  python analyze_entanglement_vs_acoustic.py
"""

import numpy as np
import pandas as pd
from scipy import stats

PAIR_TABLE = "outputs/pair_table.csv"
EMB_DIR = "outputs/emb"
OUT_PATH = "outputs/auc_summary.csv"
ATTRS = ("Animal", "Emotion", "Language")
MODELS = ("DeSTA2.5", "Qwen2-Audio", "AF3")
METHODS = ("LMT", "PCT")
NUM_RESAMPLES = 2000
MIN_PER_CLASS = 10  # Fewer entangled (or non-entangled) probes: unreliable.
SEED = 0


def load_unit_vectors(model: str) -> dict[str, np.ndarray]:
    """Loads one model's clip embeddings, L2-normalised (no centring).

    Args:
      model: Model name, matching outputs/emb/<model>.npz.

    Returns:
      A dict mapping wav path to unit-norm embedding.
    """
    data = np.load(f"{EMB_DIR}/{model}.npz")
    emb = data["emb"] / np.linalg.norm(data["emb"], axis=1, keepdims=True)
    return dict(zip(data["paths"], emb))


def add_similarity(table: pd.DataFrame) -> pd.DataFrame:
    """Adds the reliability-clip vs Intra-Loc-clip cosine similarity column."""
    table = table.copy()
    table["cos_sim"] = np.nan
    for model in MODELS:
        vec = load_unit_vectors(model)
        sel = table.model == model
        sub = table[sel]
        table.loc[sel, "cos_sim"] = [
            float(vec[e] @ vec[p])
            for e, p in zip(sub.edit_path, sub.probe_path)
        ]
    return table


def mann_whitney_counts(score: np.ndarray, label: np.ndarray) -> tuple:
    """Returns (U, n_pos * n_neg) so that AUC = U / (n_pos * n_neg)."""
    pos, neg = score[label], score[~label]
    if pos.size == 0 or neg.size == 0:
        return 0.0, 0
    ranks = stats.rankdata(np.concatenate([pos, neg]))  # Ties get mid-ranks.
    u_stat = ranks[:pos.size].sum() - pos.size * (pos.size + 1) / 2
    return u_stat, pos.size * neg.size


def stratified_auc(
    score: np.ndarray, label: np.ndarray, strata: np.ndarray
) -> float:
    """AUC that only compares positives and negatives within the same stratum.

    Args:
      score: Predictor values.
      label: Boolean outcome.
      strata: Stratum id per sample (attribute name).

    Returns:
      The pooled AUC, or NaN if no stratum has both classes.
    """
    u_total, pairs_total = 0.0, 0
    for stratum in np.unique(strata):
        mask = strata == stratum
        u_stat, pairs = mann_whitney_counts(score[mask], label[mask])
        u_total += u_stat
        pairs_total += pairs
    return u_total / pairs_total if pairs_total else np.nan


def summarize_cell(sub: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Computes AUC, bootstrap 95% CI and permutation p-value for one cell.

    Args:
      sub: Probe rows of one (model, method), one attribute or all pooled.
      rng: Random generator.

    Returns:
      A dict of statistics.
    """
    score = sub.cos_sim.to_numpy()
    label = sub.entangled.to_numpy(dtype=bool)
    strata = sub.attr.to_numpy()
    n_pos = int(label.sum())
    n_neg = int((~label).sum())
    out = {
        "n": len(sub), "n_entangled": n_pos,
        "ent_rate": 100 * label.mean(),
        "auc": stratified_auc(score, label, strata),
        "reliable": min(n_pos, n_neg) >= MIN_PER_CLASS,
    }
    if np.isnan(out["auc"]):
        out.update({"ci_low": np.nan, "ci_high": np.nan, "p": np.nan})
        return out

    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    boot = []
    for _ in range(NUM_RESAMPLES):
        # Resample probes within each attribute so strata sizes are fixed.
        idx = np.concatenate([rng.choice(g, g.size) for g in groups])
        boot.append(stratified_auc(score[idx], label[idx], strata[idx]))
    out["ci_low"], out["ci_high"] = np.nanpercentile(boot, [2.5, 97.5])

    null = []
    for _ in range(NUM_RESAMPLES):
        # Shuffle labels within each attribute (keeps per-attr base rates).
        perm = label.copy()
        for g in groups:
            perm[g] = rng.permutation(perm[g])
        null.append(stratified_auc(score, perm, strata))
    null_dev = np.abs(np.asarray(null) - 0.5)
    out["p"] = (np.sum(null_dev >= abs(out["auc"] - 0.5)) + 1) / (
        NUM_RESAMPLES + 1
    )
    return out


def main() -> None:
    rng = np.random.default_rng(SEED)
    table = pd.read_csv(PAIR_TABLE)
    table = add_similarity(table[table.method.isin(METHODS)])
    rows = []
    for model in MODELS:
        for method in METHODS:
            cell = table[(table.model == model) & (table.method == method)]
            for attr in (*ATTRS, "ALL"):
                sub = cell if attr == "ALL" else cell[cell.attr == attr]
                row = {"model": model, "method": method, "attr": attr}
                row.update(summarize_cell(sub, rng))
                rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_PATH, index=False)
    pd.set_option("display.width", 200)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
