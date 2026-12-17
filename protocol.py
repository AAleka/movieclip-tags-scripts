"""
protocol.py — metrics and decision thresholds of the evaluation protocol.

All functions take NumPy arrays:
    true   (clips x tags)  binary ground truth
    probs  (clips x tags)  predicted probabilities
    thr    (tags,)         per-tag decision thresholds
    cols   list of tag indices that enter macro-F1 and mAP (the real tags with at
           least one positive in the test set; the "No label" class is excluded)
"""

import numpy as np
from sklearn.metrics import average_precision_score


# ---------------------------------------------------------------------------
# Decision thresholds (tuned on validation outputs, never on the test set)
# ---------------------------------------------------------------------------

def tune_thresholds(val_true, val_probs, min_support=5, min_precision=0.6, min_threshold=0.3, alpha=0.7):
    """Per-tag decision threshold from validation outputs.

    For each tag: the point of a 30-step grid over [0.1, 0.8] with the highest F1
    among those with precision >= min_precision (first such maximum); 0.5 when no
    point qualifies; then floored at min_threshold and shrunk towards 0.5
    (t <- alpha * 0.5 + (1 - alpha) * t). Tags with fewer than min_support
    validation positives keep 0.5. With the defaults every threshold lies in
    [0.44, 0.59].
    """
    y = np.asarray(val_true) == 1
    grid = np.linspace(0.1, 0.8, 30)
    pred = np.asarray(val_probs)[None, :, :] > grid[:, None, None]          # grid x clips x tags
    tp = (pred & y[None]).sum(axis=1).astype(np.float64)
    n_pred = pred.sum(axis=1).astype(np.float64)
    support = y.sum(axis=0).astype(np.float64)
    precision = np.divide(tp, n_pred, out=np.zeros_like(tp), where=n_pred > 0)
    denom = n_pred + support                                                 # 2tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    f1 = np.where(precision >= min_precision, f1, 0.0)
    best_t = np.where(f1.max(axis=0) > 0, grid[f1.argmax(axis=0)], 0.5)
    best_t = np.maximum(best_t, min_threshold)
    best_t = alpha * 0.5 + (1 - alpha) * best_t
    return np.where(support < min_support, 0.5, best_t)


# ---------------------------------------------------------------------------
# Thresholded metrics
# ---------------------------------------------------------------------------

def micro(true, pred):
    """Micro-averaged precision, recall and F1 over all clips and tags."""
    tp = (pred * true).sum()
    fp = (pred * (1 - true)).sum()
    fn = ((1 - pred) * true).sum()
    p = tp / max(tp + fp, 1e-12)
    r = tp / max(tp + fn, 1e-12)
    return p, r, 2 * tp / max(2 * tp + fp + fn, 1e-12)


def macro_f1(true, pred, cols):
    tp = (pred * true)[:, cols].sum(0)
    fp = (pred * (1 - true))[:, cols].sum(0)
    fn = ((1 - pred) * true)[:, cols].sum(0)
    return float(np.mean(2 * tp / np.maximum(2 * tp + fp + fn, 1e-12)))


def mean_ap(true, probs, cols):
    return float(np.mean([average_precision_score(true[:, j], probs[:, j]) for j in cols]))


# ---------------------------------------------------------------------------
# Rank-based metrics (no thresholds)
# ---------------------------------------------------------------------------

def at_k(probs, true, k, capped=True, averaging="sample"):
    """(P@k, R@k, F1@k) for the top-k tags of every clip.

    P@k = |S_i(k) & T_i| / min(k, |T_i|) with capped=True (the paper's choice, since
    clips carry few tags), or / k with capped=False; R@k = |S_i(k) & T_i| / |T_i|.
    averaging="sample" averages per-clip values; "micro" pools hits over clips.
    """
    n = probs.shape[0]
    order = np.argsort(-probs, axis=1)[:, :k]
    hits = np.take_along_axis(true, order, axis=1).sum(axis=1)
    n_true = true.sum(axis=1)

    if averaging == "micro":
        denom_p = np.minimum(k, n_true).sum() if capped else k * n
        p = hits.sum() / max(denom_p, 1e-9)
        r = hits.sum() / max(n_true.sum(), 1e-9)
        return p, r, 2 * p * r / max(p + r, 1e-9)

    denom_p = np.minimum(k, n_true) if capped else np.full(n, float(k))
    p_i = hits / np.maximum(denom_p, 1e-9)
    r_i = hits / np.maximum(n_true, 1e-9)
    f_i = np.where(p_i + r_i > 0, 2 * p_i * r_i / np.maximum(p_i + r_i, 1e-9), 0.0)
    return p_i.mean(), r_i.mean(), f_i.mean()


# ---------------------------------------------------------------------------
# All metrics of one checkpoint
# ---------------------------------------------------------------------------

KS = (3, 5, 10)


def checkpoint_metrics(true, probs, thr, cols, ks=KS):
    """Every metric reported per checkpoint, including the threshold-sensitivity columns."""
    pred = (probs > thr).astype(float)
    p, r, f = micro(true, pred)
    out = {"micro_p": p, "micro_r": r, "micro_f1": f,
           "macro_f1": macro_f1(true, pred, cols), "map": mean_ap(true, probs, cols)}
    for k in ks:
        pk, rk, fk = at_k(probs, true, k, capped=True, averaging="sample")
        out.update({f"p@{k}": pk, f"r@{k}": rk, f"f1@{k}": fk})
    tuned = np.abs(thr - 0.5) > 1e-9
    pred05 = (probs > 0.5).astype(float)
    out["n_tuned_tags"] = int(tuned.sum())
    out["share_pos_from_tuned"] = float(pred[:, tuned].sum() / max(pred.sum(), 1))
    out["share_tp_from_tuned"] = float((pred * true)[:, tuned].sum() / max((pred * true).sum(), 1))
    out["micro_f1_thr05"] = micro(true, pred05)[2]
    out["macro_f1_thr05"] = macro_f1(true, pred05, cols)
    return out
