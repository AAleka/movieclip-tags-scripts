"""
stats_analysis.py — metrics, fold-level tests and film-level bootstrap of the protocol.

Input: the test-set outputs of every checkpoint (one model trained on one fold with
one seed), in

    <pred-dir>/<model>/seed<s>/fold_<k>/test_probs.npz      sids, probs, true
    <pred-dir>/<model>/seed<s>/fold_<k>/best_thresholds.npy per-tag thresholds,
                                                           tuned on fold k's validation
                                                           clips (protocol.tune_thresholds)

`sids` are the clip ids (the same test clips, in the same order, for every
checkpoint), `probs` and `true` are clips x tags arrays whose columns follow the
tag list given with --tags.

Output (--out, JSON):
    summary     per model and metric: mean over checkpoints, SD over folds of the
                seed-averaged scores, mean within-fold SD over seeds
    per_fold    seed-averaged per-fold scores (the paired unit of the tests)
    wilcoxon    per comparison family and metric: two-sided Wilcoxon signed-rank test
                (zsplit) on the seed-averaged per-fold scores, Holm-adjusted within
                the family
    bootstrap   paired bootstrap over test films (all clips of a film are resampled
                together, B replicates); each model's statistic is its mean micro-F1
                over all its checkpoints; Holm within each family, and over the pooled
                pairs given with --pooled
    anova       optional two-way ANOVA blocked by fold (--anova)
    decisions   optional decision-level comparison with a reference model, same fold
                and seed (--reference)

The paper calls a difference significant only if both the Holm-adjusted fold-level
test and the Holm-adjusted film-level bootstrap on micro-F1 give p < 0.05.

Usage:
    python stats_analysis.py --pred-dir predictions --tags tags.txt \
        --clip-to-film clip_to_film.csv --families families.json --out numbers.json
"""

import argparse
import csv
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as sps

from protocol import checkpoint_metrics, micro

TEST_METRICS = ("micro_f1", "macro_f1", "map", "f1@5")


@dataclass
class Ckpt:
    seed: int
    fold: int
    sids: np.ndarray
    probs: np.ndarray
    true: np.ndarray
    thr: np.ndarray


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_predictions(pred_dir):
    """model -> [Ckpt] from <pred_dir>/<model>/seed<s>/fold_<k>/."""
    models = {}
    for model in sorted(os.listdir(pred_dir)):
        mdir = os.path.join(pred_dir, model)
        if not os.path.isdir(mdir):
            continue
        ckpts = []
        for sd in sorted(os.listdir(mdir)):
            m = re.fullmatch(r"seed(\d+)", sd)
            if not m:
                continue
            for fd in sorted(os.listdir(os.path.join(mdir, sd))):
                f = re.fullmatch(r"fold_(\d+)", fd)
                base = os.path.join(mdir, sd, fd)
                if not f or not os.path.exists(os.path.join(base, "test_probs.npz")):
                    continue
                d = np.load(os.path.join(base, "test_probs.npz"), allow_pickle=True)
                ckpts.append(Ckpt(int(m.group(1)), int(f.group(1)), d["sids"].astype(str),
                                  d["probs"].astype(np.float64), d["true"].astype(np.float64),
                                  np.load(os.path.join(base, "best_thresholds.npy"))))
        if ckpts:
            models[model] = ckpts
    if not models:
        raise SystemExit(f"no checkpoints found under {pred_dir}")
    return models


def check_alignment(models):
    ref = next(iter(models.values()))[0]
    for name, ckpts in models.items():
        for c in ckpts:
            if not (np.array_equal(c.sids, ref.sids) and np.array_equal(c.true, ref.true)):
                raise ValueError(f"{name} seed{c.seed} fold{c.fold}: test clips differ from the reference")
    return ref.sids, ref.true


# ---------------------------------------------------------------------------
# Per-checkpoint scores and summaries
# ---------------------------------------------------------------------------

def score_table(models, cols):
    """model -> DataFrame(seed, fold, metric columns)."""
    return {name: pd.DataFrame([{"seed": c.seed, "fold": c.fold,
                                 **checkpoint_metrics(c.true, c.probs, c.thr, cols)} for c in ckpts])
            for name, ckpts in models.items()}


def fold_means(df, metric):
    """Seed-averaged score per fold."""
    return df.groupby("fold")[metric].mean()


def summarize(df, metric):
    fm = fold_means(df, metric)
    seed_sd = df.groupby("fold")[metric].std(ddof=0).mean() if df["seed"].nunique() > 1 else 0.0
    return {"mean": float(df[metric].mean()), "fold_sd": float(fm.std(ddof=0)),
            "seed_sd": float(seed_sd), "n_ckpt": int(len(df)), "n_seeds": int(df["seed"].nunique())}


# ---------------------------------------------------------------------------
# Fold-level tests
# ---------------------------------------------------------------------------

def holm(pvals):
    """Holm step-down adjusted p-values (same order as input).

    An undefined p (NaN, e.g. fewer than 2 folds) still counts in the family size, ranks last
    as if p=1, and stays NaN in the output.
    """
    raw = np.asarray(pvals, dtype=float)
    p = np.where(np.isnan(raw), 1.0, raw)
    order = np.argsort(p, kind="stable")
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    adj[np.isnan(raw)] = np.nan
    return adj


def wilcoxon_family(tables, pairs, metric):
    rows = []
    for a, b in pairs:
        fa, fb = fold_means(tables[a], metric), fold_means(tables[b], metric)
        common = fa.index.intersection(fb.index)
        d = fa[common] - fb[common]
        p = sps.wilcoxon(fa[common], fb[common], zero_method="zsplit").pvalue if len(common) > 1 else float("nan")
        rows.append({"a": a, "b": b, "n": int(len(common)), "mean_diff": float(d.mean()),
                     "wins_a": int((d > 0).sum()), "p": float(p)})
    for r, adj in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = float(adj)
    return rows


def factorial_anova(tables, factors, metric):
    """Two-way ANOVA (factor A x factor B) blocked by fold over all checkpoints.

    `factors` maps model -> {"<A>": level, "<B>": level}, with the same two factor
    names for every model.
    """
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm

    names = list(next(iter(factors.values())))
    if len(names) != 2:
        raise SystemExit("--anova: give exactly two factors per model")
    fa, fb = names
    rows = []
    for model, lv in factors.items():
        if model in tables:
            for _, r in tables[model].iterrows():
                rows.append({"A": str(lv[fa]), "B": str(lv[fb]), "fold": int(r["fold"]), "y": r[metric]})
    data = pd.DataFrame(rows)
    if data.empty or data["A"].nunique() < 2 or data["B"].nunique() < 2:
        return None
    fit = smf.ols("y ~ C(fold) + C(A) * C(B)", data=data).fit()
    if fit.df_resid < 1:
        return None
    aov = anova_lm(fit, typ=2)
    ss_res = aov.loc["Residual", "sum_sq"]
    out = {"n_obs": int(len(data)), "terms": {}}
    for term, key in (("C(A)", fa), ("C(B)", fb), ("C(A):C(B)", f"{fa} x {fb}")):
        ss = aov.loc[term, "sum_sq"]
        out["terms"][key] = {"df": float(aov.loc[term, "df"]), "F": float(aov.loc[term, "F"]),
                             "p": float(aov.loc[term, "PR(>F)"]), "partial_eta2": float(ss / (ss + ss_res))}
    return out


# ---------------------------------------------------------------------------
# Film-level bootstrap
# ---------------------------------------------------------------------------

def film_bootstrap(models, film_of, sids, families, pooled, B, seed):
    """Paired film-cluster bootstrap of each model's checkpoint-mean micro-F1.

    Every family is tested with Holm within the family; the pairs in `pooled` are
    tested together, with Holm over all of them.
    """
    films = np.array([film_of[s] for s in sids])
    uniq = np.unique(films)
    onehot = (films[None, :] == uniq[:, None]).astype(float)          # film x clip

    def per_film(ckpts):
        tp, fp, fn = [], [], []
        for c in ckpts:
            pred = (c.probs > c.thr).astype(float)
            tp.append(onehot @ (pred * c.true).sum(1))
            fp.append(onehot @ (pred * (1 - c.true)).sum(1))
            fn.append(onehot @ ((1 - pred) * c.true).sum(1))
        return np.array(tp).T, np.array(fp).T, np.array(fn).T          # film x ckpt

    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=B).astype(float)  # B x film
    W1 = np.ones((1, len(uniq)))

    def stat(name, w):
        tp, fp, fn = cache[name]
        TP, FP, FN = w @ tp, w @ fp, w @ fn
        return (2 * TP / np.maximum(2 * TP + FP + FN, 1e-12)).mean(axis=1)

    names = sorted({n for p in pooled for n in p} | {n for ps in families.values() for p in ps for n in p})
    cache = {n: per_film(models[n]) for n in names}
    point = {n: float(stat(n, W1)[0]) for n in names}
    boot = {n: stat(n, W) for n in names}

    def compare(prs):
        rows = []
        for a, b in prs:
            d = boot[a] - boot[b]
            p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
            rows.append({"a": a, "b": b, "diff": point[a] - point[b],
                         "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "p": float(p)})
        for r, adj in zip(rows, holm([r["p"] for r in rows])):
            r["p_holm"] = float(adj)
        return rows

    return {"B": B, "n_films": int(len(uniq)), "estimate": point,
            "ci95": {n: [float(np.percentile(boot[n], 2.5)), float(np.percentile(boot[n], 97.5))] for n in names},
            "pooled": compare(pooled), "families": {k: compare(v) for k, v in families.items()}}


# ---------------------------------------------------------------------------
# Decision-level comparison with a reference model
# ---------------------------------------------------------------------------

def decisions_vs(models, name, ref):
    """Mean per checkpoint pair (same seed and fold) of the decisions that change."""
    by = {(c.seed, c.fold): c for c in models[ref]}
    tot = defaultdict(float)
    n = 0
    for c in models[name]:
        r = by.get((c.seed, c.fold))
        if r is None:
            continue
        a = (r.probs > r.thr).astype(bool)
        b = (c.probs > c.thr).astype(bool)
        t = c.true.astype(bool)
        tot["fp_removed"] += (a & ~b & ~t).sum()      # a reference false positive dropped
        tot["fn_recovered"] += (~a & b & t).sum()     # a tag the reference missed
        tot["tp_lost"] += (a & ~b & t).sum()
        tot["fp_added"] += (~a & b & ~t).sum()
        n += 1
    if not n:
        return None
    out = {k: v / n for k, v in tot.items()}
    out["n_pairs"] = n
    return out


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--tags", required=True, help="Text file, one tag per line, in the column order of probs/true")
    ap.add_argument("--ignore-tag", default="No label", help="Tag left out of macro-F1 and mAP")
    ap.add_argument("--clip-to-film", required=True, help="CSV mapping every clip to its film")
    ap.add_argument("--clip-col", default="videoid")
    ap.add_argument("--film-col", default="imdbid")
    ap.add_argument("--families", required=True,
                    help='JSON: {"family": [["model_a", "model_b"], ...], ...}; a is compared with b')
    ap.add_argument("--pooled", default="",
                    help="Comma-separated families whose pairs are also bootstrapped together (Holm over all)")
    ap.add_argument("--anova", default=None, help='JSON: {"model": {"factorA": level, "factorB": level}, ...}')
    ap.add_argument("--reference", default=None, help="Model for the decision-level comparison")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="numbers.json")
    args = ap.parse_args()

    with open(args.tags, encoding="utf-8") as f:
        tags = [t.strip() for t in f if t.strip()]
    models = load_predictions(args.pred_dir)
    sids, true = check_alignment(models)
    if true.shape[1] != len(tags):
        raise SystemExit(f"{len(tags)} tags in {args.tags} but {true.shape[1]} columns in the predictions")
    cols = [j for j in range(len(tags)) if tags[j] != args.ignore_tag and true[:, j].sum() > 0]
    print(f"{len(models)} models | {len(sids)} test clips | {len(cols)} tags with test positives")

    with open(args.families, encoding="utf-8") as f:
        families = {k: [tuple(p) for p in v] for k, v in json.load(f).items()}
    unknown = {n for ps in families.values() for p in ps for n in p} - set(models)
    if unknown:
        raise SystemExit(f"--families names models without predictions: {sorted(unknown)}")

    tables = score_table(models, cols)
    metric_names = [c for c in next(iter(tables.values())).columns if c not in ("seed", "fold")]
    summary = {n: {m: summarize(df, m) for m in metric_names} for n, df in tables.items()}
    per_fold = {n: {m: fold_means(df, m).round(6).to_dict() for m in ("micro_f1", "macro_f1", "map")}
                for n, df in tables.items()}
    wilcoxon = {name: {m: wilcoxon_family(tables, pairs, m) for m in TEST_METRICS}
                for name, pairs in families.items()}

    with open(args.clip_to_film, encoding="utf-8") as f:
        film_of = {r[args.clip_col]: r[args.film_col] for r in csv.DictReader(f)}
    pooled = sorted({p for k in args.pooled.split(",") if k for p in families[k]})
    boot = film_bootstrap(models, film_of, sids, families, pooled, args.bootstrap, args.seed)

    anova = None
    if args.anova:
        with open(args.anova, encoding="utf-8") as f:
            factors = json.load(f)
        anova = {m: factorial_anova(tables, factors, m) for m in ("micro_f1", "macro_f1", "map")}

    numbers = {
        "n_test_clips": int(len(sids)),
        "n_test_films": int(len({film_of[s] for s in sids})),
        "n_eval_tags": len(cols),
        "summary": summary,
        "per_fold": per_fold,
        "wilcoxon": wilcoxon,
        "bootstrap": boot,
        "anova": anova,
        "decisions": ({n: decisions_vs(models, n, args.reference) for n in models if n != args.reference}
                      if args.reference else None),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(numbers, f, indent=1, default=float)

    print(f"\n{'model':28s} {'micro-F1':>15s} {'macro-F1':>9s} {'mAP':>7s} {'F1@5':>7s}")
    for n in sorted(summary, key=lambda n: -summary[n]["micro_f1"]["mean"]):
        s = summary[n]
        print(f"{n:28s} {s['micro_f1']['mean']:.4f}+-{s['micro_f1']['fold_sd']:.4f} "
              f"{s['macro_f1']['mean']:9.4f} {s['map']['mean']:7.4f} {s['f1@5']['mean']:7.4f}")
    bfam = boot["families"]
    for name, tests in wilcoxon.items():
        print(f"\n[{name}] micro-F1: fold-level Wilcoxon and film-level bootstrap, Holm within family")
        for r, rb in zip(tests["micro_f1"], bfam[name]):
            sig = "*" if r["p_holm"] < 0.05 and rb["p_holm"] < 0.05 else " "
            print(f" {sig} {r['a']:24s} vs {r['b']:24s} diff {r['mean_diff']:+.4f} wins {r['wins_a']}/{r['n']} "
                  f"p_folds {r['p_holm']:.4f} p_films {rb['p_holm']:.4f}")
    print(f"\n* significant under both analyses. Wrote {args.out}")


if __name__ == "__main__":
    main()
