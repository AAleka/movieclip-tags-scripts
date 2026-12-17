"""
make_split.py — build the film-disjoint test set and CV folds once.

Condensed Movies clips come in groups of up to ~11 scenes per film, so a split
by clip puts scenes of the same film on both sides. This script groups clips
by film (IMDb id from the Condensed Movies metadata) and writes one fixed
partition that every training script reads via --split-file:

  * test  — whole films, ~test_fraction of the clips
  * folds — the remaining films in n_folds groups; fold k is the validation
            split of CV fold k, the other folds are its training split

Films are assigned by a seeded random search that keeps each part's tag
prevalence close to the corpus (L1 distance) and the part sizes on target;
test films are drawn per film-size band, so the test set keeps the corpus mix
of films with one or two scenes and films with ten. Only labels are used; no
model output is involved.

Usage:
    python make_split.py --annotations annotations.txt --clip-to-film clip_to_film.csv
"""

import argparse
import csv
import hashlib
import json
import os
import urllib.request
from collections import Counter, defaultdict

import numpy as np

CM_CLIPS_URL = "https://raw.githubusercontent.com/m-bain/CondensedMovies/master/data/metadata/clips.csv"


def load_annotations(path):
    s2t = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if ":" not in line:
                continue
            sid, tags = line.split(":", 1)
            s2t[sid.strip()] = [t.strip() for t in tags.split(",") if t.strip()]
    return s2t


def load_film_map(clip_to_film, cm_clips_csv, s2t):
    """Return {clip id: imdb id}, writing clip_to_film (tracked) on first use."""
    if not os.path.exists(clip_to_film):
        if not os.path.exists(cm_clips_csv):
            print(f"Downloading Condensed Movies metadata -> {cm_clips_csv}")
            os.makedirs(os.path.dirname(cm_clips_csv) or ".", exist_ok=True)
            urllib.request.urlretrieve(CM_CLIPS_URL, cm_clips_csv)
        meta = {}
        with open(cm_clips_csv, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                meta[r["videoid"]] = r
        missing = [sid for sid in s2t if sid not in meta]
        if missing:
            raise SystemExit(f"{len(missing)} clips missing from CM metadata, e.g. {missing[:5]}")
        os.makedirs(os.path.dirname(clip_to_film) or ".", exist_ok=True)
        with open(clip_to_film, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["videoid", "imdbid", "title", "year", "clip_idx", "clip_tot"])
            for sid in sorted(s2t):
                r = meta[sid]
                w.writerow([sid, r["imdbid"], r["title"], r["year"], r["clip_idx"], r["clip_tot"]])
        print(f"Wrote {clip_to_film}")

    film_of = {}
    with open(clip_to_film, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            film_of[r["videoid"]] = r["imdbid"]
    missing = [sid for sid in s2t if sid not in film_of]
    if missing:
        raise SystemExit(f"{len(missing)} clips missing from {clip_to_film}, e.g. {missing[:5]}")
    return film_of


def prevalence(Y, rows):
    return Y[rows].mean(axis=0) if len(rows) else np.zeros(Y.shape[1])


# films are drawn per size band so the test set keeps the corpus mix of
# single-scene films and films with many scenes
SIZE_BANDS = ((1, 2), (3, 5), (6, 8), (9, 100))


def pick_test(films, film_rows, Y, n_target, rng, trials):
    """Choose whole films summing to ~n_target clips with corpus-like tag prevalence."""
    p_all = Y.mean(axis=0)
    frac = n_target / len(Y)
    bands = [[i for i in range(len(films)) if lo <= len(film_rows[i]) <= hi] for lo, hi in SIZE_BANDS]
    best = None
    for _ in range(trials):
        chosen, n = [], 0
        for band in bands:
            band_target = frac * sum(len(film_rows[i]) for i in band)
            m = 0
            for i in rng.permutation(band):
                size = len(film_rows[i])
                # add a film only if it moves the band's count closer to its target
                if abs(m + size - band_target) < abs(m - band_target):
                    chosen.append(int(i))
                    m += size
            n += m
        rows = [r for i in chosen for r in film_rows[i]]
        score = np.abs(prevalence(Y, rows) - p_all).sum() + abs(n - n_target) / n_target
        if best is None or score < best[0]:
            best = (score, sorted(chosen))
    return best


def assign_folds(film_idx, film_rows, Y, n_folds, rng, trials):
    """Split films into n_folds groups with balanced sizes and tag prevalence."""
    all_rows = [r for i in film_idx for r in film_rows[i]]
    p_tv = prevalence(Y, all_rows)
    best = None
    for _ in range(trials):
        order = rng.permutation(film_idx)
        folds = [[] for _ in range(n_folds)]
        sizes = np.zeros(n_folds, dtype=int)
        # largest films first (random order among equal sizes), each to the smallest fold
        order = sorted(order, key=lambda i: -len(film_rows[i]))
        for i in order:
            k = int(np.argmin(sizes + rng.random(n_folds) * 0.5))
            folds[k].append(i)
            sizes[k] += len(film_rows[i])
        prev = np.mean([np.abs(prevalence(Y, [r for i in f for r in film_rows[i]]) - p_tv).sum()
                        for f in folds])
        score = prev + (sizes.max() - sizes.min()) / sizes.mean()
        if best is None or score < best[0]:
            best = (score, [sorted(f) for f in folds])
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", default="./data/annotations.txt")
    ap.add_argument("--clip-to-film", default="./splits/clip_to_film.csv")
    ap.add_argument("--cm-clips-csv", default="./data/cm_clips.csv",
                    help="Condensed Movies metadata (downloaded if missing)")
    ap.add_argument("--out", default="./splits/film_split_v1.json")
    ap.add_argument("--test-fraction", type=float, default=0.15)
    ap.add_argument("--n-folds", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-trials", type=int, default=20000)
    ap.add_argument("--fold-trials", type=int, default=2000)
    args = ap.parse_args()

    s2t = load_annotations(args.annotations)
    film_of = load_film_map(args.clip_to_film, args.cm_clips_csv, s2t)

    clips = sorted(s2t)
    tags = sorted({t for v in s2t.values() for t in v})
    t_idx = {t: j for j, t in enumerate(tags)}
    Y = np.zeros((len(clips), len(tags)))
    for r, sid in enumerate(clips):
        for t in s2t[sid]:
            Y[r, t_idx[t]] = 1

    by_film = defaultdict(list)
    for r, sid in enumerate(clips):
        by_film[film_of[sid]].append(r)
    films = sorted(by_film)
    film_rows = [by_film[f] for f in films]

    rng = np.random.default_rng(args.seed)
    n_target = round(len(clips) * args.test_fraction)
    test_score, test_films = pick_test(films, film_rows, Y, n_target, rng, args.test_trials)
    rest = [i for i in range(len(films)) if i not in set(test_films)]
    fold_score, fold_films = assign_folds(rest, film_rows, Y, args.n_folds, rng, args.fold_trials)

    test_ids = sorted(clips[r] for i in test_films for r in film_rows[i])
    fold_ids = [sorted(clips[r] for i in f for r in film_rows[i]) for f in fold_films]

    # ---- invariants ----
    test_f = {film_of[s] for s in test_ids}
    fold_f = [{film_of[s] for s in f} for f in fold_ids]
    assert all(not (test_f & ff) for ff in fold_f), "film shared between test and a fold"
    assert all(not (fold_f[a] & fold_f[b]) for a in range(len(fold_f)) for b in range(a + 1, len(fold_f))), \
        "film shared between two folds"
    every = test_ids + [s for f in fold_ids for s in f]
    assert sorted(every) == clips and len(every) == len(set(every)), "clips lost or duplicated"

    body = {
        "version": 1,
        "grouping": "film (Condensed Movies imdbid)",
        "seed": args.seed,
        "test_fraction": args.test_fraction,
        "n_folds": args.n_folds,
        "test": test_ids,
        "folds": fold_ids,
    }
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    body["sha256"] = digest
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(body, f, indent=1)

    # ---- report ----
    def tag_cover(ids):
        rows = [clips.index(s) for s in ids]
        return int((Y[rows].sum(axis=0) > 0).sum())

    used = int((Y.sum(axis=0) > 0).sum())
    stats = {
        "sha256": digest,
        "n_clips": len(clips),
        "n_films": len(films),
        "clips_per_film_hist": dict(sorted(Counter(len(r) for r in film_rows).items())),
        "test": {"clips": len(test_ids), "films": len(test_f), "tags_with_positives": tag_cover(test_ids),
                 "prevalence_L1": float(test_score - abs(len(test_ids) - n_target) / n_target)},
        "folds": [{"clips": len(f), "films": len(ff), "tags_with_positives": tag_cover(f)}
                  for f, ff in zip(fold_ids, fold_f)],
        "tags_used_in_corpus": used,
        "search": {"test_trials": args.test_trials, "fold_trials": args.fold_trials,
                   "test_score": float(test_score), "fold_score": float(fold_score)},
    }
    stats_path = args.out.replace(".json", "_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=1)

    print(f"Clips {len(clips)} | films {len(films)}")
    print(f"Test: {len(test_ids)} clips from {len(test_f)} films "
          f"({len(test_ids) / len(clips):.1%}); tags with test positives: "
          f"{stats['test']['tags_with_positives']}/{used}")
    for k, s in enumerate(stats["folds"]):
        print(f"  fold {k}: {s['clips']:4d} clips, {s['films']:3d} films, tags {s['tags_with_positives']}")
    print(f"Wrote {args.out} (sha256 {digest[:12]}) and {stats_path}")


if __name__ == "__main__":
    main()
