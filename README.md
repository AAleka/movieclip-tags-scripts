# Evaluation and statistics scripts

These scripts implement the evaluation protocol of the paper *Vision, Audio, and Speech
for Multi-Label Movie-Clip Tagging: A Controlled Study of Fusion Operators and Loss
Calibration*, so that the same protocol can be applied to new models on the released
corpus (https://doi.org/10.5281/zenodo.24019788). Model training and feature extraction
are not included.

| File | Content |
|---|---|
| `protocol.py` | Validation threshold rule, micro/macro-F1, mAP, capped P/R/F1@k, threshold-sensitivity columns |
| `stats_analysis.py` | Per-model summaries, fold-level Wilcoxon tests with Holm correction within comparison families, paired bootstrap over test films, optional two-way ANOVA blocked by fold, decision-level comparison with a reference model |
| `make_split.py` | Builds the film-disjoint test set and the ten film-grouped folds; with the default seed it reproduces the released split |
| `examples/paper_families.json` | The comparison families of the paper |
| `examples/paper_anova_factors.json` | The fusion operator x loss design of the paper's ANOVA |

Requirements: Python 3.9+, `numpy`, `pandas`, `scipy`, `scikit-learn`, and `statsmodels`
for the ANOVA.

## Protocol

1. Train each model on the ten folds of the released split (fold *k* is the validation
   set of run *k*, the other folds its training set), with several seeds.
2. For every run, tune the per-tag thresholds on the validation fold with
   `protocol.tune_thresholds` and score the fixed test set.
3. Store the outputs of every run as

   ```
   <pred-dir>/<model>/seed<s>/fold_<k>/test_probs.npz       arrays sids, probs, true
   <pred-dir>/<model>/seed<s>/fold_<k>/best_thresholds.npy  per-tag thresholds
   ```

   `sids` are the test clip ids (same order for every run); `probs` and `true` are
   clips x tags arrays whose columns follow the tag list passed with `--tags`.
4. Write the comparisons as families in a JSON file, `{"family": [["model_a",
   "model_b"], ...]}`, and run

   ```
   python stats_analysis.py --pred-dir predictions --tags tags.txt \
       --clip-to-film clip_to_film.csv --families families.json --out numbers.json
   ```

Macro-F1 and mAP are averaged over the tags with at least one positive in the test set,
without the `No label` class (`--ignore-tag`). Fold-level tests compare seed-averaged
per-fold scores; the bootstrap resamples whole test films and compares each model's
mean micro-F1 over all its runs. The paper calls a difference significant only if both
the Holm-adjusted fold-level test and the Holm-adjusted film-level bootstrap on
micro-F1 give p < 0.05; the console output marks these pairs with `*`.

The paper's analysis corresponds to

```
python stats_analysis.py --pred-dir predictions --tags tags.txt \
    --clip-to-film clip_to_film.csv --families examples/paper_families.json \
    --pooled fusion_vs_frame,baselines_vs_frame \
    --anova examples/paper_anova_factors.json --reference frame
```

with the paper's model names (`frame`, `mm_add_pw10`, ...) as directory names.

## License

MIT; see `LICENSE`.
