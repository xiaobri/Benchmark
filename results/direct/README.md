# Direct training and frozen transfer

[Paper](../../paper/main.pdf) · [Replication guide](../../DIRECT.md) · [Data sheet](../../DATASHEET.md)

See [all 39 original hospital configurations](../transfer/tables.md) for panel C of both main tables, and [the matched hospital refits](../../FOLLOWUP.md) for panel B. All files here contain aggregates. Each public fit has a dataset, model, seed and held-out fold. The primary seeds are 0, 1, 2, 3 and 42. Each model uses the same folds and timing offsets. No sample IDs, linkage keys, individual predictions or fitted parameters are included.

| File | Rows | What it records |
|---|---:|---|
| [fits.csv](fits.csv) | 240 | Training, validation and test window counts, test participants, chosen update and cutoff, test confusion counts, F1, AP and AUROC |
| [selection.csv](selection.csv) | 960 | Four validation checks per fit, AP, AUROC, cutoff and selection indicator |
| [offsets.csv](offsets.csv) | 960 | Test AUROC for each paired draw with joint and independent shifts |
| [public.csv](public.csv) | 36 | Four models, four pairwise contrasts and the family contrast for each public cohort |
| [checks.csv](checks.csv) | 16 | Score displacement and equal-participant AUROC on people with both classes |
| [ranks.csv](ranks.csv) | 90 | Exploratory excess rank displacement, estimates by seed, sign counts and the public delete-one range |
| [components.csv](components.csv) | 400 | Four paired CHB-MIT draws per fit comparing joint shifts with three group shifts |
| [component_effects.csv](component_effects.csv) | 9 | CHB-MIT results for shifts preserving the reference constraints |
| [sites.csv](sites.csv) | 100 | Each of 20 frozen vEpiSet-47 classifiers on each of five fixed panels, with eligible and sampled window counts |
| [external.csv](external.csv) | 54 | Frozen transfer contrasts by hospital and the equal-weight four-site mean |

## Reading the estimates

- **Cohort keys** are `vepi84` for the public 84-person split, `kural`, `chb` and `vepi` for the 47-person screened cohort. Only the last needs an authorized membership list. The two vEpiSet experiments overlap. The five hospitals have individual keys. The `external4` estimate excludes Xiehe.
- **Units** are percentages for test F1, AP and AUROC, percentage points for their differences and percentile points for rank displacements. In `selection.csv` validation AP and AUROC are fractions. Thresholds are probabilities. AP denotes average precision.
- **Columns** named `intact`, `joint` and `separate` give original, shared-shift and independently shifted performance. In `component_effects.csv`, `separate` shifts the three connected components independently. The `change` column is separate minus joint. The suffix `_sd` is the sample SD across training seeds. The `_lo` and `_hi` columns are paired 2.5% and 97.5% bootstrap quantiles.
- **Contrasts** use CNN minus EEG encoder. The prefixes `eff` and `dense` select EfficientNetV2-S and DenseNet-121. The suffixes `cb` and `bp` select CBraMod and BrainPro. The family row compares the two equally weighted means. A negative change indicates a smaller CNN advantage or a larger deficit. Reversals count seeds where the joint gap was strictly positive and the separate gap strictly negative. Only contrast rows have a ranking interpretation.
- **Resampling** uses 10,000 paired draws of participants within each public test fold or recording directories within each hospital. These intervals condition on the sampled data, training splits, checkpoints and offsets. Hospital predictions use all retained positives and 2,048 sampled negatives per site. F1 at the natural hospital prevalence cannot be read from this sample.
- **Rank displacement** uses midranks within each test fold and checkpoint. For each condition we compare every prediction's percentile rank with its original rank and take the mean absolute movement. Separate minus joint is the additional movement. A positive family contrast indicates greater movement for CNNs. Delete-one bounds recompute ranks after dropping one test participant and measure sensitivity to individual observations. The bounds are descriptive. Hospital deletion checks were omitted from this diagnostic.

Run `python tools/direct_report.py` from the repository root to verify the aggregate comparisons. Run `python tools/verify_pdf.py` to check the typeset results and embedded figure fonts. Recomputing bootstrap samples requires local predictions. The public launcher generates them from the public inputs.
