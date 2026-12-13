# Five-hospital aggregate records

[Browse the two benchmark tables](tables.md) · [Read the paper](../../paper/main.pdf) · [Verifier](../../tools/transfer.py)

The release covers 39 configurations × 5 seeds × 4 external hospitals. All 780 evaluations contribute to three views of the same predictions. The public records contain aggregates. They exclude identifiers, window-level predictions, EEG, private manifests and model weights.

## Inputs and estimates

| File | Rows | Contents |
|:--|--:|:--|
| [models.csv](models.csv) | 39 | Model key, label, family and [citation key](../../paper/references.bib) |
| [training_protocol.csv](training_protocol.csv) | 195 | One checked schedule per run, origin, mixed precision flag and training retry count |
| [xiehe_epochs.csv](xiehe_epochs.csv) | 5,850 | Configuration, seed, epoch, best 19-grid cutoff, true and false positives, F1, AUROC and AP |
| [training_overlap.csv](training_overlap.csv) | 195 | Distinct Chifeng matches in downstream training through the selected epoch |
| [external.csv](external.csv) | 2,340 | View, configuration, seed and hospital, with operating point, source and hospital metrics and confusion counts |
| [all_seeds.csv](all_seeds.csv) | 585 | Configuration × view × four sites and their equal-weight mean, with sample SD across seeds |

## Selection and metrics

The positive class is the supplied binary window label. All configurations use seeds 0, 1, 2, 3 and 42, with 30 training epochs each. Each epoch draws 19,355 negatives and 645 positives in 156 batches of 128 and one of 32. The base learning rate is 0.0005, weight decay 0.01 and the focal loss uses alpha 0.85 and gamma 2. Model-specific adapters and auxiliary losses differ. Keys beginning with `probe_` denote frozen encoders with trainable linear readouts.

We checked the training budget and validation metrics of all 5,850 epochs against the original run records. The histories comprise 193 existing runs and two reruns of fine-tuned REVE Base. REVE training used mixed precision. For seeds 0 and 2, nonfinite forward passes were recomputed on the same batch in FP32 after restoring the random and running states. This occurred in 3,783 and 2,833 of 4,710 batches, respectively. The other three REVE runs completed without this intervention. See [execution details](../../paper/adapters.tex).

1. Select the highest validation AP within each run. A tie selects the later epoch. AP means average precision in `ap`, `xiehe_ap` and `auprc`.
2. Use that epoch's F1-maximizing threshold from 0.05 to 0.95 in steps of 0.05. Ties select the smaller cutoff. Predict positive for scores strictly above it. Keep the same checkpoint and cutoff across all sites.
3. Xiehe validation has 3,471 positives and 162,608 negatives. Subtract TP and FP from those totals to recover FN and TN. F1 is 2TP / (2TP + FP + FN). Precision is zero if there are no positive predictions. AUROC and AP use continuous scores.
4. For `macro4`, first average site metrics equally within each seed, then report the mean and sample SD across seeds. The files store fractions, with explicit exceptions for counts, ranks and false positives per 1,000 negatives. Tables report percentages.

## Analyses

| File | Rows | Calculation |
|:--|--:|:--|
| [distributions.csv](distributions.csv) | 702 | Five seed values, range, quartiles, mean and sample SD for all 39 configurations, six columns of scores (Xiehe, four external hospitals, equal-site mean) and three metrics. A featured configuration leads its family by source or four-site F1 |
| [operating_points.csv](operating_points.csv) | 4 | All-positive reference F1, numbers of configurations above reference F1 and AP, low recall count and number of runs predicting every window positive |
| [ranking.csv](ranking.csv) | 75 | Xiehe-to-site Spearman correlations, median scores, pair reversals and range of correlations over seeds, by metric and family |
| [robustness.csv](robustness.csv) | 39 | Site and seed SDs, thresholds, pooled F1, leave-one-site-out means and ranks |
| [decisions.csv](decisions.csv) | 156 | Observed F1, F1 at 1% prevalence holding measured recall and false-positive rate fixed, precision, recall and false positives per 1,000 negatives |
| [adaptation.csv](adaptation.csv) | 126 | Fine-tuned minus frozen by seed, site and metric. REVE uses different normalization and is excluded from matched contrasts |
| [selection_sensitivity.csv](selection_sensitivity.csv) | 195 | Change in validation AP from extending the search beyond epoch 20 and F1 cost of selecting by AP. The F1-only diagnostic uses the earliest tied maximum |
| [model_choice.csv](model_choice.csv) | 20 | Within each family choose by mean Xiehe F1 over four seeds, then use the fifth seed for external evaluation. Uniform and hindsight values use that same fifth seed |
| [directories.csv](directories.csv) | 4 | Directory counts, positive concentration and bootstrap draws redrawn for lack of positives |
| [recording_sensitivity.csv](recording_sensitivity.csv) | 210 | F1 and three paired differences, with bootstrap quantiles and single-directory deletion extrema |
| [recording_ranks.csv](recording_ranks.csv) | 195 | F1 rank quantiles and top-one and top-five frequencies in the same resamples |

Use descending midranks for ties. Pair reversals exclude pairs tied on either side. The five rotations for model selection share recordings and training runs. The hindsight comparison uses external outcomes and is unavailable when selecting a model.

## Hospital audit

| View | Xi’an | Qilu | Tiantan | Chifeng | Total |
|:--|--:|--:|--:|--:|--:|
| full | 219,711 (504) | 106,983 (4,946) | 325,755 (4,283) | 46,053 (440) | 698,502 (10,173) |
| unique | 219,521 (504) | 106,983 (4,946) | 325,755 (4,283) | 45,827 (351) | 698,086 (10,084) |
| record | 219,521 (504) | 106,983 (4,946) | 325,755 (4,283) | 45,793 (336) | 698,052 (10,069) |

Parentheses give positive windows. The main analysis uses `record`. SHA-256 covered the first 19 channels of each unscaled input in stored order, cropped or zero-padded to 2,000 samples as float32. Direct byte comparisons confirmed 226 Chifeng matches to the Xiehe training manifest. No exact matches were found between external hospitals or against Xiehe validation. The `unique` view omits the matches and retains the first copy of each Xi’an signal. The `record` view additionally excludes the remaining 34 windows from the affected Chifeng recording directory. It includes no patient-level exclusion guarantee. Neither view refits the models or changes the input statistics used during inference.

The sampling check counts distinct matches through each downstream checkpoint. `sampled_external_positives` uses Chifeng labels. `reconstructed` uses the original seeded sampler and training manifest. This audit cannot determine exposure during pretraining.

## Recording resampling

[The resampling script](../../tools/recording_sensitivity.py) takes authorized private counts as one NumPy file per site (`xian.npy`, `qilu.npy`, `tiantan.npy`, `chifeng.npy`). Each array is indexed by recording directory, configuration in roster order, seed in the order above, then TP, FP, FN. Counts follow the primary exclusions. The script checks label alignment and equality with public confusion totals.

We use NumPy's default generator with seed 2027. Within each hospital, draw as many directories as observed, with replacement. Apply the same multiplicities across all models and seeds, sum counts and compute F1 per seed. Five Chifeng draws had zero positives and were redrawn. For 10,000 valid draws, report linear 2.5% and 97.5% quantiles and split tied positions equally at a rank boundary. For each deletion, remove one complete directory and keep the hospital weights fixed. These are conditional sensitivity analyses. Directories may include correlated samples and cannot establish patient independence.

The three paired differences use DenseNet-121 minus EfficientNetV2-S, DenseNet-121 minus ResNet-50, and fine-tuned CBraMod minus fine-tuned BrainPro. We chose the contrasts after observing the rankings. They quantify sensitivity to the recording sample for those comparisons. The intervals have no adjustment for multiple comparisons.

## Scope of verification

[Reproduction commands](../../README.md#verify-or-rebuild) rebuild the model comparisons, diagnostics and vector plots. The two main tables and the boxplots use the same five seeds, checkpoints and exclusion rules. For boxplots the quartiles correspond to ordered observations two and four, the median is observation three and the whiskers cover all five runs. Recomputing AUROC and AP from individual predictions, finding the optimal threshold from scratch or rerunning the bootstrap requires private inputs.
