# Full hospital comparison, audit and controlled refits

[All 39 configurations](tables.md) · [Read the paper](../../paper/main.pdf) · [Verifier](../../tools/transfer.py)

[Tables 1C and 3C](../../paper/main.pdf#page=3) include all 195 original runs. The [matched refits](../../FOLLOWUP.md) appear in panels B and the [public tasks](../direct/README.md) in panels A. The original runs used different input adapters and storage precision correlated with the training label. They are excluded from the timing estimates. The historical diagnostics below refer to the [earlier release](https://github.com/xiaobri/Benchmark/blob/73adacaa2d8b5ec2da86d90fce1ee0c5cfda286f/paper/main.pdf).

The historical release covers 39 configurations × 5 seeds × 4 external hospitals. All 780 evaluations contribute to three views of the same predictions. The public records contain aggregates. They exclude identifiers, window-level predictions, EEG, private manifests and model weights.

## Inputs and estimates

| File | Rows | Contents |
|:--|--:|:--|
| [models.csv](models.csv) | 39 | Model key, label, family and [citation key](../../paper/references.bib) |
| [training_protocol.csv](training_protocol.csv) | 195 | One checked schedule per run, origin, mixed precision flag and training retry count |
| [xiehe_epochs.csv](xiehe_epochs.csv) | 5,850 | Configuration, seed, epoch, best 19-grid cutoff, true and false positives, F1, AUROC and AP |
| [training_overlap.csv](training_overlap.csv) | 195 | Distinct Chifeng matches in downstream training through the selected epoch |
| [external.csv](external.csv) | 2,340 | View, configuration, seed and hospital, with operating point, source and hospital metrics and confusion counts |
| [all_seeds.csv](all_seeds.csv) | 585 | Configuration × view × four sites and their equal-weight mean, with sample SD across seeds |

The [datasheet](../../DATASHEET.md) documents physical calibration, clinical labeling, linkage and review status. The [signal inventory](signal_audit.csv) reports pre-exclusion window counts by site, precision and class. Its p05, p50 and p95 summarize the median lead SD per window in raw stored units. Directory counts are recording proxies.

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
| [recording_sensitivity.csv](recording_sensitivity.csv) | 230 | F1 and seven paired differences, with bootstrap quantiles and single-directory deletion extrema |
| [recording_ranks.csv](recording_ranks.csv) | 195 | F1 rank quantiles and top-one and top-five frequencies in the same resamples |
| [thresholds.csv](thresholds.csv) | 156 | Maximum F1 and maximum recall for twelve false-positive budgets, averaged over five seeds within each external site |
| [input_controls.csv](input_controls.csv) | 192 | AUROC by training seed for each model, site and input condition on the paired diagnostic sample |

Use descending midranks for ties. Pair reversals exclude pairs tied on either side. The five rotations for model selection share recordings and training runs. The hindsight comparison uses external outcomes and is unavailable when selecting a model.

## Follow-up records

| File | Rows | Contents |
|:--|--:|:--|
| [signal_audit.csv](signal_audit.csv) | 6 | Source train, source validation and all four external cohorts before exclusions |
| [gain_sensitivity.csv](gain_sensitivity.csv) | 150 | Two frozen EEG classifiers × five hospitals × five seeds × three gains. Includes AUROC, number of distinct probabilities and population SD of the scores |
| [alert_budget.csv](alert_budget.csv) | 2,340 | Model, seed, hospital, budget per thousand windows, counts and metrics after calibration |
| [public_timing.csv](public_timing.csv) | 24 | Two public cohorts, four frozen checkpoints per seed and three conditions, five AUROCs per row |
| [public_gaps.csv](public_gaps.csv) | 12 | Paired AUROC gaps from CBraMod, shift-induced changes, participant intervals and seed reversals |
| [kural_offsets.csv](kural_offsets.csv) | 256 | 32 common offset draws × four models × two conditions. Each row reports five AUROCs on the same 100 Danish participants |

The [gain experiment](../../tools/gain_sensitivity.py) uses the intact windows of the historical Figure 1 sample and all Xiehe validation positives with 4,096 negatives sampled without replacement (NumPy seed 2026). Given those labels, pass `measure` a predictor that multiplies the original filtered 19 × 800 float32 input by the specified ratio, then returns the same checkpoint's sigmoid outputs in sample order. Use batches of 128 for CBraMod and 64 for BrainPro. This modifies the evaluation input only. The two reduced gains undo hypothetical over-amplification by factors of 1,000 and 1,000,000. The test does not identify a correct calibration.

For [fixed workload](../../tools/alert_budget.py), the cutoff is the first excluded score in descending order per target site and seed. Predictions strictly exceed the cutoff. We do not break ties or fit on target labels. The budgets are 5, 10 or 20 flagged windows per thousand. The post hoc [public tests](../../tools/public_timing.py) draw the joint offset from the first lead of the independent condition. They use all 14,279 screened vEpiSet windows and all 100 Kural segments. Paired differences, bootstrap bounds and changes are fractions. The paper multiplies them by 100. Each change subtracts the joint gap from the independent gap.

## Diagnostic replay

**Full samples.** [Threshold audit](../../tools/threshold_audit.py) verifies the transferred confusion counts, AUROC and AP for all 780 archived hospital evaluations before sweeping scores. Every distinct score group enters together. Each column `recall_b` allows at most b false positives per 1,000 negatives, rounding the count down. The thresholds use evaluation labels. They serve only to diagnose score separation. Authorized users with matching retained labels and probabilities can run `python3 tools/threshold_audit.py INPUT OUTPUT.csv` using the directory layout in the module docstring.

**Paired subset.** [Input transformations](../../tools/input_controls.py) use all retained positives plus 4,096 negatives per site, sampled without replacement. Total sample size is 26,453. We applied offsets to scaled inputs in their original lead order, before the model-specific channel permutation and ten-point pooling when applicable. NumPy 2.2.6 generates one fixed design per site using seeds 2027 through 2030 in the order Xi’an, Qilu, Tiantan, Chifeng. The same subset and transformations serve all training seeds. Each 20 ms block has ten samples at 500 Hz or four at 200 Hz. Every offset is drawn uniformly from 1 through 199 blocks.

- `intact` uses unmodified signals. The two shift endpoints apply a shared offset or a separate offset to each lead.
- `partial_k` draws on a nested permutation of the other 18 leads per window. Exactly k receive their own offsets. The remainder use the offset of the first lead, Fp1. Coincident draws are possible.
- `shuffle_time` preserves simultaneous blocks across leads and changes their temporal order. `shuffle_leads` randomizes channel positions, preserving entire time series.
- The five basic conditions cover six models at four hospitals. Six intermediate conditions cover EfficientNetV2-S, DenseNet-121 and CBraMod. Each cell has five training seeds. AUROC is computed separately for every site and seed. The archived Figure 1 averages sites within seeds before computing mean and sample SD.

Only aggregate scores are public. Private replay requires the original preprocessing, checkpoints and windows. The optional transform tests use PyTorch (2.4.0 for the experiments). [Table calculations](../../tools/gaps.py) use the released counts to decompose F1 at each original operating point, averaging over both orders of substituting recall and false-positive rate. This avoids applying the nonlinear F1 formula to averaged rates.

## Hospital audit

| View | Xi’an | Qilu | Tiantan | Chifeng | Total |
|:--|--:|--:|--:|--:|--:|
| full | 219,711 (504) | 106,983 (4,946) | 325,755 (4,283) | 46,053 (440) | 698,502 (10,173) |
| unique | 219,521 (504) | 106,983 (4,946) | 325,755 (4,283) | 45,827 (351) | 698,086 (10,084) |
| record | 219,521 (504) | 106,983 (4,946) | 325,755 (4,283) | 45,793 (336) | 698,052 (10,069) |

Parentheses give positive windows. The historical analysis uses `record`. SHA-256 covered the first 19 channels of each unscaled input in stored order, cropped or zero-padded to 2,000 samples as float32. Direct byte comparisons confirmed 226 Chifeng matches to the Xiehe training manifest. No exact matches were found between external hospitals or against Xiehe validation. The `unique` view omits the matches and retains the first copy of each Xi’an signal. The `record` view additionally excludes the remaining 34 windows from the affected Chifeng recording directory. It includes no patient-level exclusion guarantee. Neither view refits the models or changes the input statistics used during inference.

The sampling check counts distinct matches through each downstream checkpoint. `sampled_external_positives` uses Chifeng labels. `reconstructed` uses the original seeded sampler and training manifest. This audit cannot determine exposure during pretraining.

## Recording resampling

[The resampling script](../../tools/recording_sensitivity.py) takes authorized private counts as one NumPy file per site (`xian.npy`, `qilu.npy`, `tiantan.npy`, `chifeng.npy`). Each array is indexed by recording directory, configuration in roster order, seed in the order above, then TP, FP, FN. Counts follow the primary exclusions. The script checks label alignment and equality with public confusion totals.

We use NumPy's default generator with seed 2027. Within each hospital, draw as many directories as observed, with replacement. Apply the same multiplicities across all models and seeds, sum counts and compute F1 per seed. Five Chifeng draws had zero positives and were redrawn. For 10,000 valid draws, report linear 2.5% and 97.5% quantiles and split tied positions equally at a rank boundary. For each deletion, remove one complete directory and keep the hospital weights fixed. These are conditional sensitivity analyses. Directories may include correlated samples and cannot establish patient independence.

The seven paired comparisons include DenseNet-121 against EfficientNetV2-S and ResNet-50, CBraMod against BrainPro, and EfficientNetV2-S against LowFormer-E2, CBraMod, BrainPro and TCFormer. We chose the contrasts after observing the rankings. They quantify sensitivity to the recording sample for those comparisons. The intervals have no adjustment for multiple comparisons.

## Scope of verification

[Historical reproduction commands](https://github.com/xiaobri/Benchmark/tree/73adacaa2d8b5ec2da86d90fce1ee0c5cfda286f#verify-or-rebuild) rebuild the model comparisons, diagnostics and vector plots. The archived tables and the boxplots use the same five seeds, checkpoints and exclusion rules. For boxplots the quartiles correspond to ordered observations two and four, the median is observation three and the whiskers cover all five runs. Recomputing AUROC and AP from individual predictions, finding the optimal threshold from scratch or rerunning the bootstrap requires private inputs.

## Restricted validation split and retraining

- [Source exclusions](source_exclusions.json) report aggregate counts for the development sample. A null patient intersection indicates missing identity evidence. The 39 original models retain the historical selections.
- [Public code overlap](code_overlap.json) counts shared recording names and candidate signal matches pooled across the five exports. The control count measures retrieval of a known public extract with its start masked. See the [datasheet](../../DATASHEET.md) for limitations.
- [Curves](refit_curves.csv) give every scheduled check for each finished fit, in fractions. The key is model, arm, learning rate, seed and epoch. The stop reason applies to the full trajectory. Each check uses 161,206 validation windows including 3,034 positives.
- [External scores](refit_transfer.csv) use one row per hospital, with the selected source threshold and epoch. Each evaluated checkpoint covers the four complete retained hospital samples. The search field is full or first30, where the latter restricts checkpoint search to the first six checks of a confirmation run. Metrics are fractions.
- [Paired effects](refit_pairs.csv) are percentage points. First and second follow the order of the contrast. Delta is first minus second. Each prediction metric first averages the four hospitals equally within a seed. The SD is the sample SD of these paired differences. A one-seed report has no SD. The one-seed precision check is part of the five-seed analysis and is never added as an extra seed. Only complete blocks enter a comparison. A missing comparison has no estimate.
- [Protocol](../../FOLLOWUP.md) defines all contrasts. Run the [verifier](../../tools/refits.py) to recompute source selections, family rates, four-site averaging, paired differences and the manuscript tables. On the private host we separately recompute the selected validation and external metrics from individual scores before exporting aggregates.

### Paired rounding diagnostics

[precision_cutoffs.csv](precision_cutoffs.csv) has 80 rows, one per hospital, model and seed. The two off-diagonal operating points store TP and FP for original-precision scores with the rounded fit's cutoff and conversely. The two on-diagonal points come from [refit_transfer.csv](refit_transfer.csv). Reconstruct F1 as twice TP divided by the sum of actual positives, TP and FP. Both cutoffs use Xiehe validation only.

[precision_recordings.csv](precision_recordings.csv) has 105 rows. The 21 contrasts at each hospital and the four-site mean include the total change after rounding, the score and cutoff terms for each of four models, and three model comparisons at both precisions plus the corresponding changes in gap. Positive gaps favor the model in the model column. Fields report percentage points. The central 95% interval uses paired recording resampling. Deletion limits are the extreme values after removing one directory at a time. Use the ordering and resampling scheme above, assigning directory ordinals by first occurrence among retained rows at each hospital.

Run the public check with `python3 tools/precision_audit.py`. It reconstructs all 320 operating points and checks every point estimate against the published summaries. Recomputing intervals requires the private ordering and scores. On an authorized host, use the following files in retained manifest order.

- `LABELS/SITE/y.npy` contains the binary targets.
- `GROUPS/SITE.npy` contains contiguous site-specific integer directory ordinals beginning at zero.
- `RUNS/TRIAL/SITE.npy` contains the aligned probabilities from the selected checkpoint. TRIAL is the key produced by [Trial](../../tools/controlled_training.py) for each original-precision or rounded fit.

Run `python3 tools/precision_audit.py --private LABELS GROUPS RUNS --output PRIVATE_CHECK` locally. The script verifies each fit's F1 counts, AUROC and AP and exports aggregate summaries only. The [figure generator](../../tools/precision_figure.py) reads those summaries. The [learning curves](../../tools/learning_figure.py) use all validation checks from the 12 seed-zero rate screens.
