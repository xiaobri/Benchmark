# Table 2 · Model-specific tuning on the Xiehe hospital split

[Paper, page 4](../../paper/main.pdf#page=4) · [Original 39 configurations](../transfer/tables.md) · [Selected settings and metrics](table2.csv) · [Per-hospital results](sites.csv)

We revisited the 26 configurations in Table 1C with a cited publication year after 2023 and a mean Xiehe validation F1 below 60%. A fine-tuned encoder and a frozen probe are separate configurations. Every eligible configuration appears below, including those that declined.

## Paired score distributions

[Figure 2](../../paper/tuning_violin.pdf) follows Table 2 on page 4. Each line pairs the same configuration under unified training and model-specific tuning. Points average five seeds. The bottom row gives each of the four external hospitals equal weight. The half-violins show the distribution over configurations, with the median and interquartile range inside each half. F1 and AP use different vertical scales in the two rows.

| Metric | Mean change at Xiehe (pp) | Improved at Xiehe | Mean change across four sites (pp) | Higher four-site mean |
|---|---:|---:|---:|---:|
| F1 | +6.44 | 24/26 | +2.65 | 22/26 |
| AUROC | +4.74 | 24/26 | +4.97 | 23/26 |
| AP | +8.37 | 24/26 | +2.66 | 24/26 |

The four-site means for F1, AUROC and AP all rose for 21 configurations. The counts describe the 26 configurations we retuned. Xiehe validation also informed model selection.

## Five-hospital profiles

[Figure 6](../../paper/tuning_profiles.pdf) shows eight examples. The top row shows gains at all four external sites. The bottom row shows a mix of gains and losses for three models and losses at every site for LEAF-Instruct. [Appendix H](../../paper/main.pdf#page=23) shows all 26 configurations.

The table below gives each configuration equal weight within its family. We average F1 over five seeds at each hospital. The four-site mean excludes Xiehe, shown on the top axis. Changes use unrounded scores.

| Configuration family | Four-site F1 (%) before → after | Change (pp) | Higher four-site mean | Higher at all four | Individual profiles |
|---|---:|---:|---:|---:|---|
| ImageNet backbones | 21.76 → 27.25 | +5.49 | 2/2 | 2/2 | [Figure 11](../../paper/tuning_profiles_vision_probes.pdf) |
| Frozen encoders with linear probes | 7.70 → 8.77 | +1.07 | 9/10 | 2/10 | [Figure 11](../../paper/tuning_profiles_vision_probes.pdf) |
| Classifiers trained from scratch | 7.28 → 12.82 | +5.54 | 7/7 | 5/7 | [Figure 12](../../paper/tuning_profiles_scratch_finetune.pdf) |
| Fine-tuned EEG encoders | 13.06 → 14.27 | +1.21 | 4/7 | 2/7 | [Figure 12](../../paper/tuning_profiles_scratch_finetune.pdf) |
| **All 26 configurations** | **10.11 → 12.76** | **+2.65** | **22/26** | **11/26** | |

## Five-seed comparison

Positive-class F1 is in percent. Tuned scores show mean ± sample SD. Each change is in percentage points and uses the values before display rounding. The four-site score gives Xi’an, Qilu, Tiantan and Chifeng equal weight within each seed.

### ImageNet backbones adapted to EEG

| Configuration | Year | Xiehe base | Tuned | Δ | Four-site base | Tuned | Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| EfficientViM-M1 | 2025 | 58.57 | 62.18 ± 1.11 | +3.61 | 22.82 | 25.30 ± 0.61 | +2.48 |
| CPUBone-B2 | 2026 | 54.47 | 63.81 ± 1.32 | +9.35 | 20.71 | 29.20 ± 1.35 | +8.49 |

### EEG and time-series classifiers trained from scratch

| Configuration | Year | Xiehe base | Tuned | Δ | Four-site base | Tuned | Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| TCFormer | 2025 | 36.61 | 44.78 ± 1.62 | +8.17 | 11.78 | 14.38 ± 0.56 | +2.59 |
| LERD | 2026 | 30.88 | 38.12 ± 2.97 | +7.25 | 11.35 | 13.77 ± 0.65 | +2.41 |
| SoftShape | 2025 | 29.60 | 35.15 ± 1.40 | +5.55 | 9.01 | 11.56 ± 0.32 | +2.54 |
| BioFormer | 2026 | 28.28 | 38.77 ± 4.44 | +10.48 | 6.73 | 13.72 ± 2.00 | +6.99 |
| InvConv | 2025 | 16.04 | 18.92 ± 0.32 | +2.89 | 5.40 | 6.50 ± 0.13 | +1.10 |
| MedGNN | 2025 | 4.12 | 47.15 ± 1.16 | +43.03 | 3.35 | 19.01 ± 0.57 | +15.66 |
| Medformer | 2024 | 4.10 | 35.94 ± 1.30 | +31.84 | 3.34 | 10.83 ± 0.85 | +7.49 |

### Fine-tuned EEG encoders

| Configuration | Year | Xiehe base | Tuned | Δ | Four-site base | Tuned | Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| CBraMod | 2025 | 39.89 | 47.38 ± 2.16 | +7.49 | 21.47 | 22.44 ± 1.12 | +0.96 |
| BrainPro | 2026 | 47.80 | 49.26 ± 1.35 | +1.46 | 17.46 | 17.60 ± 0.29 | +0.14 |
| LaBraM | 2024 | 38.32 | 43.72 ± 3.94 | +5.40 | 16.07 | 15.57 ± 2.43 | -0.50 |
| ELM | 2025 | 43.29 | 61.53 ± 0.73 | +18.24 | 14.20 | 24.68 ± 1.07 | +10.48 |
| LEAF-Instruct | 2026 | 28.26 | 4.10 ± 0.02 | -24.16 | 9.25 | 3.34 ± 0.01 | -5.90 |
| LEAF-Pretrain | 2026 | 20.97 | 4.86 ± 1.72 | -16.11 | 7.17 | 3.61 ± 0.61 | -3.56 |
| REVE Base | 2025 | 18.04 | 33.62 ± 2.75 | +15.58 | 5.83 | 12.65 ± 1.28 | +6.81 |

### Frozen encoders with linear readouts

| Configuration | Year | Xiehe base | Tuned | Δ | Four-site base | Tuned | Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| ST-EEGFormer-S | 2026 | 31.55 | 34.03 ± 0.54 | +2.48 | 10.95 | 13.12 ± 0.11 | +2.16 |
| EEGPT | 2024 | 25.22 | 29.90 ± 0.28 | +4.67 | 10.68 | 10.93 ± 0.17 | +0.25 |
| REVE Base | 2025 | 21.90 | 26.68 ± 0.04 | +4.78 | 9.04 | 12.33 ± 0.06 | +3.29 |
| BSR-VideoMAE-AS | 2026 | 24.54 | 26.32 ± 0.16 | +1.79 | 9.01 | 9.94 ± 0.08 | +0.94 |
| ELM | 2025 | 23.89 | 26.18 ± 0.18 | +2.30 | 7.93 | 8.10 ± 0.17 | +0.17 |
| CBraMod | 2025 | 24.08 | 27.73 ± 0.12 | +3.66 | 7.78 | 8.87 ± 0.18 | +1.08 |
| LaBraM | 2024 | 16.36 | 21.35 ± 0.06 | +4.99 | 6.86 | 8.07 ± 0.26 | +1.20 |
| BrainPro | 2026 | 23.47 | 27.78 ± 0.24 | +4.32 | 6.16 | 6.12 ± 0.30 | -0.04 |
| LEAF-Instruct | 2026 | 15.54 | 17.46 ± 0.16 | +1.92 | 5.32 | 6.09 ± 0.08 | +0.77 |
| LEAF-Pretrain | 2026 | 10.21 | 16.79 ± 0.15 | +6.59 | 3.29 | 4.14 ± 0.33 | +0.85 |

## How we chose the settings

1. **Select configurations.** We joined the [model citations](../transfer/models.csv) to the [bibliography](../../paper/references.bib) and used [Table 1C scores](../transfer/distributions.csv) for eligibility. The original split includes 731,610 training windows and 166,079 validation windows at Xiehe. We kept the original channel order, model architectures, pretrained weights and adaptation modes.
2. **Search using seed 17.** We compared five settings for each of 16 trainable backbones and six for each of ten probes. Each epoch sampled training windows by class without replacement, using the integer part of `samples / (1 + ratio)` positives. AdamW used weight decay 0.01, a 5% warmup, cosine decay to 5% of peak learning rate and gradient norm clipping at 1. Loss was binary cross-entropy or focal loss with positive weight 0.85 and exponent 2. LERD and SoftShape retained their auxiliary losses.
3. **Choose one setting per configuration.** We evaluated the full validation set every two epochs for probes, four for vision and scratch models, and five for fine-tuned encoders. Highest validation AP selected the checkpoint, with later epochs winning ties. We maximized F1 over 19 thresholds (0.05 through 0.95 in steps of 0.05), using a strict greater-than comparison and the lowest tied threshold. We selected the setting by highest F1, then highest AP, then lowest setting ID.
4. **Refit the winner.** Fresh fits used seeds 0, 1, 2, 3 and 42. Each fit selected its own checkpoint and threshold by the same validation rules. Seed 17 contributes no observations to the five-seed mean. No external scores were used to rank settings.
5. **Evaluate the frozen choices.** The four external cohorts follow the original [record-level exclusions](../transfer/README.md), with 698,052 windows in total. The same checkpoint, threshold and input gain apply at every hospital. We computed F1, AUROC and AP separately for each site, averaged sites for each seed and then calculated the mean and sample SD across seeds.

## Reading the files

| File | Rows | Contents |
|---|---:|---|
| [search.csv](search.csv) | 140 | Every candidate and its Xiehe validation result on seed 17. A value of 1 in `selected` identifies the winning setting. |
| [confirmation.csv](confirmation.csv) | 650 | One set of aggregate scores per configuration, confirmation seed and site, including Xiehe. |
| [table2.csv](table2.csv) | 26 | Selected hyperparameters, original and tuned means and SDs, and F1 changes. |
| [sites.csv](sites.csv) | 104 | Tuned five-seed means and SDs for each external site. |

CSV metrics are fractions except for the `_pp` changes. Setting IDs are local to each configuration. `batch` is the effective batch size, `micro` the training microbatch size, `samples` the draws per epoch, and `ratio` the target number of negatives per positive. `lr` is the peak base learning rate and `head_mult` the multiplier for the classification head. `interval` is the number of epochs between validation checks. `bf16` indicates training autocast. The dropout column records the requested value. The two LEAF fine-tunes and SoftShape retain their implementation's fixed dropout.

## Limits

Xiehe validation determined eligibility, settings, checkpoints and thresholds. Reusing those windows can make improvements look larger. The original training precision was associated with class labels and patient independence remains unverified. Training budgets, numerical precision and evaluation schedules also changed. BioFormer, InvConv, MedGNN and Medformer tested input gains of 1, 16 and 64. MedGNN and Medformer both selected 16, so the effect of gain cannot be isolated from other changes. The gains describe this search budget. These models do not enter the public timing experiment.

## Rebuild from aggregate records

Run from the repository root with Python 3.10. The first command verifies the checked-in tables. The second regenerates the summary CSVs and LaTeX rows. The [paper guide](../../DIRECT.md#7-build-and-check-the-paper-from-the-released-summaries) covers compilation and PDF checks. Refitting the hospital models requires authorized access to the [restricted data](../../DATASHEET.md).

```bash
python tools/tuning.py
python tools/tuning.py --write
```
