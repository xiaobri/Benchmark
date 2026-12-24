# Do Image-Pretrained CNNs Rely More on Cross-Channel EEG Timing?

[Read the paper](paper/main.pdf) · [中文版 PDF](paper/zh/main.pdf) · [Table 2 tuning results](results/tuning) · [Reproduce the public experiments](DIRECT.md) · [All 39 configurations](results/transfer/tables.md) · [Timing results](results/direct) · [Data and ethics](DATASHEET.md)

What happens when the waves in different EEG channels move out of alignment? We trained **EfficientNetV2-S, DenseNet-121, CBraMod and BrainPro** end to end for three public tasks. Each model sees the same four-second windows, channel order, preprocessing, participant split, training draws and number of validation checks within each task. Each score comparison uses the same fitted model before and after perturbation.

[![Synchronized and independently shifted synthetic traces, with the measured change in AUROC for all four models on each public task.](paper/direct_overview.png)](paper/direct_overview.pdf)

## How much did model-specific tuning help?

[Table 2 on page 4](paper/main.pdf#page=4) revisits every Table 1C configuration with a cited publication year after 2023 and a five-seed Xiehe validation F1 below 60%. Of the **26 eligible configurations**, 24 improved at Xiehe and 22 improved on the four-site mean. Across the 26, mean F1 rose by **6.44 points at Xiehe** and **2.65 points externally**.

[Figure 2](paper/tuning_violin.pdf) pairs each configuration's five-seed means before and after tuning. **21 of 26 configurations improved on all three four-site means** (F1, AUROC and AP).

[![Paired violin plots for 26 configurations. The four-site mean rose for 22 configurations on F1, 23 on AUROC and 24 on AP.](paper/tuning_violin.png)](paper/tuning_violin.pdf)

Three configurations crossed 60% on Xiehe validation. Each pair below compares the original and tuned five-seed means in percent.

| Configuration | Xiehe F1 | Four-site F1 |
|---|---:|---:|
| CPUBone-B2 | 54.47 → **63.81** | 20.71 → **29.20** |
| EfficientViM-M1 | 58.57 → **62.18** | 22.82 → **25.30** |
| ELM, fine-tuned | 43.29 → **61.53** | 14.20 → **24.68** |

MedGNN gained the most externally (+15.66 points). Its selected setting also scaled the inputs by 16. Both fine-tuned LEAF variants declined on both measures. Repeated selection on the same Xiehe validation windows can inflate those scores. We fixed each checkpoint and threshold before evaluating the four other hospitals.

Of the 22 configurations with a higher external mean F1, **11 improved at all four sites**. [Figure 6](paper/tuning_profiles.pdf) shows eight examples. All four models in the top row improved at every external site. In the bottom row, fine-tuned LaBraM gained at three sites, but a 7.80-point drop at Tiantan lowered its four-site mean by 0.50 points. [Appendix H](paper/main.pdf#page=23) reports the changes at each hospital for all 26 configurations.

[![Eight radar charts compare five-seed mean F1 at five hospitals before and after tuning. The top row shows gains at all four external sites. The bottom row shows mixed results or declines.](paper/tuning_profiles.png)](paper/tuning_profiles.pdf)

[All 26 comparisons and methods](results/tuning) · [140 candidate fits](results/tuning/search.csv) · [Selected settings](results/tuning/table2.csv) · [Per-hospital scores](results/tuning/sites.csv)

## How to read the original comparison and the timing results

[Table 1 on page 3](paper/main.pdf#page=3) and [Table 3 on page 6](paper/main.pdf#page=6) each include **all 39 hospital configurations**. Each panel answers a different question.

| Panel | Table 1 | Table 3 |
|---|---|---|
| A · [Public tasks](results/direct) | F1, AUROC and AP after end-to-end training of four models | Paired timing interactions, intervals and reversals |
| B · [Matched Xiehe refits](FOLLOWUP.md) | Xiehe validation and four-site means after common precision and preprocessing | Per-site F1 and AUROC for the same four refitted models |
| C · [Original hospital comparison](results/transfer/tables.md) | Xiehe validation and four-site means for all 39 configurations | F1 and AUROC for every configuration at Xi’an, Qilu, Tiantan and Chifeng |

Panel C covers 11 vision backbones, 11 classifiers trained from scratch, seven fine-tuned EEG encoders and ten frozen probes. [F1](paper/all_f1.pdf) and [AUROC](paper/all_auroc.pdf) distributions show all five seeds. The original inputs varied by model and their stored precision was associated with the training label. These results are descriptive. Only the four models in panel A contribute to the timing comparison.

On the same external windows, DenseNet-121 leads EfficientNetV2-S by 3.89 F1 points in C. EfficientNetV2-S leads by 2.71 in B. The training precision, preprocessing and validation protocol changed together. [Appendix E](paper/main.pdf#page=17) separates the rounding control from the other changes.

## Timing results on public tasks

The gap is the mean AUROC of the two CNNs minus that of the two EEG encoders. The interaction is the independent-shift gap minus the joint-shift gap, in points.

| Public cohort | Joint gap | Independent gap | Interaction [95% paired interval] | Seeds reversing the ranking |
|---|---:|---:|---:|---:|
| [vEpiSet](https://doi.org/10.1038/s41597-025-04572-1), all 84 participants | +15.49 | +13.97 | −1.52 [−6.18, +2.48] | 0/5 |
| [Kural et al.](https://doi.org/10.82901/nemar.nm001001) | +2.22 | −2.90 | −5.12 [−11.00, +0.75] | 2/5 |
| [CHB-MIT](https://physionet.org/content/chbmit/1.0.0/), 23 recordings | +13.62 | −0.22 | −13.84 [−19.51, −9.96] | 2/5 |
| vEpiSet, screened 47 for transfer | +10.14 | +5.72 | −4.42 [−15.68, +2.41] | 0/5 |

The CNN advantage shrinks on average in all three tasks. **Only the CHB-MIT interval excludes zero.** On Kural, EfficientNetV2-S loses 8.24 AUROC points while DenseNet-121 gains 0.75. The evidence does not establish a universal reversal. In an exploratory analysis of percentile ranks, the CNNs show more additional score movement than the EEG encoders in each task. The two vEpiSet cohorts overlap. Their results are dependent.

[Table 5](paper/main.pdf#page=8) tests a possible artifact in CHB-MIT. Shifting the left, right and midline groups separately preserves the zero-sum constraints of the reconstructed channels. The CNN lead still falls by **5.93 points [3.88, 8.78]**. All five seeds retain a positive gap. The 100 replayed fits reproduced every original test score array exactly and add no independent observations.

## Public training and hospital validation

The fully public path comprises 220 fits. The screened vEpiSet cohort adds 20 fits and requires an authorized membership list. Seeds are 0, 1, 2, 3 and 42. Kural and CHB-MIT each rotate five subject folds, while each vEpiSet cohort uses a fixed subject split. The labels have different meanings across tasks. We report separate results for each.

[Table 4](paper/main.pdf#page=8) uses the 20 frozen screened classifiers at five hospitals. We scored 23,343 windows from a frame of 859,258, keeping all positives and sampling 2,048 negatives at each hospital. The four geographic sites show a mean interaction of **−7.74 points [−11.23, −6.16]**. Xiehe also collected vEpiSet and appears separately as a same-center check. The public checkpoints received no hospital fine-tuning or threshold selection.

[![Each open and filled marker tracks the joint and independent AUROC of the same frozen classifier at one hospital.](paper/direct_sites.png)](paper/direct_sites.pdf)

## Evidence boundaries

- [The data sheet](DATASHEET.md) documents the hospital target, access restrictions, missing physical calibration, ethics confirmation and limits on patient linkage. The hospital panels cannot establish clinical alarm burden.
- [The separate Xiehe training controls](FOLLOWUP.md) include 154 fits for precision, initialization, input processing, lead order and optimization. They supply no weights to the public comparison.

## Check the release

Install Python 3.10 and the dependencies in [requirements-direct.txt](requirements-direct.txt). Checking the PDF also requires Poppler. All commands run from the repository root.

```bash
python -m pip install -r requirements-direct.txt
./run_tests.sh
python tools/verify_pdf.py
```

The [replication guide](DIRECT.md) includes data sources, model versions, GPU commands, scoring, uncertainty estimates and the paper build. The repository contains code and aggregate results. Recordings, linkages, individual predictions and fitted weights remain outside the repository.
