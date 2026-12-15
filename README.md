# Do Image-Pretrained CNNs Rely More on Cross-Channel EEG Timing?

[Read the paper](paper/main.pdf) · [Reproduce the public experiments](DIRECT.md) · [All 39 configurations](results/transfer/tables.md) · [Timing results](results/direct) · [Data and ethics](DATASHEET.md)

What happens when the waves in different EEG channels move out of alignment? We trained **EfficientNetV2-S, DenseNet-121, CBraMod and BrainPro** end to end for three public tasks. Each model sees the same four-second windows, channel order, preprocessing, participant split, training draws and number of validation checks within each task. Each score comparison uses the same fitted model before and after perturbation.

[![Synchronized and independently shifted synthetic traces, with the measured change in AUROC for all four models on each public task.](paper/direct_overview.png)](paper/direct_overview.pdf)

## How to read the two main tables

[Table 1 on page 3](paper/main.pdf#page=3) and [Table 2 on page 5](paper/main.pdf#page=5) each include **all 39 hospital configurations**. Each panel answers a different question.

| Panel | Table 1 | Table 2 |
|---|---|---|
| A · [Public tasks](results/direct) | F1, AUROC and AP after end-to-end training of four models | Paired timing interactions, intervals and reversals |
| B · [Matched Xiehe refits](FOLLOWUP.md) | Xiehe validation and four-site means after common precision and preprocessing | Per-site F1 and AUROC for the same four refitted models |
| C · [Original hospital comparison](results/transfer/tables.md) | Xiehe validation and four-site means for all 39 configurations | F1 and AUROC for every configuration at Xi’an, Qilu, Tiantan and Chifeng |

Panel C covers 11 vision backbones, 11 classifiers trained from scratch, seven fine-tuned EEG encoders and ten frozen probes. [F1](paper/all_f1.pdf) and [AUROC](paper/all_auroc.pdf) distributions show all five seeds. The original inputs varied by model and their stored precision was associated with the training label. These results are descriptive. Only the four models in panel A contribute to the timing comparison.

On the same external windows, DenseNet-121 leads EfficientNetV2-S by 3.89 F1 points in C. EfficientNetV2-S leads by 2.71 in B. The training precision, preprocessing and validation protocol changed together. [Appendix E](paper/main.pdf#page=16) separates the rounding control from the other changes.

## Timing results on public tasks

The gap is the mean AUROC of the two CNNs minus that of the two EEG encoders. The interaction is the independent-shift gap minus the joint-shift gap, in points.

| Public cohort | Joint gap | Independent gap | Interaction [95% paired interval] | Seeds reversing the ranking |
|---|---:|---:|---:|---:|
| [vEpiSet](https://doi.org/10.1038/s41597-025-04572-1), all 84 participants | +15.49 | +13.97 | −1.52 [−6.18, +2.48] | 0/5 |
| [Kural et al.](https://doi.org/10.82901/nemar.nm001001) | +2.22 | −2.90 | −5.12 [−11.00, +0.75] | 2/5 |
| [CHB-MIT](https://physionet.org/content/chbmit/1.0.0/), 23 recordings | +13.62 | −0.22 | −13.84 [−19.51, −9.96] | 2/5 |
| vEpiSet, screened 47 for transfer | +10.14 | +5.72 | −4.42 [−15.68, +2.41] | 0/5 |

The CNN advantage shrinks on average in all three tasks. **Only the CHB-MIT interval excludes zero.** On Kural, EfficientNetV2-S loses 8.24 AUROC points while DenseNet-121 gains 0.75. The evidence does not establish a universal reversal. In an exploratory analysis of percentile ranks, the CNNs show more additional score movement than the EEG encoders in each task. The two vEpiSet cohorts overlap. Their results are dependent.

[Table 4](paper/main.pdf#page=7) tests a possible artifact in CHB-MIT. Shifting the left, right and midline groups separately preserves the zero-sum constraints of the reconstructed channels. The CNN lead still falls by **5.93 points [3.88, 8.78]**. All five seeds retain a positive gap. The 100 replayed fits reproduced every original test score array exactly and add no independent observations.

## Public training and hospital validation

The fully public path comprises 220 fits. The screened vEpiSet cohort adds 20 fits and requires an authorized membership list. Seeds are 0, 1, 2, 3 and 42. Kural and CHB-MIT each rotate five subject folds, while each vEpiSet cohort uses a fixed subject split. The labels have different meanings across tasks. We report separate results for each.

[Table 3](paper/main.pdf#page=7) uses the 20 frozen screened classifiers at five hospitals. We scored 23,343 windows from a frame of 859,258, keeping all positives and sampling 2,048 negatives at each hospital. The four geographic sites show a mean interaction of **−7.74 points [−11.23, −6.16]**. Xiehe also collected vEpiSet and appears separately as a same-center check. The public checkpoints received no hospital fine-tuning or threshold selection.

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
