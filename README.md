# Beyond Source Validation: A Five-Hospital Benchmark for EEG Classification

**[Read the paper (PDF)](paper/main.pdf)** · [Full benchmark tables](results/transfer/tables.md) · [Five-seed scores](results/transfer/distributions.csv) · [Protocol and data dictionary](results/transfer/README.md) · [BibTeX](paper/references.bib)

We compare **39 configurations across five hospitals**. Each configuration has five runs with seeds 0, 1, 2, 3 and 42. A checkpoint and threshold selected on Xiehe validation data are used unchanged at Xi’an, Qilu, Tiantan and Chifeng. The primary evaluation spans 698,052 external EEG windows. This is a research preprint in ICML 2027 format.

## Why does EfficientNetV2-S lead the EEG encoders?

[![Figure 1. On the same 26,453 windows, the AUROC advantage of EfficientNetV2-S over CBraMod reverses at all four sites when the 19 leads receive independent time shifts.](paper/overview.png)](paper/overview.pdf)

**The lead depends on relative timing.** We replayed six models across all five seeds on a paired subset of 26,453 external windows. At zero on the horizontal axis, every lead receives the same circular shift. As more leads get independent shifts, the AUROC gap between EfficientNetV2-S and CBraMod changes from **+4.03 to −5.08 points**. All four site means reverse, with the largest change at Qilu. Shading shows one sample SD over training seeds. This controlled change can also move padding or recording artifacts. It cannot establish a physiological mechanism.

**The errors differ by comparator.** On the full, unmodified sample EfficientNetV2-S averages 30.95% F1, versus 21.47% for CBraMod. Their recall is similar, but EfficientNetV2-S makes 11.67 false positives per 1,000 negatives versus 28.42. Even choosing a separate cutoff on each test set raises CBraMod to only 24.12% F1. Against BrainPro and TCFormer, higher recall accounts for most of the advantage. Against the recent image backbone LowFormer-E2, the gap is only 0.50 points and the paired recording interval spans zero.

[Error analysis and input controls](paper/diagnostics.tex) · [Threshold sweep](results/transfer/thresholds.csv) · [Perturbation results](results/transfer/input_controls.csv) · [Methods](results/transfer/README.md#diagnostic-replay)

**The top five stay the same, but the winner changes.** DenseNet-121 trails EfficientNetV2-S by 2.68 F1 points at Xiehe. It leads at all four external hospitals, by 0.43 points at Qilu and 7.95 at Chifeng. The equally weighted mean advantage is 3.89 points. [Compare the rankings of all 39 configurations](paper/rank_comparison.pdf)

## How do individual models vary across hospitals?

[![Five seeds for each of six configurations at Xiehe, Xi’an, Qilu, Tiantan and Chifeng. The top row reports F1 and the bottom row reports AUROC.](paper/boxplots.png)](paper/boxplots.pdf)

The six configurations shown here lead their family on Xiehe F1, mean external F1 or both. Boxes span the first and third quartiles. Lines mark medians and whiskers span the observed ranges. Dots within a row correspond to the five seeds in order from top to bottom. **Scales vary by panel** to show within-site spread. The full plots below use a common scale for each metric.

[All 39 F1 boxplots](paper/all_f1.pdf) · [All 39 AUROC boxplots](paper/all_auroc.pdf) · [Selected models](paper/boxplots.pdf) · [Rank by hospital](paper/site_ranks.pdf)

## Main results

Selected rows from [Table 1](results/transfer/tables.md#source-validation-and-four-site-means) give percentages as mean ± sample SD over five seeds. We average the four external hospitals equally within each seed. Ranks are among all 39 configurations. [Table 2](results/transfer/tables.md#external-hospitals) gives individual hospital results.

| Configuration | Xiehe F1 | Xiehe AUROC | Four-site F1 | Four-site AUROC | F1 rank |
|:--|--:|--:|--:|--:|--:|
| DenseNet-121 | 63.04 ± 0.96 | 96.94 ± 0.32 | **34.84 ± 1.81** | **88.22 ± 1.40** | 5 → 1 |
| EfficientNetV2-S | **65.72 ± 0.85** | **97.19 ± 0.16** | 30.95 ± 1.28 | 87.38 ± 0.63 | 1 → 3 |
| CBraMod (fine-tuned) | 39.89 ± 1.82 | 92.19 ± 0.68 | 21.47 ± 2.64 | 81.08 ± 1.93 | 12 → 8 |
| BrainPro (fine-tuned) | 47.80 ± 4.42 | 93.86 ± 0.99 | 17.46 ± 2.32 | 79.22 ± 1.63 | 10 → 11 |
| TCFormer | 36.61 ± 1.35 | 89.62 ± 0.64 | 11.78 ± 0.84 | 71.70 ± 1.49 | 14 → 14 |
| ST-EEGFormer-S (probe) | 31.55 ± 0.83 | 84.52 ± 0.08 | 10.95 ± 0.91 | 70.98 ± 0.23 | 16 → 16 |

### What the means hide

- **Agreement varies within model families.** Among the eleven EEG and time-series models trained from scratch, the Spearman correlation with the Xiehe F1 ranking is 0.97 at Tiantan and −0.49 at Chifeng. [Site and seed variation](paper/stability.pdf)
- **The chosen threshold matters.** At Xi’an, ResNet-50 leads in AUROC (75.48%) and DenseNet-121 in F1 (21.05%). At Chifeng, 16 configurations recall fewer than 5% of positive windows. [Operating points](results/transfer/operating_points.csv) · [Prevalence analysis](paper/burden.pdf)
- **The overlap rule affects rankings.** Removing exact matches to Xiehe training inputs reverses the Chifeng F1 ordering of DenseNet-121 and ResNet-50. Appendix B compares three samples with the same fitted models. [Scoring views](results/transfer/README.md)
- **Recordings affect the ordering.** DenseNet-121 leads ResNet-50 by 2.18 F1 points externally. The central 95% of 10,000 paired recording resamples spans −1.96 to +5.29 points. [Paired differences](paper/uncertainty.pdf) · [Rank sensitivity](paper/rank_stability.pdf)

The primary analysis removes 190 redundant Xi’an windows and a Chifeng recording directory with exact matches to Xiehe training inputs. This changes the composition of the test sample. The results describe binary window labels. Patient independence and event-level performance remain unverified. Two fine-tuned REVE runs required numerical retries. [Training details and limitations](paper/adapters.tex)

## Does fine-tuning help at every hospital?

<a href="paper/radar_f1.pdf"><img width="49%" src="paper/radar_f1.png" alt="Figure 5. F1 by hospital for six paired encoders."></a>
<a href="paper/radar_auroc.pdf"><img width="49%" src="paper/radar_auroc.png" alt="Figure 6. AUROC for the same six pairs."></a>

Each spoke shows a **five-seed mean** for one hospital. Read the two markers along each spoke. F1 runs from 0 to 50% and AUROC from 40 to 100%, with 10 percentage points between rings. Each signed number is the change after fine-tuning, averaged over the four external hospitals. REVE stays in both main tables. Its probe and fine-tuned model use different normalization, so we omit it from the six matched pairs.

Fine-tuning increases mean external F1 in **30 of 30 encoder–seed pairs**. Omitting Qilu reduces the average gain from 8.04 to 4.53 points. At individual hospitals, ELM loses F1 at Chifeng and LEAF-Instruct loses F1 at Xi’an in all five seeds. At Xi’an, LEAF-Instruct gains 1.50 AUROC points while recall at the selected threshold falls from 14.33% to 4.76%.

[F1 profiles](paper/radar_f1.pdf) · [AUROC profiles](paper/radar_auroc.pdf) · [Paired changes](paper/adaptation.pdf) · [All paired scores](results/transfer/adaptation.csv)

### Figure design

Figure 1 pairs the four-hospital mean curves with the AUROC difference at each hospital for all eight shift settings. The stepped line marks the first tested setting where CBraMod overtakes EfficientNetV2-S. This happens with 3 independently shifted leads at Qilu, 6 at Chifeng and 12 at both Tiantan and Xi’an.

Figures 5 and 6 adapt the paired comparisons in [EEG-FM-Bench](https://github.com/xw1216/EEG-FM-Bench) ([paper, p. 6](https://arxiv.org/pdf/2508.17742#page=6)) to five hospital axes. All plotted scores come from this benchmark.

## Verify or rebuild

Run these commands from the repository root with Python 3.10. The first three checks use the standard library. NumPy and Matplotlib are needed for the tests and plots.

The published PDFs embed their fonts. To regenerate the figures, install Liberation Sans for Figure 1 and [Times New Roman](https://learn.microsoft.com/en-us/typography/font-list/times-new-roman) for Figures 2–13, both in regular and bold. You can also point `TNR_FONT_DIR` to a directory containing the two Times New Roman font files.

```bash
python3 tools/transfer.py
python3 tools/analyze.py
python3 tools/gaps.py
python3 -m pip install -r requirements.txt
./run_tests.sh
python3 tools/transfer.py --write
python3 tools/analyze.py --write
python3 tools/gaps.py --write
python3 tools/transfer_figures.py
```

The PDF check verifies the 40 differences in Figure 1, the embedded figure fonts, both main tables, the Chifeng sensitivity analysis and the three diagnostic tables. Install Tectonic and Poppler's `pdftotext` and `pdffonts`, then run

```bash
(cd paper && tectonic main.tex)
python3 tools/verify_pdf.py
```

The [analysis scripts](tools/) reproduce comparisons and plots from public aggregate records. Repeating training or inference and drawing new recording samples requires authorized access to private inputs. The release excludes individual predictions, recordings, identifiers, private manifests and weights.
