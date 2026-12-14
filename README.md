# Disrupting Cross-Channel Timing Can Reverse EEG Model Rankings

**[Read the paper (PDF)](paper/main.pdf)** · [Full comparison tables](results/transfer/tables.md) · [Five-seed scores](results/transfer/distributions.csv) · [Protocol and data dictionary](results/transfer/README.md) · [Datasheet](DATASHEET.md) · [BibTeX](paper/references.bib)

We compare **39 configurations across five hospitals**. Each configuration has five runs with seeds 0, 1, 2, 3 and 42. A checkpoint and threshold selected on Xiehe validation data are used unchanged at Xi’an, Qilu, Tiantan and Chifeng. The primary evaluation spans 698,052 external EEG windows. This is an empirical study in ICML 2027 format.

**Ethics and access.** The authors confirm that this secondary analysis met the applicable ethics review and informed consent requirements at all five hospitals. The [datasheet](DATASHEET.md#clinical-oversight-and-distribution) describes the scope of this confirmation and the documentation available for each site. We release code and aggregate results. Hospital recordings, linkage keys and individual predictions remain private.

**Scope of the evidence.** Our audit found that all 188,138 float32 training windows carry positive labels. Every held-out file uses float16. The exports do not establish the physical unit, clinical event definition or patient-level separation.

**Matched-input retraining.** We completed 40 paired fits across four models and five seeds. Rounding every training signal to float16 before filtering reduced the four-site F1 gap between EfficientNetV2-S and CBraMod from 16.60 to 15.22 points. Their ordering persisted in all 20 hospital–seed comparisons. The four cohorts recur across seeds. [Results and limitations](FOLLOWUP.md) · [Recording intervals](results/transfer/precision_recordings.csv)

## Which rankings depend on alignment across leads?

[![Figure 1. On the same 26,453 windows, the AUROC advantage of EfficientNetV2-S over CBraMod reverses at all four sites when the 19 leads receive independent time shifts.](paper/overview.png)](paper/overview.pdf)

**The lead depends on relative timing.** We replayed six models across all five seeds on a paired subset of 26,453 external windows. At zero on the horizontal axis, every lead receives the same circular shift. As more leads get independent shifts, the AUROC gap between EfficientNetV2-S and CBraMod changes from **+4.03 to −5.08 points**. All four site means reverse, with the largest change at Qilu. DenseNet-121 moves from **+5.66 to −0.94 points** relative to CBraMod. It still leads at Xi’an and Tiantan. Shading shows one sample SD over training seeds. This controlled change can also move padding or recording artifacts. It cannot establish a physiological mechanism.

**Two public cohorts.** We froze the same Xiehe checkpoints and changed only the offsets within each processed window. Each cell below is the mean AUROC difference in percentage points, EfficientNetV2-S minus CBraMod.

| Public evaluation | Joint offsets | Independent offsets | Paired change (95% interval) | Seeds reversing |
|---|---:|---:|---:|---:|
| [vEpiSet](https://doi.org/10.1038/s41597-025-04572-1), 14,279 windows | +7.30 | −10.72 | −18.02 [−24.48, −11.89] | 5/5 |
| [Kural et al.](https://doi.org/10.1212/WNL.0000000000009439), 100 people | +12.23 | −1.30 | −13.53 [−21.48, −6.28] | 4/5 |

The vEpiSet task uses IED labels. The Kural study recruited at [two Danish centers](https://pmc.ncbi.nlm.nih.gov/articles/PMC7526669/). We used pooled clinical classifications for selected sharp transients. Its interval for the final gap spans zero. DenseNet-121 retains a small mean advantage over CBraMod in both cohorts. We report the [seed results](results/transfer/public_timing.csv) and [paired participant bootstrap](results/transfer/public_gaps.csv) separately because the targets differ.

**How often does the ranking reverse?** On the same 100 Danish patients we ran [32 paired sets of offsets](results/transfer/kural_offsets.csv), including the draw above. The five-seed AUROC gap relative to CBraMod shrank on every draw. EfficientNetV2-S reversed on 27/32 draws (mean gap +11.25 to −2.70 points) and DenseNet-121 on 17/32 (+10.09 to +0.07). The decline is more consistent than the reversal.

**Input scale matters.** With frozen weights on the intact Figure 1 subset, multiplying the original EEG inputs by 1, 0.001 and 0.000001 gave four-site mean AUROCs of 81.26%, 61.81% and 61.56% for CBraMod and 79.29%, 50.60% and 49.88% for BrainPro. This [gain test](results/transfer/gain_sensitivity.csv) quantifies sensitivity to a change at inference. Physical calibration requires independent records.

**Fixed workload without target labels.** Flagging at most 1% of each site's windows gives mean F1 of 23.26% for DenseNet-121, 20.00% for EfficientNetV2-S, 16.96% for CBraMod and 12.45% for BrainPro. This retrospective baseline uses the score distribution at the target site. It limits windows reviewed and does not estimate clinical alarms per hour. [All 39 configurations and three budgets](results/transfer/alert_budget.csv)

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

Figure 1 shows all eight shift settings for three models on the left, with paired endpoint differences from CBraMod on the right. Positive differences favor the named image backbone. The 0 setting is a shared shift. At 18 the other leads each receive their own offset relative to the reference lead.

Figures 5 and 6 adapt the paired comparisons in [EEG-FM-Bench](https://github.com/xw1216/EEG-FM-Bench) ([paper, p. 6](https://arxiv.org/pdf/2508.17742#page=6)) to five hospital axes. All plotted scores come from this study.

## Four-model retraining

[![Figure 12. F1 differences from CBraMod by site and precision. The four-site gaps favor both CNNs, but the intervals at Chifeng cross zero.](paper/precision_sites.png)](paper/precision_sites.pdf)

**Does the selected cutoff explain the F1 change?** We applied each of the two Xiehe cutoffs to both sets of predictions. For DenseNet-121, changing the cutoff accounts for +1.81 points and changing the scores for −0.11 of a +1.71 point total. CBraMod gains +0.98 points from score changes and +0.13 from the cutoff. Components and totals are rounded separately. [Table 15 and methods](paper/main.pdf#page=21) · [Reproduce the comparison](tools/precision_audit.py)


The two [controlled comparisons](FOLLOWUP.md) use only DenseNet-121, EfficientNetV2-S, CBraMod and BrainPro. The 39-model tables keep the historical selections. For all refits, [validation exclusions](results/transfer/source_exclusions.json) leave 161,206 windows and zero shared recording codes. Different codes may represent one person. The [signal search](results/transfer/code_overlap.json) found no matching waveform under the 37 codes shared with vEpiSet. Shared codes cannot establish the clinical endpoint of the five-hospital study.

- [Development AP and stopping history](results/transfer/refit_curves.csv) include complete training runs.
- [Hospital metrics](results/transfer/refit_transfer.csv) require a fixed source cutoff and evaluation at all four external hospitals.
- [Paired contrasts](results/transfer/refit_pairs.csv) give percentage-point differences. Rows with one seed are descriptive. Full input comparisons use five paired seeds. Learning-rate and budget confirmation use the four seeds outside model selection.
- The [protocol](tools/controlled_training.py) and [consistency checks](tools/refits.py) specify the input transformation, sampler, stopping policy and pairing requirements.

## Verify or rebuild

Run these commands from the repository root with Python 3.10. The first three checks use the standard library. NumPy and Matplotlib are needed for the tests and plots.

The published PDFs embed their fonts. To regenerate the figures, install Liberation Sans for Figure 1 and [Times New Roman](https://learn.microsoft.com/en-us/typography/font-list/times-new-roman) for Figures 2–15, both in regular and bold. You can also point `TNR_FONT_DIR` to a directory containing the two Times New Roman font files.

```bash
python3 tools/transfer.py
python3 tools/analyze.py
python3 tools/gaps.py
python3 -m pip install -r requirements.txt
./run_tests.sh
python3 tools/transfer.py --write
python3 tools/analyze.py --write
python3 tools/gaps.py --write
python3 tools/refits.py --write
python3 tools/transfer_figures.py
python3 tools/precision_audit.py --write
python3 tools/precision_figure.py
python3 tools/learning_figure.py
```

The PDF check verifies the 20 endpoint differences in Figure 1, the embedded figure fonts, both main tables, the Chifeng sensitivity analysis and the diagnostic, audit and retraining tables. Install Tectonic and Poppler's `pdftotext` and `pdffonts`, then run

```bash
(cd paper && tectonic main.tex)
python3 tools/verify_pdf.py
```

The [analysis scripts](tools/) reproduce comparisons and plots from public aggregate records. Repeating training or inference and drawing new recording samples requires authorized access to private inputs. The release excludes individual predictions, recordings, identifiers, private manifests and weights.
