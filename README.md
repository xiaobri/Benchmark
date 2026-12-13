# Do EEG Model Rankings Transfer Across Hospitals?

**[Read the paper (PDF)](paper/main.pdf)** · [Full benchmark tables](results/transfer/tables.md) · [Five-seed scores](results/transfer/distributions.csv) · [Protocol and data dictionary](results/transfer/README.md) · [BibTeX](paper/references.bib)

We compare **39 configurations across five hospitals**. Each configuration has five runs with seeds 0, 1, 2, 3 and 42. A checkpoint and threshold selected on Xiehe validation data are used unchanged at Xi’an, Qilu, Tiantan and Chifeng. The primary evaluation spans 698,052 external EEG windows. This is a research preprint in ICML 2027 format.

## How do individual models vary across hospitals?

[![Five seeds for each of six configurations at Xiehe, Xi’an, Qilu, Tiantan and Chifeng. The top row reports F1 and the bottom row reports AUROC.](paper/boxplots.png)](paper/boxplots.pdf)

The six configurations shown here lead their family on Xiehe F1, mean external F1 or both. Boxes span the first and third quartiles. Lines mark medians and whiskers span the observed ranges. Dots within a row correspond to the five seeds in order from top to bottom. **Scales vary by panel** to show within-site spread. The full plots below use a common scale for each metric.

[All 39 F1 boxplots](paper/all_f1.pdf) · [All 39 AUROC boxplots](paper/all_auroc.pdf) · [Selected models](paper/boxplots.pdf) · [Model rankings](paper/overview.pdf)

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

- **The shortlist transfers better than the winner.** Xiehe and the four-site mean have the same five leading configurations by F1. EfficientNetV2-S falls from first to third. DenseNet-121 rises from fifth to first. [Rank trajectories](paper/site_ranks.pdf) · [Site and seed variation](paper/stability.pdf)
- **The chosen threshold matters.** At Xi’an, ResNet-50 leads in AUROC (75.48%) and DenseNet-121 in F1 (21.05%). At Chifeng, 16 configurations recall fewer than 5% of positive windows. [Operating points](results/transfer/operating_points.csv) · [Prevalence analysis](paper/burden.pdf)
- **Adaptation depends on the hospital.** Fine-tuning improves four-site F1 for all 30 matched encoder–seed comparisons. ELM loses at Chifeng and LEAF-Instruct loses at Xi’an in every seed. [Paired changes](paper/adaptation.pdf)
- **Recordings affect the ordering.** DenseNet-121 leads ResNet-50 by 2.18 F1 points externally. The central 95% of 10,000 paired recording resamples spans −1.96 to +5.29 points. [Paired differences](paper/uncertainty.pdf) · [Rank sensitivity](paper/rank_stability.pdf)

The primary analysis removes 190 redundant Xi’an windows and a Chifeng recording directory with exact matches to Xiehe training inputs. This changes the composition of the test sample. The results describe binary window labels. Patient independence and event-level performance remain unverified. Two fine-tuned REVE runs required numerical retries. [Training details and limitations](paper/adapters.tex)

## Verify or rebuild

Run these commands from the repository root with Python 3.10. The first two checks use the standard library. NumPy and Matplotlib are needed for the tests and plots.

```bash
python3 tools/transfer.py
python3 tools/analyze.py
python3 -m pip install -r requirements.txt
./run_tests.sh
python3 tools/transfer.py --write
python3 tools/analyze.py --write
python3 tools/transfer_figures.py
```

To compile the preprint and check the two main tables against the aggregate records, install Tectonic and Poppler's `pdftotext`, then run

```bash
(cd paper && tectonic main.tex)
python3 tools/verify_pdf.py
```

The [analysis scripts](tools/) reproduce comparisons and plots from public aggregate records. Repeating training or inference and drawing new recording samples requires authorized access to private inputs. The release excludes individual predictions, recordings, identifiers, private manifests and weights.
