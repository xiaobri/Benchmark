# Current paper

[Do Image-Pretrained CNNs Rely More on Cross-Channel EEG Timing?](main.pdf) · [Source](main.tex) · [Overleaf ZIP](Benchmark-Overleaf.zip?raw=true) · [Reproduction](../DIRECT.md)

[中文版 PDF](zh/main.pdf) · [LaTeX 源码](zh/) · [Overleaf 压缩包](zh/Benchmark-zh-Overleaf.zip?raw=true)

中文版保留了英文原图。将压缩包导入 Overleaf 后，选择 `main.tex` 作为主文件，使用 XeLaTeX 编译。

| Where to look | Evidence |
|---|---|
| [Table 1](main.pdf#page=3) | Public F1, AUROC and AP, four matched refits and all 39 original configurations at Xiehe and across external sites |
| [Table 2](main.pdf#page=4) | [Model-specific tuning](../results/tuning) for 26 Table 1C configurations, with five-seed Xiehe and four-site F1 changes |
| [Figure 2](main.pdf#page=4) | [Paired violin plots](tuning_violin.pdf) of F1, AUROC and AP for all 26 Table 2 configurations at Xiehe and across four external hospitals · [Editable SVG](tuning_violin.svg) · [Code](../tools/tuning_violin.py) |
| [Table 3](main.pdf#page=6) | Public timing interactions and per-hospital F1 and AUROC for matched refits and the same 39 configurations |
| [Figure 1](direct_overview.pdf) and [Figure 3](direct_interactions.pdf) | Public timing controls and between-model contrasts |
| [Figure 4](direct_learning.pdf) | Validation AP by training progress |
| [Table 4](main.pdf#page=8) and [Figure 5](direct_sites.pdf) | Frozen public classifiers evaluated at five hospitals |
| [Table 5](main.pdf#page=8) | CHB-MIT follow-up preserving the three reference constraints |
| [Figure 6](main.pdf#page=9) | [Five-hospital F1 profiles](tuning_profiles.pdf) for eight Table 2 configurations before and after tuning · [Editable SVG](tuning_profiles.svg) · [Code](../tools/tuning_figure.py) |
| [Appendices A–C](main.pdf#page=13) | Public data splits, model estimates, score displacement, sampling and transfer |
| [Appendices D–E](main.pdf#page=16) | Hospital audit, matched Xiehe refits, precision and learning-rate controls |
| [Appendix F](main.pdf#page=20) | Original hospital study, adapters, numerical failures and class imbalance |
| [Appendix G](main.pdf#page=21) | All five seeds for every configuration by hospital, with [F1](all_f1.pdf) and [AUROC](all_auroc.pdf) |
| [Appendix H, Figure 11](main.pdf#page=23) | Tuning protocol and [2 ImageNet backbones and 10 frozen probes](tuning_profiles_vision_probes.pdf) · [Editable SVG](tuning_profiles_vision_probes.svg) |
| [Appendix H, Figure 12](main.pdf#page=24) | Five-seed evaluation and [7 classifiers trained from scratch and 7 fine-tuned EEG encoders](tuning_profiles_scratch_finetune.pdf) · [Editable SVG](tuning_profiles_scratch_finetune.svg) |

[Browse the original models and their scores](../results/transfer/tables.md). The 195 original training runs appear in panel C of Tables 1 and 3. Differences in storage precision and preprocessing limit their interpretation. The public timing comparison and the four matched refits occupy panels A and B respectively.

## Figure 1 artwork

The [editable SVG](direct_overview.svg) keeps labels as text and embeds the [EEG cap illustration](eeg_cap.png). The portrait is AI-generated. The [plotting code](../tools/timing_overview.py) draws the synthetic traces and reads the model changes and paired intervals from the [public results](../results/direct/public.csv). Run `python tools/direct_figures.py` from the repository root to regenerate the figures with [the paper fonts](../DIRECT.md#7-build-and-check-the-paper-from-the-released-summaries).
