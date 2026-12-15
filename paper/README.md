# Current paper

[Do Image-Pretrained CNNs Rely More on Cross-Channel EEG Timing?](main.pdf) · [Source](main.tex) · [Reproduction](../DIRECT.md)

| Where to look | Evidence |
|---|---|
| [Figure 1](direct_overview.pdf) and [Table 1](main.pdf#page=2) | End-to-end training on public tasks and the screened transfer cohort |
| [Table 2](main.pdf#page=4) and [Figure 2](direct_interactions.pdf) | Family gaps, model pairs, conditional intervals and reversal counts |
| [Figure 3](direct_learning.pdf) | Validation AP at each quarter of the training budget |
| [Table 3](main.pdf#page=6) and [Figure 4](direct_sites.pdf) | Frozen public models at five hospitals |
| [Table 4](main.pdf#page=6) | CHB-MIT follow-up preserving the three reference constraints |
| [Appendices A–C](main.pdf#page=9) | Data splits, per-model estimates, score displacement, sampling and transfer |
| [Appendices D–E](main.pdf#page=12) | Hospital audit, separate matched retraining, precision and learning-rate controls |

The current manuscript uses the files named `direct_*` and the hospital audit and control sections referenced by its source. Some graphics and table fragments from the [historical release](https://github.com/xiaobri/Benchmark/tree/73adacaa2d8b5ec2da86d90fce1ee0c5cfda286f/paper) remain for the archival verification tools. The historical 39-model rankings do not enter the paper.
