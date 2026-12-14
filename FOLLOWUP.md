# Controlled follow-up on four classifiers

Tables 1 and 2 and both public replays use the original selections. Tables 13–16 describe separate refits on the restricted validation split. The external sample and four-site weighting remain fixed. Compare the two arms of the same model under this protocol.

[Validation curves](results/transfer/refit_curves.csv) · [Four-site results](results/transfer/refit_transfer.csv) · [Within-seed changes](results/transfer/refit_pairs.csv)

For the precision test the effect is rounded minus original. Read a positive F1 difference as better transfer after removing the training precision cue. A small difference on one seed cannot establish equivalence or exclude use of that cue. These runs use common preprocessing and cannot identify the effect of rounding under every historical adapter.

## Results across all five paired seeds

All 40 precision fits cover the same 698,052 external windows. Each model uses the same training draws at both precisions for a given seed. The columns below are percentages. Changes are in points and use unrounded scores. The SD describes five paired training differences. The intervals describe recording composition with fixed models.

| Model | F1 original | F1 rounded | F1 change ± SD | Central 95% recording interval | AUROC original | AUROC rounded |
|---|---:|---:|---:|---:|---:|---:|
| EfficientNetV2-S | 33.62 | 33.35 | −0.27 ± 1.56 | [−1.67, 0.88] | 90.67 | 90.07 |
| DenseNet-121 | 28.94 | 30.64 | +1.71 ± 1.05 | [−1.00, 3.15] | 86.13 | 86.34 |
| CBraMod | 17.02 | 18.13 | +1.11 ± 1.16 | [0.29, 1.82] | 79.32 | 80.39 |
| BrainPro | 13.96 | 14.34 | +0.37 ± 1.42 | [−0.20, 1.05] | 79.75 | 80.05 |

[![Figure 12. CNN minus CBraMod F1 across four hospitals and the four-site mean at two training precisions.](paper/precision_sites.png)](paper/precision_sites.pdf)

After rounding, EfficientNetV2-S led CBraMod by 15.22 F1 points [9.29, 22.14] and DenseNet-121 led by 12.51 [7.46, 19.38]. The ordering held for 20/20 and 19/20 hospital–seed pairs, respectively. At Chifeng both recording intervals crossed zero. These are repeated evaluations on four cohorts. Shared patients remain possible.

The original 39-model comparison favored DenseNet-121 over EfficientNetV2-S by 3.89 F1 points. With the shared input pipeline, EfficientNetV2-S led by 4.68 points before rounding and 2.71 after. The change in ordering predates rounding. Representation, batch normalization for DenseNet-121 and the validation split also differ from the original study.

### What changed when the training data were rounded?

We cross-applied the two validation-selected cutoffs to each pair of trained scoring functions. The comparison averages both orders of swapping the scores and the cutoff within every hospital and seed. For DenseNet-121, the score term is −0.11 points and the cutoff term +1.81. The corresponding values for CBraMod are +0.98 and +0.13. Replacing the scoring function also changes calibration. This arithmetic decomposition cannot isolate a causal mechanism.

We resampled entire recording directories 10,000 times within each hospital using the same draws across all fits, seeds and cutoffs. The four-site mean uses equal hospital weights in every draw. Dropping one of the 225 directories at a time never reduced the two rounded CNN leads below 12.88 and 10.41 points, respectively, to two decimal places. These exploratory intervals condition on the fitted checkpoints. They omit uncertainty about new hospitals, unidentified patients and repeated model selection.

[Crossed cutoff counts](results/transfer/precision_cutoffs.csv) · [Intervals and deletion checks](results/transfer/precision_recordings.csv) · [Tables 13–16](paper/main.pdf#page=20)

## Learning-rate screen

[![Figure 13. All twelve validation curves on seed 0, with the selected-rate peak for each model.](paper/refit_learning.png)](paper/refit_learning.pdf)

The selected rates were 0.001 for image models and 0.0001 for EEG encoders. On that trajectory, CBraMod's validation AP reached 48.37% at epoch 60 between checks of 31.08% and 34.38%. Two BrainPro searches at the other rates hit epoch 90 without meeting the stopping rule. A larger search can select a short-lived peak. Only the four held-out training seeds enter the paired external budget comparisons. The development seed never counts toward confirmation. A missing comparison has no estimate.

## Common evaluation

- The four models are DenseNet-121, EfficientNetV2-S, CBraMod and BrainPro. Seeds are 0, 1, 2, 3 and 42. Each epoch uses the historical 19,355 negative and 645 positive draws and the same second shuffle. The code is in [controlled_training.py](tools/controlled_training.py).
- The development subset removes duplicate and conflicting input groups as in the source sensitivity audit and excludes the three recording basenames shared with training. It retains 161,206 windows including 3,034 positives. This is a sensitivity split. The study has no complete patient-level linkage.
- Use the same focal objective, dropout 0.3 and AdamW with weight decay 0.01. Training uses BF16 autocast with FP32 loss. Evaluate in FP32 every five epochs. An optimizer step sees 128 samples, with a last batch of 32. DenseNet-121 accumulates gradients over microbatches of 16 on the shared 800-sample input and 64 on its pooled original input. Batch normalization uses these smaller batches, which limits direct comparison across input regimes.
- Choose the highest AP on the development subset. Ties select the later checkpoint. Choose the highest source F1 over the original 19 cutoffs, taking the smaller threshold in a tie. Transfer the frozen checkpoint and cutoff to the same four retained cohorts. Target labels never select learning rates, stopping epochs or checkpoints.

## Group A. Matched inputs and single changes

The reference uses identical 19 × 800 numerical inputs in stored channel order. Round the source to float16 before promoting to float32, matching all held-out exports. Apply the same 0.1–75 Hz bandpass, 50 Hz notch and polyphase resampling from nominal 500 Hz to 200 Hz. Subtract each lead's mean and scale the entire window to RMS 0.2. A constant input becomes zero. A common positive gain cancels, subject to floating-point precision and the information already lost in the source. Image backbones skip their historical temporal pooling in this group. Each fit trains for 30 epochs at 0.0005.

| Arm | Models | Change relative to matched inputs |
|---|---|---|
| matched | All four | Pretrained weights, filtered, original order and common storage precision |
| scratch | Image models | Random initialization in place of ImageNet weights |
| precision | All four | Keep each input's original precision before filtering |
| plain | All four | Remove the bandpass and notch, retain anti-aliasing in the shared resampler |
| shuffle | All four | One random permutation of 19 leads per seed, generated by NumPy default_rng(20270114 + seed). Use the same order across epochs, models and hospitals. Reindex BrainPro electrode and region identities accordingly |
| regional | All four | Use a fixed regional permutation for training and evaluation. Carry BrainPro channel and region indices with the corresponding leads |

There are 22 configurations per seed. The precision study uses 40 fits and the other single-factor comparisons use 70. Use Trial.prepare_raw for a batch of raw EEG19 arrays cropped or zero-padded to 2,000 samples in stored order, followed by Trial.transform on the float32 tensor. The common adapter uses the fourth-order Butterworth bandpass and 50 Hz notch with Q = 30 from the [CBraMod input code](tools/public_replay.py), applied in both directions. The plain control omits both filters. Contrasts against the matched model estimate the effect of one change under this specific reference. These fits do not estimate all interactions.

## Group B. Learning rates and stopping

Retain each model's original representation and initialization. Image backbones use the historical regional order, gain and ten-point pooling. EEG encoders use the filtered representation and historical gain of 10,000, whose physical interpretation is unverified. Group B tests training budget under the original input convention. It does not certify that convention.

| Family | Base learning rates |
|---|---|
| Image | 0.0001, 0.0005, 0.001 |
| EEG | 0.00001, 0.0001, 0.0005 |

For each family fit all three rates with seed 0 for both models. Maximize the mean of the two best source AP values at each rate, breaking ties toward the smaller rate. Confirm both the selected and original rates on seeds 1, 2, 3 and 42. Reuse a single fit if the two rates coincide. Interpret seed 0 as development and report the other seeds separately. The untuned reference at the same extended budget separates the learning-rate contrast from additional updates.

For each confirmation trajectory compare the best checkpoint within the first 30 epochs against the best within the entire run. Select both on the same restricted validation sample and fix their F1 thresholds independently. If both searches select the same epoch, their external scores coincide. Both selected rates differ from the base rate, giving 12 screening fits and 32 confirmation fits.

A schedule runs for at least 40 epochs. Check every five epochs for an AP increase greater than 0.001 over the last qualifying best. Stop after 20 epochs without such improvement, or at epoch 90. Mark a run hitting the budget without meeting the plateau rule as capped. A plateau of development AP is a stopping criterion and cannot establish global convergence.
