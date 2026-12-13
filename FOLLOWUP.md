# Controlled follow-up on four classifiers

This is the protocol for the additional fits. The study tables and the two public replays use the earlier frozen checkpoints. The supplementary fits are running separately. Their results should be compared within this protocol.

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
| regional | All four | Use a fixed regional permutation for training and evaluation. Carry BrainPro channel and region indices with the corresponding leads |

There are 18 configurations per seed. Contrasts against the matched model estimate the effect of one change under this specific reference. These fits do not estimate all interactions.

## Group B. Learning rates and stopping

Retain each model's original representation and initialization. Image backbones use the historical regional order, gain and ten-point pooling. EEG encoders use the filtered representation and historical gain of 10,000, whose physical interpretation is unverified. Group B tests training budget under the original input convention. It does not certify that convention.

| Family | Base learning rates |
|---|---|
| Image | 0.0001, 0.0005, 0.001 |
| EEG | 0.00001, 0.0001, 0.0005 |

For each family fit all three rates with seed 0 for both models. Maximize the mean of the two best source AP values at each rate, breaking ties toward the smaller rate. Confirm both the selected and original rates on seeds 1, 2, 3 and 42. Reuse a single fit if the two rates coincide. Interpret seed 0 as development and report the other seeds separately. The untuned reference at the same extended budget separates the learning-rate contrast from additional updates.

A schedule runs for at least 40 epochs. Check every five epochs for an AP increase greater than 0.001 over the last qualifying best. Stop after 20 epochs without such improvement, or at epoch 90. Mark a run hitting the budget without meeting the plateau rule as capped. A plateau of development AP is a stopping criterion and cannot establish global convergence.
