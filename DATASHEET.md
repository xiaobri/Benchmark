# Public EEG tasks and five-hospital validation

## Current study

[The end-to-end protocol](DIRECT.md) gives executable preparation steps, exact participant allocations and model initialization sources. [The released tables](results/direct/README.md) contain aggregate scores only.

| Source | Target | People | Complete 4 s windows | Positive | Role |
|---|---|---:|---:|---:|---|
| [vEpiSet](https://doi.org/10.6084/m9.figshare.28069568.v2) | Nonzero IED localization code | 84 | 25,384 | 2,514 | Public split with 17 test participants |
| [Kural](https://doi.org/10.82901/nemar.nm001001) | Patient-level classification for one annotated transient | 100 | 100 | 54 | Five public test folds |
| [CHB-MIT](https://physionet.org/content/chbmit/1.0.0/) | Ictal versus same-record background | 23 | 1,840 | 368 | Five public test folds |
| Screened vEpiSet | Same public IED target | 47 | 14,243 | 1,255 | Transfer source with nine test participants |

The 47-person cohort excludes codes also found in the five hospital exports. This screen requires restricted linkage information. The two vEpiSet cohorts overlap. All complete vEpiSet windows used in training and evaluation are float32 in storage, across both classes. Removing short windows excludes 65 of 25,449 public windows and 36 of 14,279 screened windows. This differs from the historical padded replay below.

Each public task uses its own labels. The CHB-MIT panel uses the first seizure recording per participant and excludes the repeated admission chb21. The bipolar projection cannot recover the original scalp reference. The sampling fraction and seizure selection preclude claims about continuous surveillance.

## Hospital validation panels

We froze the 20 screened vEpiSet classifiers and evaluated all retained positives plus a uniform sample of 2,048 negatives per hospital. Xiehe supplied 5,082 windows, Xi’an 2,552, Qilu 6,994, Tiantan 6,331 and Chifeng 2,384. These 23,343 windows came from 859,258 eligible windows and included 13,103 positives. Xiehe is a same-center check. Only the other four sites contribute to the geographic mean. The [separate controls](FOLLOWUP.md) trained at Xiehe and included all 698,052 retained external windows.

## Hospital exports

**Evidence and access.** This datasheet describes the EEG inputs, [ethics review and consent](#clinical-oversight-and-distribution) and limits of the available records. The source files, individual scores, linkage keys and weights are outside this repository.

## Task and labels

The unit of prediction is one exported EEG window. We use the first 19 stored leads, the first 2,000 samples and right zero padding when needed. All 1,596,191 filename rate fields equal 500. The implied duration is four seconds at that rate. No acquisition record independently establishes the sampling rate or original montage.

The operational positive class is `target=1`, with `target=0` as the negative class. The last filename flag agrees on every row. These two fields may share a single upstream source. The five manifests contain no verified event type, annotation timestamps independent of the window coordinates, required overlap, boundary rule, reader protocol, inter-rater agreement or adjudication policy. Whether a six-second extraction process generated repeated, overlapping positives also needs confirmation. No clinical diagnosis, seizure count or IED definition follows from the flag. The public cohorts below have their own labels.

## Can the vEpiSet annotations be linked?

[Lin et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC11805897/) describe IED annotations and participant or guardian authorization for the public cohort. Its reported approval I-22PJ169 applies to that study. We have no evidence that it covers secondary analysis of these five exports.

The [waveform search](tools/public_overlap.py) compared all 17,536 hospital windows under 37 shared recording basenames with continuous public traces of the same code. There were 3,907 rows with a public window at the same nominal start. We tested nominal positions wherever the entire signal fit, plus candidate offsets from 64-sample segments every 250 samples. One signature encodes whether lead 1 exceeds lead 2 at each sample. A second uses eight adjacent, disjoint lead pairs at eight time points spaced eight samples apart on a float16 grid. The union of their candidates enters the full waveform comparison. Anchors with over 32 hits were ignored. Comparisons use up to 2,000 samples and require at least 16 variable leads. No retrieved window matched at stored precision or had absolute Pearson correlation of at least 0.999 on 16 leads. When we hid start times and rounded the first complete public window for each code to float16, the single-pair search recovered 25/37 controls. We added the second signature after seeing these misses. The combined search recovered 37/37 on those same controls. This is a retrieval check on known signals used to refine the method. [Aggregate check](results/transfer/code_overlap.json)

Filtering, resampling, channel changes or uninformative anchors can defeat this search. The absence of a match cannot establish different participants. We exclude all 37 codes from public scoring and refrain from importing clinical labels, calibration or permissions across exports.

To rerun, use a local public CSV with patient_id, file_path, valid_samples, start_sample and target, a directory of public MAT files containing eeg_data, and a repeated --source argument per hospital. Run python3 tools/public_overlap.py --help for the argument order. This check needs NumPy, SciPy and authorized access to all inputs.

## Composition

| Split | Supplied windows | Positive | Directories | Eligible for hospital panel | Positive after exclusions |
|---|---:|---:|---:|---:|---:|
| Xiehe train | 731,610 | 190,413 | 5,821 | Separate refits only | — |
| Xiehe validation | 166,079 | 3,471 | 72 | 161,206 | 3,034 |
| Xi’an | 219,711 | 504 | 20 | 219,521 | 504 |
| Qilu | 106,983 | 4,946 | 75 | 106,983 | 4,946 |
| Tiantan | 325,755 | 4,283 | 99 | 325,755 | 4,283 |
| Chifeng | 46,053 | 440 | 32 | 45,793 | 336 |

A directory is a recording proxy. Recruitment, patient counts, visits, demographic distributions, acquisition devices, selection criteria and the process used to sample negative windows remain undocumented. A pooled window prevalence cannot be interpreted as patient prevalence. The [current protocol](DIRECT.md) describes sampling and checkpoint selection. The [hospital audit](results/transfer/README.md) documents external exclusions. The [signal inventory](results/transfer/signal_audit.csv) covers the complete inputs before those exclusions.

## Signal scale and storage

We recomputed each ordered, cropped or padded EEG19 SHA-256 digest from the original array in float32. All matched the previous audit. We calculated temporal standard deviations over actual samples using float64 accumulation and took the median over leads for each window. Quantiles of that statistic are in **unscaled stored units**. The observed medians of 0.00001008 to 0.00002919 would correspond to about 10–29 µV if the arrays store volts. A numerical distribution alone cannot validate the conversion.

| Stored numerical unit | Gain required for µV / 100 | Ratio of historical gain to required gain |
|---|---:|---:|
| V | 10,000 | 1 |
| mV | 10 | 1,000 |
| µV | 0.01 | 1,000,000 |

The historical EEG adapter filters each window and multiplies by 10,000 before resampling. The historical image loader divides the original first 19 channels by 0.001 before casting to float32, then averages ten consecutive time points. Neither transformation is evidence of the original physical unit. For the matched controls the transformed signal is centered separately per lead and normalized by a common per-window RMS to remove any uniform nonzero positive gain. This cannot repair clipping, per-channel gains or information already lost to quantization.

The [gain analysis](results/transfer/gain_sensitivity.csv) holds the fine-tuned models fixed and evaluates the three conventions on the same windows. A decline when departing from the training scale is a sensitivity result. It cannot establish the physical unit, nor does it predict performance after refitting on calibrated data.

All 188,138 float32 training files carry a positive label. The remaining 2,275 positives and 541,197 negatives use float16. All held-out arrays use float16. A value-only check on each unscaled EEG19 window (convert to float16, promote to float32 and compare) recovered all 188,138 float32 inputs with zero false positives. At least 9,497 sample values changed in each. The 2,275 remaining training positives and all training negatives are already float16. No held-out array changed. This is a property of the stored values. It does not demonstrate exploitation by a fitted model after preprocessing. We also compared the rounded 188,138 signal hashes with the five held-out sets and found zero exact matches. Xi’an includes 1,091 temporally constant negative windows across all 19 leads. The screened hospital panels use the exclusions described above.

## Unit verification on the authorized host

Use [audit_signals.py](tools/audit_signals.py) per site. It needs a manifest with `file_path,mode,target`, a local root and the stored path prefix. Optionally supply the original hash arrays using a `{split}` placeholder. It checks values, class counts, precision, filename conventions, recording overlap, and paired reference agreement. Outputs are aggregate. Keep the detailed audit and intermediate files on the authorized system.

```bash
umask 077
python3 tools/audit_signals.py "$MANIFEST" "$SIGNAL_ROOT" "$PREFIX" "$PRIVATE/audit.json"
```

For continuous 16-bit EDF, [edf_reference.py](tools/edf_reference.py) implements [EDF calibration](https://www.edfplus.info/specs/edf.html) from each selected channel’s physical range, digital range, declared unit and sample rate. Provide an independently verified alignment CSV with `file_path,edf,start,length,channels`. Use the exact manifest key, the source EDF path, zero-based sample start, number of valid samples and 19 space-separated zero-based EDF channel indices in export order. The reader skips administrative header fields. It rejects discontinuous records, incompatible sampling rates and unknown units.

```bash
python3 tools/edf_reference.py "$ALIGNMENT" "$PRIVATE/refs"
python3 tools/audit_signals.py "$MANIFEST" "$SIGNAL_ROOT" "$PREFIX" "$PRIVATE/paired.json" \
  --references "$PRIVATE/refs/reference.csv"
```

For other formats an authorized custodian can supply independently calibrated voltage arrays and a CSV with `file_path,volts_path,source_sha256`. Trace the hash back to the actual acquisition source and check the channel map and export history independently. A raw EDF comparison assumes a direct export. Rereferencing, filtering, segmentation changes or resampling require reproducing those steps before comparison. A multiplier is supported only when every window in that split has one unique exact match after rounding to its stored dtype. Ambiguous, partial and missing evidence cannot certify a site. The available five-site exports contain no such paired references.

## Patient linkage

We found zero exact cross-split EEG19 matches and no shared full parent paths at Xiehe. We repeated the full comparison after rounding to float16 and merging signed zeros. No validation inputs matched training in that check either. Three recording codes coincide across splits, covering 2,582 validation rows including 394 positives. For 25 validation windows, the numerical sample ranges intersect training intervals under a common code. Of the 66 pairs, none share an identical aligned EEG19 segment even after rounding both sides to float16. Matching codes can reflect collisions. Different codes can also belong to one person. [clean_source.py](tools/clean_source.py) removes the 11 label-conflicting signal groups and retains the first copy of other repeated inputs. Of 163,788 unique nonconflicting inputs it quarantines all 2,582 windows under the three shared codes, including every nominal overlap. The [result](results/transfer/source_exclusions.json) retains 161,206 validation windows with 3,034 positives. All 731,610 training rows remain untouched. Zero shared codes and zero within-code overlaps are properties of this split. The 154 Xiehe refits use this development subset. Patient independence remains unverified for hospital records.

To reconstruct the private indices run python3 tools/clean_source.py with the source manifest, the source digest directory and a new private output directory. It checks both split contracts against the manifest SHA-256. Indices refer to within-split ordinals. The original manifest stays intact. The runtime check compares the retained vector element by element with the index used in the refits.

For an authorized linkage check use the additional argument `--linkage "$LINKS"` on Xiehe. The CSV columns are `recording,patient_code`. Recording is the complete stored parent directory. Only the hospital custodian should generate the stable, site-wide pseudonym across visits. Missing codes or conflicting links invalidate a zero-overlap claim. A complete intersection applies only to that verified mapping. No identifying information or linkage file belongs in version control.

## Clinical oversight and distribution

The authors confirm that this secondary analysis of hospital EEG data met each site's applicable requirements for ethics review and informed consent. The same author statement covers all five sites.

| Hospital | Compliance for this analysis | Review board, decision ID and date | Consent or waiver procedure |
|---|---|---|---|
| Xiehe | Confirmed by the authors | Unspecified | Unspecified |
| Xi’an | Confirmed by the authors | Unspecified | Unspecified |
| Qilu | Confirmed by the authors | Unspecified | Unspecified |
| Tiantan | Confirmed by the authors | Unspecified | Unspecified |
| Chifeng | Confirmed by the authors | Unspecified | Unspecified |

“Unspecified” means the study records available for this analysis lack those details. We could not independently verify site-specific institutional review board (IRB) decisions or determine whether participants gave consent or a board waived it at each hospital. The public vEpiSet study reports its own approval separately.

**Access to hospital data.** The authors' confirmation covers use in this study. The repository provides code and aggregate results only. We have no documented permission to share hospital recordings or individual predictions, and no confirmed application process or data-use agreement (DUA) for third-party access.

**Permitted use of this repository.** Reconstruct aggregate tables and figures and evaluate the methods on independently authorized data. These results cannot establish clinical readiness, individual risk, prevalence in an unsampled population, patient-level independence, or a physiological interpretation.

## Historical private replay

The local evaluation set has four label arrays and 780 aligned probability arrays, with 136,120,140 model-window scores (698,052 windows × 39 configurations × 5 seeds). The private row key is the retained ordinal within hospital. Each row links to the same position across all checkpoints for that hospital. The order follows the original manifest and the primary retention mask. Keep the mask and source index private. Do not use path-derived public identifiers.

The [checker](tools/check_replay.py) accepts `SITE/y.npy` and `SITE/MODEL/seedN.npy` in matching order. It rederives TP, FP, TN, FN, AUROC and AP at the original threshold, then writes a private file-digest index. The [workload analysis](tools/alert_budget.py) uses the same inputs. Releasing these scores would require explicit approval of derived data, an approved access process and review of any exposed linkage. No individual outputs are in this release.

## Historical public inference checks

- [vEpiSet](https://www.nature.com/articles/s41597-025-04572-1) provides IED and non-IED windows. From 25,449 public windows for 84 public codes we conservatively exclude 37 codes matching a recording basename in the five-hospital exports. We obtain 14,279 windows for 47 codes with 1,257 positives. We found no matching original EEG19 hashes before or after rounding the public arrays to float16. The code-based exclusion requires private inputs and does not prove patient independence. The dataset’s [window exporter](https://github.com/vepiset/vepiset_dataset/blob/main/mat2npy.py) describes the public channel order. We preserve the supplied numerical convention.
- [Kural et al.](https://doi.org/10.1212/WNL.0000000000009439) recruited at [Aarhus University Hospital and the Danish Epilepsy Centre](https://pmc.ncbi.nlm.nih.gov/articles/PMC7526669/). The public label sheet gives the video-EEG clinical classification with no center key. We report pooled results. [NEMAR v1.0.3](https://doi.org/10.82901/nemar.nm001001) supplies calibrated EEG on a 500 Hz grid. We used this exported grid for segmentation. The paper describes 256 Hz acquisition. The resampling history between the two is unknown. We used the [Zenodo copy](https://zenodo.org/records/4688758) of the classification sheet and matched its SHA-256 to [Dryad](https://doi.org/10.5061/dryad.xsj3tx99w). We kept one four-second segment per patient centered on the annotation. The 100 selected sharp transients constitute a different diagnostic task from continuous IED screening.

The two public cohorts test the direction of the same perturbation under different label definitions. Neither supplies a clinical definition or ethics approval for the five-hospital study. [Public replay functions](tools/public_timing.py) handle signal loading, shift offsets and paired participant resampling. Repeating model inference requires the original checkpoints. The public aggregate files support recomputing the gaps and counting reversals.


### Replaying the historical checks

[public_timing.py](tools/public_timing.py) reads the public inputs. Use `load_kural(bids_root, gold_sheet)` in ascending sample index or `load_vepi(manifest)` in screened manifest order. [public_replay.py](tools/public_replay.py) provides `prepare(x, model_name)` and `predict(model, model_name, prepared, draw, condition)`. The former expects float32 input arrays of shape (windows, 19, 2000). Process the EEG filter in batches of 128 when memory is limited. The latter accepts an original checkpoint wrapper that maps an input batch to one logit per window. It applies the offsets before image channel reordering. The ten-sample pool is part of the image wrapper. Filtering and prediction additionally need SciPy and PyTorch.

On the authorized host save the following files in a private directory, with no row reordering.

- `{cohort}_y.npy` and `{cohort}_{model}_{seed}_{condition}.npy` contain one label or probability per input for `vepi` (offset seed 2031) and `kural` (2032). Conditions are `intact`, `joint_shift` and `separate_shifts`. The model names and seeds are listed in [controlled_training.py](tools/controlled_training.py).
- `public_rows.csv` provides `patient_id,target` for the screened vEpiSet subset. The Danish sample index defines the bootstrap groups directly.
- `repeat_{model}_{seed}.npy` holds aligned Danish scores of shape (32, 2, 100) for offset seeds 2032–2063 in increasing order, joint then separate. The first draw must reproduce the single-draw AUROCs.

Run `python3 tools/public_replay.py "$PRIVATE" "$OUTPUT"` to regenerate the three aggregate files. No public checkpoint is implied. The repeated draws describe sensitivity to random shifts conditional on the fitted models and the same 100 people.
