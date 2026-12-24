# Reproducing the public EEG experiments

The default path runs 220 end-to-end fits from public weights. It needs no hospital record, checkpoint, patient list or private label. Use an empty work area outside this repository. The optional screened transfer cohort has its own access requirements.

## 1. Set up the environment

We used Python 3.10, PyTorch 2.4.0 with CUDA 12.1, torchvision 0.19.0, BF16 autocast during training and FP32 evaluation on RTX A6000 GPUs. Use a GPU with BF16 support. Each worker uses one visible device and loads one prepared dataset into device memory. The exact results can vary across software and hardware.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-direct.txt
export PYTHON_BIN="$VIRTUAL_ENV/bin/python"
umask 077
export BASE="$HOME/eeg-timing-work"
export RAW="$BASE/raw" WORK="$BASE/tasks" FULL="$BASE/full" DEST="$BASE/summaries"
mkdir -p "$RAW" "$WORK" "$FULL" "$BASE/models"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

Run all commands from this repository root. Use the providers' licenses and access terms for datasets, pretrained parameters and source code. The examples use Git, curl, unzip and md5sum.

## 2. Prepare the public recordings

### vEpiSet

Use the NPY windows included in the [v2 Figshare archive](https://doi.org/10.6084/m9.figshare.28069568.v2) described by [Lin et al.](https://doi.org/10.1038/s41597-025-04572-1). The 16,917,002,806-byte archive also contains MAT files. The protocol reads the existing localization suffixes directly. Re-exporting the MAT recordings with a different label rule could change the task.

```bash
curl -fL --retry 3 -o "$RAW/vepiset-dataset.zip" https://ndownloader.figshare.com/files/53623010
printf '3b46ecbce87f07c438ea27be7c44b99d  %s\n' "$RAW/vepiset-dataset.zip" | md5sum --check
unzip -n "$RAW/vepiset-dataset.zip" '*.npy' -d "$RAW"
python tools/vepi_manifest.py "$RAW/opensource-dataset" "$RAW/all.csv"
python tools/direct_data.py vepi "$RAW/all.csv" "$FULL"
```

The manifest is local and created once. It includes 25,449 original windows. A suffix of 0 is negative and 1–5 are positive. We retain exactly 2,000 samples at 500 Hz and require float32 for both labels. The final 25,384 windows include 2,514 positives. The first 19 channels follow the [published electrode order](https://github.com/vepiset/vepiset_dataset/tree/2ce4c9b055e013bb66284c65e1a71ee991db0c84).

### Kural et al.

The [NEMAR v1.0.3 files](https://doi.org/10.82901/nemar.nm001001) supply the signals, timing and BrainVision calibration. The [classification workbook](https://zenodo.org/records/4688758) supplies the target. The downloader verifies the digest of the ordered set of 300 files and the workbook. One four-second window centered on the annotation is retained per participant. The 100 examples include 54 positives. This task classifies selected transients using the patient-level reference label.

```bash
python tools/fetch_kural.py "$RAW"
python tools/direct_data.py kural "$RAW/kural" "$WORK" --sheet "$RAW/gold.xlsx"
```

### CHB-MIT

The [PhysioNet release](https://physionet.org/content/chbmit/1.0.0/) provides the EDF signals, summaries, list of seizure recordings and checksums. The downloader selects the first listed recording containing a seizure from each case except the repeated admission chb21. The procedure reads 23 recordings. Four-second seizure windows start at annotated onset and are disjoint. Four times as many controls are sampled from the same recordings without replacement, at least 60 seconds away from every seizure. The resulting panel contains 368 positive and 1,472 background windows.

```bash
python tools/fetch_chb.py "$RAW/chb"
python tools/direct_data.py chb "$RAW/chb" "$WORK"
```

The minimum-norm projection of 18 calibrated bipolar differences has rank 16. It imposes three zero-sum constraints on the reconstructed 19 channels. [The constrained control](tools/direct_components.py) moves the left, right and midline groups as units using the Fp1, Fp2 and Fz offsets. This preserves the constraints and also retains timing within a group.

## 3. Install the two upstream EEG encoders

The CNNs use torchvision ImageNet-1K V1 initializations. The first invocation can download these weights. The EEG backbones use the [CBraMod implementation in EmBrace](https://github.com/NeoAxiomN/EmBrace/tree/e0075ea7c93169092f4a69db45e4020b326279be) and the [BrainPro release](https://github.com/yi-ding-cs/BrainPro/tree/776d73efa7718c2bd6675581dbcbb7f04870596d). Download the specified weights from [CBraMod](https://huggingface.co/weighting666/CBraMod) and [BrainPro-V1](https://huggingface.co/dycs/BrainPro-V1). The [loader](tools/direct_models.py) checks their SHA-256 values before deserializing them.

```bash
git clone https://github.com/NeoAxiomN/EmBrace.git "$BASE/models/EmBrace"
git -C "$BASE/models/EmBrace" checkout --detach e0075ea7c93169092f4a69db45e4020b326279be
git clone https://github.com/yi-ding-cs/BrainPro.git "$BASE/models/BrainPro"
git -C "$BASE/models/BrainPro" checkout --detach 776d73efa7718c2bd6675581dbcbb7f04870596d
export CBRAMOD_CORE="$BASE/models/EmBrace/model/efms/cbramod/core"
export BRAINPRO_SOURCE="$BASE/models/BrainPro"
export CBRAMOD_WEIGHTS="$BASE/models/pretrained_weights.pth"
export BRAINPRO_WEIGHTS="$BASE/models/brainpro-base.pth"
curl -fL --retry 3 -o "$CBRAMOD_WEIGHTS" https://huggingface.co/weighting666/CBraMod/resolve/main/pretrained_weights.pth
curl -fL --retry 3 -o "$BRAINPRO_WEIGHTS" https://huggingface.co/dycs/BrainPro-V1/resolve/main/brainpro-base.pth
```

## 4. Train, select and evaluate

The [launcher](scripts/run_public.sh) assigns independent fits to the GPUs named in `CUDA_VISIBLE_DEVICES`. A single visible GPU works. The dry run checks the cohort sizes. The smoke test uses a separate folder and two updates. The formal launcher reuses completed runs, verifies them during aggregation and produces eight public CSV files in `DEST`.

```bash
python tools/public_sweep.py "$WORK" "$FULL" --dry-run
CUDA_VISIBLE_DEVICES=0 python tools/direct_train.py "$WORK" chb cbramod 0 0 --smoke
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 ./scripts/run_public.sh
```

| Input | Test subjects | Validation subjects | Training subjects | Updates | Fits |
|---|---:|---:|---:|---:|---:|
| vEpiSet-84 | 17 | 17 | 50 | 512 | 20 |
| Kural | 20 per fold | 20 per fold | 60 per fold | 48 | 100 |
| CHB-MIT | 4–5 per fold | 4–5 per fold | 13–15 per fold | 144 | 100 |
| Screened vEpiSet-47, optional | 9 | 9 | 29 | 512 | 20 |

Subject groups are stratified by positive counts, with seeded random tie breaks and a fixed alternating allocation across five groups. For each test fold the next group validates the model. Both vEpiSet fits test only group 0. Kural and CHB-MIT rotate through all groups. Table 6 in the paper reports the group sizes.

All four classifiers fine-tune their active backbones. Every fit uses common 19 × 800 input tensors, batch size 16 with eight examples per label, binary cross entropy, AdamW at 0.0001 and weight decay 0.01. We apply a 0.1–75 Hz bandpass and a local mains notch, resample to 200 Hz, center each channel, and scale each window to joint RMS 0.2. The notch is 60 Hz for CHB-MIT and 50 Hz otherwise. The four validation checks use AP to select the model and validation F1 to choose its cutoff. Ties favor the earliest check and smallest cutoff. No test threshold is fitted.

## 5. Reconstruct the estimates

Each fit writes a local `scores.npz` with test indices, targets and nine prediction vectors. The first vector is intact. Each subsequent pair gives joint then independently shifted probabilities for draws 9031–9034. The additional CHB-MIT predictions use `components.npy`. The follow-up originally replayed all 100 CHB-MIT fits. All 100 original score arrays matched byte for byte. The released trainer computes both controls in the same fit.

```bash
python tools/direct_stats.py "$WORK" "$DEST" --full "$FULL" --cohorts kural chb vepi84
python tools/direct_ranks.py "$WORK" "$FULL" "$DEST/ranks.csv" --public-only
python tools/direct_components.py "$WORK" "$DEST"
```

Metrics are calculated separately for each fold. The code averages over folds within seeds, then across seeds. Each of 10,000 bootstrap replicates uses the same participant multiplicities for the paired conditions, models, seeds and offset draws. These intervals are conditional on the fitted models. [The file guide](results/direct/README.md) defines the units and column names. The public-only rows can be compared with the released CSVs by filtering to `vepi84`, `kural` and `chb`.

## 6. Optional authorized extensions

An authorized holder can supply a local file with one approved public code per line after the 37-code screen. The list and any crosswalk must stay on the authorized host. Use a new destination for these additional summaries.

```bash
python tools/vepi_manifest.py "$RAW/opensource-dataset" "$RAW/screened.csv" --allow "$ALLOW"
python tools/direct_data.py vepi "$RAW/screened.csv" "$WORK"
RUN_SCREENED=1 DEST="$BASE/extended" CUDA_VISIBLE_DEVICES=0 ./scripts/run_public.sh
```

Only checkpoints in the screened work tree are used for transfer. [The hospital protocol](DATASHEET.md) requires separate authorization. For each site the private host supplies the retained arrays in original order. Use `direct_external.panel` to select rows. Center the 19 filtered, resampled traces, normalize each window to joint RMS 0.2 and keep constant windows at zero. Save local `x.npy`, `y.npy`, `group.npy` and `frame.json` under `WORK/panels/SITE`. The metadata fields are the eligible window count `windows` and the number of retained positives `positive`. Group IDs represent recording directories. The external site order is Xiehe, Xi’an, Qilu, Tiantan, Chifeng.

```bash
for model in efficientnet_v2_s densenet121 cbramod brainpro; do
    for seed in 0 1 2 3 42; do
        CUDA_VISIBLE_DEVICES=0 python tools/direct_external.py "$WORK" "$model" "$seed"
    done
done
python tools/direct_stats.py "$WORK" "$BASE/extended" --full "$FULL" --panels
python tools/direct_ranks.py "$WORK" "$FULL" "$BASE/extended/ranks.csv" --panels
```

## 7. Build and check the paper from the released summaries

This step needs no patient files or GPU. Install Tectonic, Poppler and licensed Times New Roman regular and bold fonts. If the fonts are outside the system font search path, set `TNR_FONT_DIR` to the directory containing them. The optional graphics command redraws the six main figures and both pages of Appendix H. Run `python tools/tuning_violin.py` to regenerate the paired distributions in Figure 2. To regenerate the eight examples in Figure 6 and all 26 individual profiles in Figures 11 and 12, run `python tools/tuning_figure.py`. The two control graphics and two full-model distribution plots are included. The transfer script rebuilds panel C for all 39 configurations. The direct report script rebuilds the public results and matched refits in panels A and B. The [tuning script](tools/tuning.py) rebuilds Table 2 from the [released hospital summaries](results/tuning).

```bash
python tools/transfer.py --write
python tools/tuning.py --write
python tools/direct_report.py --write
python tools/direct_figures.py
(cd paper && tectonic main.tex)
python tools/verify_pdf.py
./run_tests.sh
```
