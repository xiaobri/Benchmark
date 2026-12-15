"""Audit predictions locally and release only aggregates for direct and transfer experiments."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from controlled_training import MODELS, SEEDS
from direct_diagnostics import checks, diagnostics
from direct_external import HOSPITALS, NEGATIVES
from direct_train import BATCH, DRAWS, FOLDS, LR, UPDATES, cutoff, samples, split
from public_replay import auc
from public_timing import concordance

PAIRS = {"family": (.5, .5, -.5, -.5), "eff_cb": (1, 0, -1, 0),
         "dense_cb": (0, 1, -1, 0), "eff_bp": (1, 0, 0, -1), "dense_bp": (0, 1, 0, -1)}
REPEATS = 10000


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def export(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def weights(pos: np.ndarray, neg: np.ndarray, seed: int, repeats: int) -> np.ndarray:
    """Resample groups together, conditional on both labels being represented."""
    rng = np.random.default_rng(seed)
    n = len(pos)
    probs = np.full(n, 1/n)
    w = rng.multinomial(n, probs, size=repeats)
    for _ in range(100):
        bad = ((w @ pos) == 0) | ((w @ neg) == 0)
        if not bad.any():
            return w.astype(float)
        w[bad] = rng.multinomial(n, probs, size=int(bad.sum()))
    raise ValueError("Insufficient group diversity")


def paired(y: np.ndarray, group: np.ndarray, preds: np.ndarray, seed: int, repeats=REPEATS):
    """Model x seed x (intact, joint, independent, ...) x row. Scores in points."""
    require(preds.shape[:2] == (4, 5) and preds.shape[-1] == len(y) and
            len(y) == len(group) and preds.shape[2] % 2 == 1, "misaligned predictions")
    require(np.isfinite(preds).all() and preds.min() >= 0 and preds.max() <= 1, "probabilities")
    _, codes = np.unique(group, return_inverse=True)
    dim = codes.max()+1
    pos = np.bincount(codes[y == 1], minlength=dim).astype(float)
    neg = np.bincount(codes[y == 0], minlength=dim).astype(float)
    require(pos.sum() > 0 and neg.sum() > 0 and len(y) == pos.sum()+neg.sum(), "class coverage")
    w = weights(pos, neg, seed, repeats)
    denom = (w @ pos)*(w @ neg)
    est = np.empty(preds.shape[:-1])
    draws = np.empty((4, 3, repeats))
    for i, model in enumerate(preds):
        counts = np.zeros((3,dim,dim))
        for j, trial in enumerate(model):
            for k, p in enumerate(trial):
                mat = concordance(y, p, codes)
                est[i,j,k] = 100*auc(y,p)
                require(abs(100*mat.sum()/pos.sum()/neg.sum()-est[i,j,k])<1e-8, "concordance")
                counts[0 if k == 0 else 2-(k%2)] += mat
        counts[0] /= 5
        counts[1:] /= 5*((len(trial)-1)//2)
        for c in range(3):
            draws[i,c] = 100*((w @ counts[c])*w).sum(axis=1)/denom
    avg = np.stack((est[:,:,0], est[:,:,1::2].mean(2), est[:,:,2::2].mean(2)), axis=2)
    return est, avg, draws


def interval_record(name: str, key: str, v: np.ndarray, boot: np.ndarray, raw: np.ndarray) -> dict:
    r = dict(dataset=name, contrast=key)
    for i, col in enumerate(("intact", "joint", "separate", "change")):
        x = v[:,i] if i < 3 else v[:,2]-v[:,1]
        b = boot[i] if i < 3 else boot[2]-boot[1]
        low, high = np.quantile(b, [.025, .975])
        r.update({col: x.mean(), col+"_sd": x.std(ddof=1), col+"_lo":low, col+"_hi":high})
    r["negative_seeds"] = int((v[:,2] < v[:,1]).sum())
    r["reversals"] = int(((v[:,1] > 0) & (v[:,2] < 0)).sum())
    draw = (raw[:,2::2] - raw[:,1::2]).mean(0)
    r["draw_min"], r["draw_max"] = draw.min(), draw.max()
    r["negative_draws"] = int((draw < 0).sum())
    r["n_draws"] = len(draw)
    return r


def summarize(name: str, blocks: list) -> list[dict]:
    """Resample each held-out fold independently. Never rank scores across fitted heads."""
    raw, avg, draws = (np.mean(a, axis=0) for a in zip(*blocks))
    result = []
    for key, coeff in list(zip(MODELS, np.eye(4))) + list(PAIRS.items()):
        v, boot, r = [np.tensordot(coeff, x, axes=1) for x in (avg,draws,raw)]
        result.append(interval_record(name,key,v,boot,r))
    return result


def public(root: Path, cohort: str) -> tuple:
    alias = "vepi" if cohort == "vepi84" else cohort
    data = root/alias
    y, group, fold = [np.load(data/(k+".npy")) for k in ("y","group","fold")]
    meta = json.loads((data/"manifest.json").read_text())
    for field, arr in zip(("y","group","fold"), (y,group,fold)):
        require(meta[field] == hashlib.sha256(arr).hexdigest(), field)
    metrics, offsets, blocks, training, extra = [], [], [], [], []
    for f in FOLDS[alias]:
        train, val, test = split(group,fold,f)
        preds = np.empty((4,5,1+2*len(DRAWS),len(test)),dtype="f4")
        for i, model in enumerate(MODELS):
            for j, s in enumerate(SEEDS):
                p = root/"fits"/alias/model/f"s{s}_f{f}"
                spec = json.loads((p/"done.json").read_text())
                require((spec["model"],spec["cohort"],spec["seed"],spec["fold"]) ==
                        (model,alias,s,f), "experiment identity")
                require(spec["metadata"]==meta and spec["lr"]==LR and spec["batch_size"]==BATCH
                        and spec["draws"]==list(DRAWS), "mismatched protocol")
                idx = samples(y,train,UPDATES[alias],s,f)
                require(spec["train_sha256"]==hashlib.sha256(idx).hexdigest(), "sampler")
                require([row["step"] for row in spec["history"]] ==
                        [k*UPDATES[alias]//4 for k in range(1,5)], "budget")
                dev = np.load(p/"validation.npy")
                best = max(spec["history"], key=lambda r:r["ap"])
                require(best==spec["best"] and abs(average_precision_score(y[val],dev)-best["ap"])<1e-10
                        and best["threshold"]==cutoff(y[val],dev), "model selection")
                with np.load(p/"scores.npz") as a:
                    np.testing.assert_array_equal(a["rows"],test)
                    np.testing.assert_array_equal(a["y"], y[test])
                    scores = a["scores"]
                require(hashlib.sha256(scores).hexdigest()==spec["score_sha256"], "test scores")
                preds[i,j] = scores
                hit = scores[0].astype("f8")>best["threshold"]
                label = y[test]
                tp = int(label[hit].sum())
                key = dict(dataset=cohort,fold=f,model=model,seed=s)
                for row in spec["history"]:
                    training.append(dict(**key,step=row["step"],ap=row["ap"],auc=row["auc"],
                                         threshold=row["threshold"],chosen=int(row==best)))
                metrics.append(dict(**key,train=len(train),validation=len(val),n=len(label),
                                    subjects=len(set(group[test])),positive=int(label.sum()),
                                    step=best["step"],threshold=best["threshold"],
                                    tp=tp,fp=int(hit.sum())-tp,fn=int(label.sum())-tp,
                                    f1=200*tp/(int(hit.sum())+int(label.sum())),
                                    ap=100*average_precision_score(label,scores[0]),
                                    intact=100*auc(label,scores[0])))
        out = paired(y[test], group[test], preds, 202715+f)
        blocks.append(out)
        extra.append(diagnostics(y[test],group[test],preds))
        for i, model in enumerate(MODELS):
            for j, s in enumerate(SEEDS):
                for h, draw in enumerate(DRAWS):
                    offsets.append(dict(dataset=cohort,fold=f,model=model,seed=s,draw=draw,
                                        joint=out[0][i,j,1+2*h],separate=out[0][i,j,2+2*h]))
    return metrics, offsets, summarize(cohort,blocks), training, checks(cohort, extra)


def private(root: Path) -> tuple:
    summary, detail, blocks = [], [], []
    for i, name in enumerate(HOSPITALS):
        source = root/"panels"/name
        meta = json.loads((source/"frame.json").read_text())
        y, g = [np.load(source/f"{k}.npy") for k in ("y","group")]
        require((int(y.sum()),int((y==0).sum())) == (meta["positive"],NEGATIVES), "panel sample")
        preds = np.array([[np.load(source/f"{m}_{s}.npy") for s in SEEDS] for m in MODELS])
        result = paired(y,g,preds,202797+i)
        summary.extend(summarize(name,[result]))
        for j, model in enumerate(MODELS):
            for k, seed in enumerate(SEEDS):
                a, b, c = result[1][j,k]
                detail.append(dict(site=name,model=model,seed=seed,frame=meta["windows"],n=len(y),
                                   positive=meta["positive"],directories=len(set(g)),
                                   intact=a,joint=b,separate=c))
        if i:
            blocks.append(result)
    summary.extend(summarize("external4",blocks))
    return detail, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--full", type=Path)
    parser.add_argument("--panels", action="store_true")
    parser.add_argument("--cohorts", nargs="+", choices=[*FOLDS, "vepi84"],
                        help="Restrict aggregation to cohorts with local end-to-end fits")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    results = []
    cohorts = args.cohorts or [*FOLDS, *(["vepi84"] if args.full else [])]
    if "vepi84" in cohorts and args.full is None:
        parser.error("Specify --full for the all-participant vEpiSet run")
    if len(set(cohorts)) != len(cohorts):
        parser.error("Duplicate cohort")
    for c in cohorts:
        results.append(public(args.full if c=="vepi84" else args.root,c))
        print(c,len(results[-1][0]),"verified fits",flush=True)
    for key, rows in zip(["fits","offsets","public","selection","checks"],zip(*results)):
        export(args.output/(key+".csv"), sum(rows, []))
    if args.panels:
        sites, stats = private(args.root)
        export(args.output/"sites.csv", sites)
        export(args.output/"external.csv",stats)


if __name__=="__main__":
    main()
