"""Exploratory label-free score displacement with deletion of whole test groups."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from controlled_training import MODELS, SEEDS
from direct_external import HOSPITALS
from direct_stats import PAIRS, export
from direct_train import FOLDS


def displacement(predictions: np.ndarray) -> np.ndarray:
    """Return excess absolute rank movement by model, seed and draw, in percentile points."""
    if predictions.ndim != 4 or predictions.shape[2]%2 != 1 or not np.isfinite(predictions).all():
        raise ValueError("Expected probabilities for the original and paired rotations")
    ranks = 100*rankdata(predictions, method="average", axis=-1)/predictions.shape[-1]
    d = np.abs(ranks[:,:,1:,:]-ranks[:,:,:1,:]).mean(-1)
    return d[:,:,1::2]-d[:,:,0::2]


def summary(name: str, blocks: list, delete: bool = True) -> list[dict]:
    arrays = [displacement(p) for _,p in blocks]
    mean = np.mean(arrays, axis=0)
    changes = []
    if delete:
        for (g,p),v in zip(blocks,arrays):
            for k in np.unique(g):
                replacement = displacement(p[...,g!=k])
                changes.append((mean + (replacement-v)/len(arrays)).mean((1,2)))
    out = []
    for key,coef in [*zip(MODELS,np.eye(4)), *PAIRS.items()]:
        vals = np.tensordot(coef,mean,axes=1)
        leave = np.asarray(changes)@coef if changes else None
        by_seed = vals.mean(1)
        out.append(dict(dataset=name,contrast=key,mean=by_seed.mean(),
                        **{f"seed{s}":x for s,x in zip(SEEDS,by_seed)},
                        positive_seeds=int((by_seed>0).sum()),
                        positive_draws=int((vals.mean(0)>0).sum()),draws=vals.shape[1],
                        groups=len(changes),min_delete=leave.min() if delete else "",
                        max_delete=leave.max() if delete else ""))
    return out


def calculate(root: Path, full: Path, panels: bool, public_only: bool = False) -> list[dict]:
    rows = []
    for ds in ("vepi","kural","chb","vepi84"):
        if public_only and ds == "vepi":
            continue
        alias = ds.replace("84","")
        folder = full if ds=="vepi84" else root
        blocks = []
        groups = np.load(folder/alias/"group.npy")
        folds = np.load(folder/alias/"fold.npy")
        for k in FOLDS[alias]:
            order = np.flatnonzero(folds == k)
            preds = []
            for m in MODELS:
                model = []
                for s in SEEDS:
                    p = folder/"fits"/alias/m/f"s{s}_f{k}"/"scores.npz"
                    with np.load(p) as a:
                        np.testing.assert_array_equal(a["rows"],order)
                        model.append(a["scores"])
                preds.append(model)
            blocks.append((groups[order], np.stack(preds)))
        rows.extend(summary(ds,blocks))
    if panels:
        external = []
        for site in HOSPITALS:
            b = root/"panels"/site
            p = np.stack([[np.load(b/f"{m}_{s}.npy") for s in SEEDS] for m in MODELS])
            block = (np.load(b/"group.npy"),p)
            if site!="xiehe":
                external.append(block)
            rows.extend(summary(site,[block],False))
        rows.extend(summary("external4",external,False))
    return rows


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("full", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--panels", action="store_true")
    parser.add_argument("--public-only", action="store_true")
    a = parser.parse_args()
    export(a.output,calculate(a.root,a.full,a.panels,a.public_only))
