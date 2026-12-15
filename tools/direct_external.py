"""Apply a fixed public checkpoint to a site panel. Outputs stay on the host."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from controlled_training import MODELS, SEEDS
from direct_models import build
from direct_train import score
from public_timing import offsets
from transfer import SITES

HOSPITALS = ("xiehe", *SITES)
NEGATIVES = 2048


def panel(y: np.ndarray, site: str) -> np.ndarray:
    """Use all retained positives and a fixed sample of negatives without replacement."""
    rng = np.random.default_rng(27015 + HOSPITALS.index(site))
    neg = rng.choice(np.flatnonzero(y == 0), NEGATIVES, replace=False)
    return np.sort(np.r_[np.flatnonzero(y == 1), neg])


def check_source(spec: dict) -> None:
    """Reject accidental use of the full vEpiSet split for private transfer."""
    groups = spec["metadata"]["folds"]
    totals = tuple(sum(c) for c in zip(*groups))
    if totals != (47, 14243, 1255) or spec["counts"] != [8840, 2655, 2748]:
        raise ValueError("Expected the screened transfer cohort")


def infer(root: Path, model: str, seed: int) -> None:
    fit = root/"fits"/"vepi"/model/f"s{seed}_f0"
    spec = json.loads((fit/"done.json").read_text())
    if (spec["cohort"], spec["model"], spec["seed"], spec["fold"]) != ("vepi",model,seed,0):
        raise ValueError("Source checkpoint mismatch")
    check_source(spec)
    net = build(model)
    net.load_state_dict(torch.load(fit/"best.pt", weights_only=True, map_location="cpu"))
    net.cuda().eval()
    for site in HOSPITALS:
        base = root/"panels"/site
        out = base/f"{model}_{seed}.npy"
        if out.exists():
            continue
        x = np.load(base/"x.npy", mmap_mode="c")
        n = len(x)
        shift = offsets(n, 31091 + HOSPITALS.index(site))
        result = []
        for i in range(0, n, 512):
            b = torch.as_tensor(x[i:i+512], device="cuda")
            plan = torch.as_tensor(shift[i:i+512], device="cuda")
            result.append(np.stack([score(net,model,b,plan,c) for c in
                                    ("intact","joint_shift","separate_shifts")]))
        p = np.concatenate(result, axis=1)
        if p.shape != (3, n) or not np.isfinite(p).all():
            raise ValueError("Site score coverage")
        tmp = out.with_suffix(".tmp.npy")
        np.save(tmp, p)
        tmp.replace(out)
        print("Evaluated", model, seed, site, n, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    infer(args.root, args.model, args.seed)
