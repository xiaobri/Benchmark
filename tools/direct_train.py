"""Subject-held-out, full-model training for the three public cohorts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn import functional as F

from controlled_training import MODELS, SEEDS
from direct_models import build, forward
from input_controls import transform
from public_timing import offsets

UPDATES = {"vepi": 512, "kural": 48, "chb": 144}
FOLDS = {"vepi": (0,), "kural": tuple(range(5)), "chb": tuple(range(5))}
DRAWS = (9031, 9032, 9033, 9034)
LR = 1e-4
BATCH = 16


def split(groups: np.ndarray, fold: np.ndarray, k: int) -> tuple:
    test = fold == k
    valid = fold == (k+1) % 5
    train = ~(valid | test)
    parts = [np.flatnonzero(mask) for mask in (train, valid, test)]
    if min(map(len, parts)) == 0 or sum(len(set(groups[ix])) for ix in parts) != len(set(groups)):
        raise ValueError("Missing partition or overlapping groups")
    return tuple(parts)


def samples(y: np.ndarray, train: np.ndarray, steps: int, seed: int, k: int) -> np.ndarray:
    rng = np.random.default_rng([202712, seed, k])
    columns = []
    for label in (0, 1):
        pool = train[y[train] == label]
        n = steps * (BATCH//2)
        if not len(pool):
            raise ValueError("Both classes required")
        flat = np.concatenate([rng.permutation(pool) for _ in range(1 + n//len(pool))])
        columns.append(flat[:n].reshape(steps, -1))
    return rng.permuted(np.hstack(columns), axis=1)


def cutoff(y: np.ndarray, p: np.ndarray) -> float:
    def f1(t: float) -> float:
        hit = p.astype("f8") > t
        return 2*float(y[hit].sum())/(int(y.sum())+int(hit.sum()))
    return max([j*.05 for j in range(1, 20)], key=f1)


@torch.inference_mode()
def score(net, model: str, x: torch.Tensor, shifts=None, mode="intact") -> np.ndarray:
    net.eval()
    out = []
    for j in range(0, len(x), 32):
        b = x[j:j+32]
        if shifts is not None:
            b = transform(b, {"shifts": shifts[j:j+32]}, mode)
        out.append(forward(net, model, b).float().sigmoid())
    p = torch.cat(out).cpu().numpy()
    if p.shape != (len(x),) or not np.isfinite(p).all():
        raise ValueError("Incomplete prediction")
    return p


def component_offsets(shifts: np.ndarray) -> np.ndarray:
    """Rotate left, right and midline components separately, preserving each zero sum."""
    if shifts.ndim != 2 or shifts.shape[1] != 19:
        raise ValueError("Expected canonical 19-channel offsets")
    return shifts[:, [0, 1] * 8 + [16] * 3]


def component_scores(net, model: str, x: torch.Tensor) -> np.ndarray:
    rows = []
    for draw in DRAWS:
        plan = component_offsets(offsets(len(x), draw))
        shift = torch.as_tensor(plan, device=x.device)
        rows.append(score(net, model, x, shift, "separate_shifts"))
    return np.stack(rows)


def evaluate(net, model: str, x: torch.Tensor) -> np.ndarray:
    scores = [score(net, model, x)]
    for draw in DRAWS:
        shift = torch.as_tensor(offsets(len(x), draw), device=x.device)
        for mode in ("joint_shift", "separate_shifts"):
            scores.append(score(net, model, x, shift, mode))
    return np.stack(scores)


def load(root: Path, cohort: str) -> tuple:
    folder = root/cohort
    meta = json.loads((folder/"manifest.json").read_text())
    items = []
    for field in ("x", "y", "group", "fold"):
        a = np.load(folder/f"{field}.npy", allow_pickle=False, mmap_mode="c")
        if hashlib.sha256(a).hexdigest() != meta[field] or meta["cohort"] != cohort:
            raise ValueError("Input checksum mismatch")
        items.append(a)
    return (*items, meta)


def run(root: Path, cohort: str, model: str, seed: int, k: int, smoke=False) -> None:
    tic = time.monotonic()
    if seed not in SEEDS or model not in MODELS or k not in FOLDS[cohort]:
        raise ValueError("Invalid protocol")
    folder = root/("smoke" if smoke else "fits")/cohort/model/f"s{seed}_f{k}"
    folder.mkdir(parents=True, exist_ok=True)
    if not smoke and (folder/"done.json").exists():
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    a, y, group, fold, meta = load(root, cohort)
    train, val, test = split(group, fold, k)
    count = 2 if smoke else UPDATES[cohort]
    if smoke:
        val = np.r_[val[y[val] == 0][:8], val[y[val] == 1][:8]]
        test = np.r_[test[y[test] == 0][:8], test[y[test] == 1][:8]]
    idx = samples(y, train, count, seed, k)
    x = torch.from_numpy(a).cuda()
    targets = torch.from_numpy(y).to(device="cuda", dtype=torch.float32)
    batches = torch.as_tensor(idx, device="cuda")
    net = build(model).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=.01, foreach=True)
    history = []
    best, best_state = None, None
    criterion = max(1, count//4)
    losses = []
    for step, batch in enumerate(batches, 1):
        net.train()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = forward(net, model, x[batch])
        loss = F.binary_cross_entropy_with_logits(logits.float(), targets[batch])
        loss.backward()
        if smoke and step == 1:
            checked = [p.grad for p in net.parameters() if p.requires_grad and p.grad is not None]
            if len(checked) < 10 or not all(torch.isfinite(g).all() for g in checked):
                raise RuntimeError("Backbone gradient check failed")
        opt.step()
        losses.append(loss.detach())
        if step % criterion == 0:
            loss_value = float(torch.stack(losses).mean())
            losses.clear()
            if not np.isfinite(loss_value):
                raise ValueError("Nonfinite training loss")
            p = score(net, model, x[val])
            row = dict(step=step, loss=loss_value, ap=float(average_precision_score(y[val], p)),
                       auc=float(roc_auc_score(y[val], p)), threshold=cutoff(y[val], p))
            history.append(row)
            if best is None or row["ap"] > best["ap"]:
                best = row
                best_state = {key: v.detach().clone() for key, v in net.state_dict().items()}
                best_p = p
            print(cohort, model, seed, k, step, round(row["ap"], 4),
                  round(time.monotonic()-tic, 1), flush=True)
    net.load_state_dict(best_state)
    np.save(folder/"validation.npy", best_p)
    if cohort == "vepi" and not smoke:
        torch.save({key: v.cpu() for key, v in best_state.items()}, folder/"best.pt")
    result = evaluate(net, model, x[test])
    np.savez(folder/"scores.npz", rows=test, y=y[test], scores=result)
    spec = dict(cohort=cohort, model=model, seed=seed, fold=k, metadata=meta, history=history,
                best=best, draws=DRAWS, train_sha256=hashlib.sha256(idx).hexdigest(),
                lr=LR, batch_size=BATCH, counts=[len(train), len(val), len(test)],
                elapsed=time.monotonic()-tic, score_sha256=hashlib.sha256(result).hexdigest())
    if cohort == "chb":
        grouped = component_scores(net, model, x[test])
        np.save(folder/"components.npy", grouped)
        spec["components_sha256"] = hashlib.sha256(grouped).hexdigest()
    tmp = folder/"done.tmp"
    tmp.write_text(json.dumps(spec, indent=2, allow_nan=False))
    tmp.replace(folder/"done.json")
    print("OK", cohort, model, seed, k, round(spec["elapsed"], 1), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("cohort", choices=FOLDS)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("fold", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.root, args.cohort, args.model, args.seed, args.fold, args.smoke)
