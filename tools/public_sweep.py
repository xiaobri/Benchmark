"""Shard independent fits across explicitly visible GPUs. A completed fit is reused."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path


def plan(work: Path, full: Path, screened: bool) -> list[tuple]:
    from direct_train import FOLDS, MODELS, SEEDS

    cohorts = [(full, "vepi", 84), (work, "kural", 100), (work, "chb", 23)]
    if screened:
        cohorts.append((work, "vepi", 47))
    for root, name, size in cohorts:
        meta = json.loads((root / name / "manifest.json").read_text())
        if meta["cohort"] != name or sum(a[0] for a in meta["folds"]) != size:
            raise ValueError(f"Wrong inputs for {name} with {size} subjects")
    return [(root, name, model, seed, f) for seed in SEEDS for root, name, _ in cohorts
            for f in FOLDS[name] for model in MODELS]


def worker(gpu: int, jobs: list[tuple]) -> None:
    import torch
    from direct_train import run

    torch.cuda.set_device(gpu)
    torch.set_num_threads(1)
    for args in jobs:
        run(*args)
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("full", type=Path)
    parser.add_argument("--screened", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.full.resolve() == args.work.resolve():
        parser.error("Use separate directories for vEpiSet-84 and the other cohorts")
    jobs = plan(args.work, args.full, args.screened)
    print(len(jobs), "public fits including completed runs", flush=True)
    if args.dry_run:
        return
    n = torch.cuda.device_count()
    if not n:
        parser.error("Set CUDA_VISIBLE_DEVICES to the intended CUDA devices")
    torch.multiprocessing.spawn(worker_shard, args=(n, jobs), nprocs=n, join=True)


def worker_shard(rank: int, count: int, jobs: list[tuple]) -> None:
    worker(rank, jobs[rank::count])


if __name__ == "__main__":
    os.umask(0o077)
    main()
