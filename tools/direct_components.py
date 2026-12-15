"""Check CHB-MIT shifts that preserve each reconstructed component's zero sum."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from controlled_training import MODELS, SEEDS
from direct_stats import export, paired, require, summarize
from direct_train import DRAWS, FOLDS, UPDATES, load, samples, split


def component_audit(root: Path, reference: Path | None = None) -> tuple:
    _, y, g, fold, manifest = load(root, "chb")
    blocks, detail, exact = [], [], 0
    for k in FOLDS["chb"]:
        train, _, test = split(g, fold, k)
        pred = np.empty((len(MODELS), len(SEEDS), 1 + 2 * len(DRAWS), len(test)), dtype="f4")
        for i, model in enumerate(MODELS):
            for j, seed in enumerate(SEEDS):
                key = Path("fits") / "chb" / model / f"s{seed}_f{k}"
                folder = root / key
                spec = json.loads((folder / "done.json").read_text())
                require((spec["cohort"], spec["model"], spec["seed"], spec["fold"]) ==
                        ("chb", model, seed, k), "CHB-MIT fit identity")
                idx = samples(y, train, UPDATES["chb"], seed, k)
                require(spec["train_sha256"] == hashlib.sha256(idx).hexdigest()
                        and spec["metadata"] == manifest and spec["draws"] == list(DRAWS),
                        "CHB-MIT protocol")
                with np.load(folder / "scores.npz") as src:
                    np.testing.assert_array_equal(src["rows"], test)
                    np.testing.assert_array_equal(src["y"], y[test])
                    scores = src["scores"]
                require(hashlib.sha256(scores).hexdigest() == spec["score_sha256"], "original test")
                if reference:
                    old = json.loads((reference / key / "done.json").read_text())
                    exact += int(spec["score_sha256"] == old["score_sha256"])
                component = np.load(folder / "components.npy")
                require(hashlib.sha256(component).hexdigest() == spec["components_sha256"]
                        and component.shape == (len(DRAWS), len(test)), "component scores")
                pred[i, j] = scores
                pred[i, j, 2::2] = component
        result = paired(y[test], g[test], pred, 202715 + k)
        blocks.append(result)
        for i, model in enumerate(MODELS):
            for j, seed in enumerate(SEEDS):
                for h, draw in enumerate(DRAWS):
                    detail.append(dict(dataset="chb", fold=k, model=model, seed=seed, draw=draw,
                                       joint=result[0][i, j, 1+2*h],
                                       component=result[0][i, j, 2+2*h]))
    if reference:
        print("Exact original test score arrays on replay", exact, "of 100")
    return detail, summarize("chb", blocks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path, help="Optional earlier run for score verification")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    detail, stats = component_audit(args.root, args.reference)
    export(args.output / "components.csv", detail)
    export(args.output / "component_effects.csv", stats)
