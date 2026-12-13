"""Paired follow-up design for the four sentinel models. No hospital paths."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from statistics import mean
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from torch import Tensor

IMAGE = ("efficientnet_v2_s", "densenet121")
EEG = ("cbramod", "brainpro")
MODELS = IMAGE + EEG
REGIONAL = (0, 1, 2, 3, 16, 10, 12, 14, 11, 13, 15, 4, 5, 17, 6, 7, 18, 8, 9)
BASE_LR = 5e-4
SEEDS = (0, 1, 2, 3, 42)
# Screening uses only the development seed. The other seeds never select a rate.
RATES = {IMAGE: (1e-4, BASE_LR, 1e-3), EEG: (1e-5, 1e-4, BASE_LR)}
CONTROLS = ("matched", "precision", "scratch", "plain", "shuffle", "regional")


@dataclass(frozen=True)
class Trial:
    model: str
    arm: str
    seed: int
    lr: float = BASE_LR

    def __post_init__(self) -> None:
        if self.model not in MODELS or self.seed not in SEEDS:
            raise ValueError("model or seed outside protocol")
        if self.arm == "schedule":
            if self.lr not in RATES[self.family]:
                raise ValueError("rate outside family grid")
        elif self.arm not in CONTROLS or self.lr != BASE_LR or (
                self.arm == "scratch" and self.model not in IMAGE):
            raise ValueError("invalid one-factor comparison")

    @property
    def family(self) -> tuple[str, str]:
        return IMAGE if self.model in IMAGE else EEG

    @property
    def key(self) -> str:
        return f"{self.model}_{self.arm}_lr{self.lr:g}_s{self.seed}"

    @property
    def representation(self) -> str:
        if self.arm == "schedule" and self.family == IMAGE:
            return "native"
        return "plain" if self.arm == "plain" else "fm"

    @property
    def regional(self) -> bool:
        return self.arm == "regional" or self.representation == "native"

    @property
    def order(self) -> tuple[int, ...]:
        """One reproducible draw per seed shared across models, epochs and sites."""
        if self.arm == "shuffle":
            return tuple(map(int, np.random.default_rng(20270114 + self.seed).permutation(19)))
        return REGIONAL if self.regional else tuple(range(19))

    def describe(self) -> dict:
        info = dict(**asdict(self), input=self.representation, regional=self.regional,
                    pretrained=self.arm != "scratch", dimensionless=self.arm != "schedule")
        if self.arm == "shuffle":
            info["order"] = list(self.order)
        return info

    def prepare_raw(self, x: np.ndarray) -> np.ndarray:
        """Reproduce the common adapter on cropped, padded EEG19 windows in stored order."""
        if self.arm == "schedule":
            raise ValueError("the duration experiments retain the original model adapter")
        if x.ndim != 3 or x.shape[1:] != (19, 2000) or not np.isfinite(x).all():
            raise ValueError("invalid raw input")
        raw = x.astype("f4")
        if self.arm != "precision":
            raw = raw.astype("f2").astype("f4")
            if not np.isfinite(raw).all():
                raise ValueError("float16 overflow")
        if self.arm == "plain":
            from scipy.signal import resample_poly

            return resample_poly(raw.astype("f8") * 1e4, 2, 5, axis=-1).astype("f4")
        from public_replay import prepare

        return prepare(raw, "cbramod")

    def transform(self, x: Tensor) -> Tensor:
        import torch

        if x.ndim != 3 or x.shape[1:] != (19, 200 if self.representation == "native" else 800):
            raise ValueError("wrong input shape")
        if self.arm != "schedule":
            # One positive gain per window. Keep between-channel amplitude ratios.
            x = x - x.mean(-1, keepdim=True)
            rms = x.square().mean((1, 2), keepdim=True).sqrt()
            x = .2 * x / torch.where(rms > 0, rms, torch.ones_like(rms))
        if self.regional or self.arm == "shuffle":
            x = x[:, self.order, :]
        return x.contiguous()


def draws(y: np.ndarray, seed: int, epoch: int) -> np.ndarray:
    """Exact single-GPU sampler, including the second permutation."""
    import torch

    rng = np.random.default_rng(seed + epoch)
    indices = np.r_[rng.choice(np.flatnonzero(y == 0), 19355, replace=False),
                    rng.choice(np.flatnonzero(y == 1), 645, replace=False)]
    rng.shuffle(indices)
    gen = torch.Generator().manual_seed(seed + 10000 * epoch)
    return indices[torch.randperm(len(indices), generator=gen).numpy()]


def stopping(arm: str, history: list[dict]) -> str | None:
    """Evaluate the complete eligible validation sample every five epochs."""
    if not history:
        return None
    epochs = [r["epoch"] for r in history]
    if epochs != list(range(5, epochs[-1] + 1, 5)) or not all(
            0 <= r["ap"] <= 1 for r in history):
        raise ValueError("invalid validation history")
    if arm != "schedule":
        return "fixed_budget" if epochs[-1] >= 30 else None
    peak, last = -1., 0
    for r in history:
        if r["ap"] > peak + .001:
            peak, last = r["ap"], r["epoch"]
    if epochs[-1] >= 40 and epochs[-1] - last >= 20:
        return "ap_plateau"
    return "budget_cap" if epochs[-1] >= 90 else None


def choose_rate(family: tuple[str, str], validation: dict[Trial, float]) -> float:
    """Mean of two within-family best APs, with lower LR breaking ties."""
    def objective(lr: float) -> tuple[float, float]:
        scores = [validation[Trial(model, "schedule", 0, lr)] for model in family]
        if not all(0 <= ap <= 1 for ap in scores):
            raise ValueError("bad selection AP")
        return mean(scores), -lr

    return max(RATES[family], key=objective)


def initial_plan() -> list[Trial]:
    return ([Trial(m, "matched", 0) for m in MODELS] +
            [Trial(m, "schedule", 0, lr) for i in (1, 0, 2)
             for family in RATES for m in family for lr in [RATES[family][i]]] +
            [Trial(m, arm, s) for s in SEEDS for arm in CONTROLS for m in MODELS
             if not (arm == "scratch" and m in EEG) and not (s == 0 and arm == "matched")])


def confirmatory_plan(family: tuple[str, str], selected: float) -> list[Trial]:
    return [Trial(m, "schedule", s, lr) for s in SEEDS[1:]
            for lr in sorted({selected, BASE_LR}) for m in family]
