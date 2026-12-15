"""Subject-level and score-only checks independent of the headline AUROC contrast."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from controlled_training import MODELS
from public_replay import auc


def diagnostics(y: np.ndarray, group: np.ndarray, preds: np.ndarray) -> tuple:
    # Each rank is computed among the held-out examples for a *single* fitted head.
    ranks = rankdata(preds, axis=-1, method="average")/len(y)
    drift = 100*np.abs(ranks[:,:,1:]-ranks[:,:,:1]).mean(axis=(1,3))
    shifts = np.stack([drift[:,::2].mean(1),drift[:,1::2].mean(1)],axis=1)
    within = []
    for patient in np.unique(group):
        ix = group == patient
        if len(np.unique(y[ix])) == 2:
            row = np.array([auc(y[ix], p[ix]) for p in preds.reshape(-1,len(y))])
            vals = 100*row.reshape(preds.shape[:3]).mean(1)
            within.append(np.column_stack((vals[:,0], vals[:,1::2].mean(1),
                                           vals[:,2::2].mean(1))))
    return shifts, within


def checks(name: str, blocks: list[tuple]) -> list[dict]:
    delta_rank = np.mean([r for r,_ in blocks], axis=0)
    within = np.array([a for _, group in blocks for a in group])
    result = []
    for i, model in enumerate(MODELS):
        joint, single = delta_rank[i]
        row = dict(dataset=name,model=model,joint_drift=joint,separate_drift=single,
                   drift_change=single-joint,eligible=len(within))
        if len(within):
            a, b, c = within[:,i,:].mean(0)
            row.update(intact=a,joint=b,separate=c,change=c-b)
        else:
            row.update(intact="",joint="",separate="",change="")
        result.append(row)
    return result
