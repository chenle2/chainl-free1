from __future__ import annotations

import numpy as np

from .feedback import require


def confirmation(scores, context, threshold):
    require(
        scores.shape[:2] == context.shape[:2]
        and scores.shape[2] == 8
        and scores.ndim == 3
        and context.shape[-1] == 70,
        "行情条件没有对应",
    )
    baseline = scores[:, :, 0]
    enhanced = scores[:, :, 1]
    original = scores[:, :, 2]
    relative = scores[:, :, 3]
    risk = scores[:, :, 7]
    valid = np.isfinite(scores).all(2)
    gates = np.stack(
        [
            enhanced > 0,
            (relative > original) & (enhanced >= 0),
            (baseline > 0) & (enhanced > 0) & (relative > 0),
            (risk >= 0) & (enhanced > 0),
            (relative > original) & (enhanced > baseline),
            context[:, :, 65] >= np.log(threshold),
        ]
    )
    return gates & valid[None]


def matched_indices(policies, ids):
    lookup = {tuple(v): i for i, v in enumerate(policies)}
    require(len(lookup) == len(policies), "方案重复")
    result = set()
    for i in ids:
        model = int(policies[i, 0])
        opposite = (model ^ 1, *policies[i, 1:])
        require(opposite in lookup, "没有同口径特征对照")
        result.update([int(i), lookup[opposite]])
    return sorted(result)
