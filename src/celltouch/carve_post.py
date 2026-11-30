"""Post-processing after the carve decoder, shared by tools/tune_carve2.py and tools/score_v2_grid.py so the
setting chosen on validation volumes is applied to the test sets by the same code.

  fragments   objects below `minv` voxels are either dropped, or merged into the larger neighbour they
              share the most faces with ("merge"); a fragment touching nothing is dropped either way
  min_conf    objects whose mean foreground probability is below this are dropped (StarDist's analogue
              is its probability threshold, which it tunes on validation volumes)
"""
import numpy as np
from scipy.special import expit


def merge_or_drop(lab, minv, merge):
    lab = np.asarray(lab)
    size = np.bincount(lab.ravel())
    small = size < minv; small[0] = False
    if not small.any():
        return lab
    lut = np.arange(len(size), dtype=np.int64)
    lut[small] = 0
    if merge:
        n = len(size)
        keys = []
        for ax in range(lab.ndim):
            x = np.moveaxis(lab, ax, 0)
            a, b = x[1:].ravel(), x[:-1].ravel()
            m = (a != b) & (a > 0) & (b > 0)
            a, b = a[m].astype(np.int64), b[m].astype(np.int64)
            for u, v in ((a, b), (b, a)):
                k = small[u] & ~small[v]
                keys.append(u[k] * n + v[k])
        keys = np.concatenate(keys) if keys else np.zeros(0, np.int64)
        if len(keys):
            k, c = np.unique(keys, return_counts=True)
            u, v = k // n, k % n
            order = np.lexsort((-c, u))                 # per fragment, most shared faces first
            u, v = u[order], v[order]
            first = np.r_[True, u[1:] != u[:-1]]
            lut[u[first]] = v[first]
    return lut[lab]


def confidence_filter(lab, fg_prob, min_conf):
    if min_conf <= 0:
        return lab
    size = np.bincount(lab.ravel())
    s = np.bincount(lab.ravel(), weights=fg_prob.ravel(), minlength=len(size))
    keep = s / np.maximum(size, 1) >= min_conf
    keep[0] = False
    return np.where(keep[lab], lab, 0)


def relabel(lab):
    u, inv = np.unique(lab, return_inverse=True)
    out = inv.reshape(lab.shape)
    return (out if u[0] == 0 else out + 1).astype(np.int32)


def post(lab, output, minv=0, merge=False, min_conf=0.0, fg_channel=3, min_frac=0.0):
    """min_frac > 0: the minimum size is min_frac x the median predicted object of this volume, for
    native grids where voxels per nucleus differ between volumes (uses predictions only, no truth)."""
    if min_frac > 0:
        size = np.bincount(np.asarray(lab).ravel())[1:]
        size = size[size > 0]
        minv = int(min_frac * np.median(size)) if len(size) else 0
    if minv > 0:
        lab = merge_or_drop(lab, minv, merge)
    if min_conf > 0:
        lab = confidence_filter(lab, expit(np.asarray(output[fg_channel], np.float32)), min_conf)
    return relabel(lab)
