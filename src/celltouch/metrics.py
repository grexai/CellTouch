"""Semantic Dice, instance average precision, Panoptic Quality and AJI.

Three instance metrics because they answer different questions and the
literature this work is compared against does not agree on one. AP at a sweep
of IoU thresholds is what our own history is in and what StarDist reports;
Panoptic Quality is what Metrics Reloaded recommends for instance segmentation,
because it folds detection and delineation into a single number; AJI is what
the densely-packed-spheroid work reports, so it is the only one that makes our
numbers directly comparable to theirs.
"""

import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment

DEFAULT_IOU_THRESHOLDS = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)


def semantic_dice(prediction, target, num_classes=3):
    """Per-class Dice between two label maps of identical shape."""
    scores = {}
    for cls in range(num_classes):
        pred_cls = prediction == cls
        true_cls = target == cls
        denominator = pred_cls.sum() + true_cls.sum()
        scores[cls] = 1.0 if denominator == 0 else \
            float(2.0 * (pred_cls & true_cls).sum() / denominator)
    return scores


def overlap_counts(gt_labels, pred_labels):
    """(overlap, gt_sizes, pred_sizes) in one pass over the volume.

    Shared by every instance metric so a 6e8-voxel volume is only crossed once.
    """
    n_gt, n_pred = int(gt_labels.max()), int(pred_labels.max())
    if n_gt == 0 or n_pred == 0:
        return (np.zeros((n_gt, n_pred), dtype=np.int64),
                np.zeros(n_gt, dtype=np.int64), np.zeros(n_pred, dtype=np.int64))

    gt_flat = gt_labels.ravel()
    pred_flat = pred_labels.ravel()
    both = (gt_flat > 0) & (pred_flat > 0)
    gt_hit = gt_flat[both].astype(np.int64) - 1
    pred_hit = pred_flat[both].astype(np.int64) - 1

    overlap = sparse.coo_matrix(
        (np.ones(len(gt_hit), dtype=np.int64), (gt_hit, pred_hit)),
        shape=(n_gt, n_pred)).toarray()

    gt_sizes = np.bincount(gt_flat, minlength=n_gt + 1)[1:].astype(np.int64)
    pred_sizes = np.bincount(pred_flat, minlength=n_pred + 1)[1:].astype(np.int64)
    return overlap, gt_sizes, pred_sizes


def iou_matrix(gt_labels, pred_labels):
    """Dense (n_gt, n_pred) IoU matrix."""
    overlap, gt_sizes, pred_sizes = overlap_counts(gt_labels, pred_labels)
    if overlap.size == 0:
        return overlap.astype(np.float64)
    union = gt_sizes[:, None] + pred_sizes[None, :] - overlap
    return overlap / np.maximum(union, 1)


def panoptic_quality(ious, n_gt, n_pred, threshold=0.5):
    """Summed IoU of matched pairs / (TP + FP/2 + FN/2).

    Matching above IoU 0.5 is unique - no instance can exceed half its union
    with two different partners - so no assignment solver is needed, and PQ
    factorises into recognition quality (the denominator) times segmentation
    quality (mean IoU of the matches).
    """
    if ious.size == 0:
        return (1.0, 1.0, 1.0) if (n_gt == 0 and n_pred == 0) else (0.0, 0.0, 0.0)
    matched = ious > threshold
    tp = int(matched.sum())
    if tp == 0:
        return 0.0, 0.0, 0.0
    iou_sum = float(ious[matched].sum())
    fp, fn = n_pred - tp, n_gt - tp
    rq = tp / (tp + 0.5 * fp + 0.5 * fn)
    sq = iou_sum / tp
    return float(sq * rq), float(sq), float(rq)


def aggregated_jaccard(overlap, gt_sizes, pred_sizes):
    """Aggregated Jaccard Index: one global intersection over one global union.

    Each ground-truth object claims the predicted object it overlaps most, at
    most one claim per prediction; an unclaimed prediction and an unmatched
    ground-truth object both add their whole size to the union. Because the
    union is accumulated globally rather than averaged per object, a single
    merged pair is penalised far harder than in AP - which is exactly why it is
    the right companion metric here.

    AJI has known implementation variance; this is the greedy-by-overlap
    variant, stated explicitly so the number can be reproduced.
    """
    n_gt, n_pred = len(gt_sizes), len(pred_sizes)
    if n_gt == 0 or n_pred == 0:
        return 1.0 if (n_gt == 0 and n_pred == 0) else 0.0

    used = np.zeros(n_pred, dtype=bool)
    intersection = union = 0
    order = np.argsort(-gt_sizes)          # largest first, so it is deterministic
    for i in order:
        candidates = np.where(~used, overlap[i], 0)
        j = int(np.argmax(candidates))
        if candidates[j] == 0:
            union += int(gt_sizes[i])      # nothing found it at all
            continue
        used[j] = True
        intersection += int(overlap[i, j])
        union += int(gt_sizes[i]) + int(pred_sizes[j]) - int(overlap[i, j])
    union += int(pred_sizes[~used].sum())  # predictions nothing claimed
    return float(intersection / union) if union else 0.0


def match_instances(ious, threshold):
    """One-to-one matching maximising total IoU above ``threshold``.

    Above 0.5 the greedy and optimal matchings coincide, but the lower
    thresholds are ambiguous, so solve the assignment properly.
    """
    if ious.size == 0:
        return 0
    if threshold > 0.5:
        return int((ious > threshold).sum())
    rows, cols = linear_sum_assignment(-ious)
    return int((ious[rows, cols] > threshold).sum())


def instance_scores(gt_labels, pred_labels, thresholds=DEFAULT_IOU_THRESHOLDS):
    """Average precision TP / (TP + FP + FN) at each IoU threshold.

    This is the Data Science Bowl / StarDist definition, not detection mAP -
    there are no confidence scores to rank by, so there is no PR curve.
    """
    n_gt, n_pred = int(gt_labels.max()), int(pred_labels.max())
    overlap, gt_sizes, pred_sizes = overlap_counts(gt_labels, pred_labels)
    if overlap.size:
        union = gt_sizes[:, None] + pred_sizes[None, :] - overlap
        ious = overlap / np.maximum(union, 1)
    else:
        ious = overlap.astype(np.float64)

    results = {"n_gt": n_gt, "n_pred": n_pred, "ap": {}, "f1": {}}
    for threshold in thresholds:
        tp = match_instances(ious, threshold)
        fp, fn = n_pred - tp, n_gt - tp
        denominator = tp + fp + fn
        results["ap"][threshold] = 1.0 if denominator == 0 else tp / denominator
        results["f1"][threshold] = 1.0 if (2 * tp + fp + fn) == 0 else \
            2 * tp / (2 * tp + fp + fn)
    results["mean_ap"] = float(np.mean(list(results["ap"].values())))
    results["pq"], results["sq"], results["rq"] = panoptic_quality(ious, n_gt, n_pred)
    results["aji"] = aggregated_jaccard(overlap, gt_sizes, pred_sizes)
    return results


def summarise(per_volume):
    """Mean over volumes of every scalar / per-threshold metric."""
    thresholds = sorted(next(iter(per_volume.values()))["ap"])
    scalars = ("mean_ap", "pq", "sq", "rq", "aji")
    return {
        **{name: float(np.mean([v[name] for v in per_volume.values()]))
           for name in scalars if name in next(iter(per_volume.values()))},
        "ap": {t: float(np.mean([v["ap"][t] for v in per_volume.values()]))
               for t in thresholds},
        "f1": {t: float(np.mean([v["f1"][t] for v in per_volume.values()]))
               for t in thresholds},
    }
