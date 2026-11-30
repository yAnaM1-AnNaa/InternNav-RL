"""Offline patch-level metrics for trusted risk grades and independent depth."""

import math

import numpy as np


CLASSES = ("low", "mid", "high")
DEPTH_REGIONS = ("all", "near", "near_edge")


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def calibrate_threshold(low_scores, target_fpr):
    """Lowest floating-point threshold meeting empirical low-ground FPR, including ties."""
    scores = np.asarray(low_scores, dtype=np.float64)
    if not 0 <= target_fpr < 1:
        raise ValueError("target_fpr must be in [0, 1)")
    if not np.isfinite(scores).all():
        raise ValueError("Calibration scores must be finite")
    if not scores.size:
        return None
    permitted_fp = math.floor(target_fpr * scores.size)
    boundary_index = scores.size - 1 - permitted_fp
    boundary_score = np.partition(scores, boundary_index)[boundary_index]
    return float(np.nextafter(boundary_score, np.inf))


def precision_recall(truth, scores, include_curve):
    """Exact average precision over distinct scores, with a compact display curve."""
    count = len(truth)
    npos = int(np.count_nonzero(truth))
    result = {"positives": npos, "negatives": count - npos, "average_precision": None}
    if not npos or npos == count:
        return result
    order = np.argsort(scores, kind="stable")[::-1]
    ranked_scores = scores[order]
    ends = np.r_[np.flatnonzero(ranked_scores[1:] != ranked_scores[:-1]), count - 1]
    true_positives = np.cumsum(truth[order], dtype=np.int64)[ends]
    precision = true_positives / (ends + 1)
    recall = true_positives / npos
    result["average_precision"] = float(np.dot(np.diff(recall, prepend=0), precision))
    if include_curve:
        indices = np.unique(np.linspace(0, len(ends) - 1, min(33, len(ends)), dtype=int))
        result["pr_curve"] = [
            {"threshold": float(ranked_scores[ends[i]]), "precision": float(precision[i]), "recall": float(recall[i])}
            for i in indices
        ]
    return result


def risk_report(grade, probs, risk, high_threshold, include_curves=False):
    """All inputs are flattened trusted patches. Rows of the confusion matrix are truth."""
    predicted = np.argmax(probs, axis=-1) + 1
    confusion = np.bincount((grade.astype(int) - 1) * 3 + predicted - 1, minlength=9).reshape(3, 3)
    classes = {}
    for i, name in enumerate(CLASSES):
        stats = precision_recall(grade == i + 1, probs[:, i], include_curves)
        tp = int(confusion[i, i])
        fp = int(confusion[:, i].sum() - tp)
        fn = int(confusion[i, :].sum() - tp)
        stats.update(tp=tp, fp=fp, fn=fn, precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                     f1=ratio(2 * tp, 2 * tp + fp + fn))
        classes[name] = stats
    low, high = grade == 1, grade == 3
    nlow, nhigh = int(low.sum()), int(high.sum())
    operating_point = {"threshold": high_threshold, "low_patches": nlow, "high_patches": nhigh,
                       "false_positives_low": None, "true_positives_high": None,
                       "low_fpr": None, "high_recall": None}
    if high_threshold is not None:
        detected = risk.astype(np.float64) >= high_threshold
        fp, tp = int((detected & low).sum()), int((detected & high).sum())
        operating_point.update(false_positives_low=fp, true_positives_high=tp,
                               low_fpr=ratio(fp, nlow), high_recall=ratio(tp, nhigh))
    false_safe = int(confusion[2, 0])
    return {
        "trusted_patches": int(grade.size),
        "confusion_true_by_predicted_low_mid_high": confusion.tolist(),
        "per_class": classes,
        "false_safe": {"high_predicted_low": false_safe, "true_high": nhigh, "rate": ratio(false_safe, nhigh)},
        "risk_high_vs_rest": precision_recall(high, risk, include_curves),
        "validation_operating_point": operating_point,
    }


def depth_totals(gt, valid, predicted, near_m, edge_m):
    """Additive rows: independent GT count, paired count, sum absolute/relative error."""
    support = valid & np.isfinite(gt) & (gt >= 0.1) & (gt <= 20)
    near = support & (gt <= near_m)
    edge = np.zeros_like(valid, dtype=bool)
    for first, second in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        change = support[first] & support[second] & (np.abs(gt[first] - gt[second]) >= edge_m)
        edge[first] |= change
        edge[second] |= change
    totals = np.zeros((len(DEPTH_REGIONS), 4), dtype=np.float64)
    if predicted is not None and not np.isfinite(predicted[support]).all():
        raise ValueError("Nonfinite proxy prediction on valid ground-truth depth")
    for i, mask in enumerate((support, near, near & edge)):
        totals[i, 0] = mask.sum()
        if predicted is not None:
            error = np.abs(predicted[mask].astype(np.float64) - gt[mask])
            totals[i, 1:] = (error.size, error.sum(), (error / gt[mask]).sum())
    return totals


def depth_report(totals):
    return {
        name: {"gt_patches": int(ngt), "paired_patches": int(n), "mae_m": ratio(abs_error, n),
               "abs_rel": ratio(rel_error, n)}
        for name, (ngt, n, abs_error, rel_error) in zip(DEPTH_REGIONS, totals)
    }
