"""Verification metrics with calibration separate from test scoring."""
import numpy as np
from scipy import stats


def roc(scores, labels):
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)
    if scores.ndim != 1 or scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError("Scores and labels must be matching finite one-dimensional arrays")
    if set(labels.tolist()) != {0, 1}:
        raise ValueError("Both genuine and impostor pairs are required")
    order = np.argsort(-scores, kind="stable")
    scores, labels = scores[order], labels[order]
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores)-1]
    true = np.cumsum(labels)[ends]
    false = ends + 1 - true
    return (np.r_[0, false / false[-1]], np.r_[0, true / true[-1]], np.r_[np.inf, scores[ends]])


def calibration_threshold(scores, labels, target_far):
    far, _, thresholds = roc(scores, labels)
    return float(thresholds[np.flatnonzero(far <= target_far)[-1]])


def cosine_rows(first, second):
    """Float64 cosine for aligned rows of near-collinear identity embeddings."""
    first, second = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    if first.shape != second.shape or first.ndim != 2:
        raise ValueError("Cosine requires corresponding embedding rows")
    norms = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
    if np.any(norms == 0):
        raise ValueError("Zero embedding cannot define a cosine")
    return np.clip(np.einsum("ij,ij->i", first, second) / norms, -1, 1)


def evaluate(scores, labels, threshold, target_far):
    scores, labels = np.asarray(scores), np.asarray(labels)
    far, tar, _ = roc(scores, labels)
    accepted = scores >= threshold
    difference = far + tar - 1
    index = np.searchsorted(difference, 0)
    eer = np.interp(0, difference[index-1:index+1], far[index-1:index+1])
    far_points = np.r_[np.flatnonzero(far[:-1] != far[1:]), len(far)-1]
    return {
        "tar_at_calibrated_threshold": float(accepted[labels == 1].mean()),
        "far_at_calibrated_threshold": float(accepted[labels == 0].mean()),
        "accuracy": float((accepted == labels).mean()),
        "balanced_accuracy": float((accepted[labels == 1].mean() + (~accepted[labels == 0]).mean()) / 2),
        "genuine_pairs": int((labels == 1).sum()),
        "impostor_pairs": int((labels == 0).sum()),
        "tar_at_far_roc_interpolated": float(np.interp(target_far, far[far_points], tar[far_points])),
        "tar_at_far_roc_empirical": float(tar[np.flatnonzero(far <= target_far)[-1]]),
        "eer": float(eer),
        "auc": float(np.trapezoid(tar, far)),
        "far_resolution": float(1 / (labels == 0).sum()),
    }


def paired_test(baseline, improved):
    baseline, improved = np.asarray(baseline), np.asarray(improved)
    if baseline.shape != improved.shape or baseline.ndim != 1 or len(baseline) < 3:
        raise ValueError("Provide corresponding scores for at least three seeds")
    difference = improved - baseline
    result = stats.ttest_rel(improved, baseline)
    interval = result.confidence_interval()
    return dict(n=len(difference), mean_difference=float(difference.mean()),
                sample_std=float(difference.std(ddof=1)), t=float(result.statistic),
                p=float(result.pvalue), interval_95=[float(interval.low), float(interval.high)])


def occlusion_knee(ratios, accuracy):
    """Fit a continuous two-segment model, and independently check the research rule."""
    x, y = np.asarray(ratios, dtype=float), np.asarray(accuracy, dtype=float)
    if x.shape != y.shape or x.ndim != 1 or len(x) < 5 or np.any(np.diff(x) <= 0):
        raise ValueError("Provide ordered occlusion levels with corresponding accuracy values")
    if not np.isfinite(y).all():
        raise ValueError("Accuracy values must be finite")
    candidates = []
    for knot in x[2:-2]:
        design = np.column_stack((np.ones_like(x), x, np.maximum(0, x - knot)))
        beta = np.linalg.lstsq(design, y, rcond=None)[0]
        fitted = design @ beta
        candidates.append((float(np.sum((y - fitted)**2)), knot, fitted))
    error, knot, fitted = min(candidates, key=lambda item: item[0])
    calibrated = None
    for index in range(1, len(x)):
        if y[index] < .80 and np.any(y[:index] >= .90):
            calibrated = [float(x[index]), float(y[index])]
            break
    return dict(fitted_knot=float(knot), fitted_accuracy=fitted.tolist(),
                squared_error=error, observed_threshold=calibrated)
