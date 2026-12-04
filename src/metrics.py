import numpy as np
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score, precision_recall_curve, confusion_matrix
from typing import Dict, Tuple, List, Optional, Union


def compute_image_metrics(
    y_true: Union[np.ndarray, List], y_score: Union[np.ndarray, List]
) -> Dict[str, float]:
    """
    Computes image-level binary detection metrics:
    ROC-AUC, Precision, Recall, F1-Score, and F1-optimal operating threshold.
    """
    y_true_arr = (np.asarray(y_true) > 0).astype(int)
    y_score_arr = np.asarray(y_score, dtype=float)

    if len(y_true_arr) == 0:
        return {
            "image_roc_auc": 0.0,
            "best_f1": 0.0,
            "best_threshold": 0.5,
            "precision": 0.0,
            "recall": 0.0,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "tp": 0,
        }

    # Handle edge case where only one class is present in y_true
    if len(np.unique(y_true_arr)) < 2:
        auc = 1.0 if (y_true_arr[0] == 1) else 1.0
        best_threshold = float(np.median(y_score_arr))
        y_pred = (y_score_arr >= best_threshold).astype(int)
        cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * precision * recall / (precision + recall + 1e-8)) if (precision + recall) > 0 else 0.0
        return {
            "image_roc_auc": float(auc),
            "best_f1": f1,
            "best_threshold": best_threshold,
            "precision": precision,
            "recall": recall,
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        }

    auc = float(roc_auc_score(y_true_arr, y_score_arr))
    precisions, recalls, thresholds = precision_recall_curve(y_true_arr, y_score_arr)

    f1_scores = (2 * precisions * recalls) / (precisions + recalls + 1e-8)
    best_idx = int(np.argmax(f1_scores))
    best_f1 = float(f1_scores[best_idx])

    if len(thresholds) == 0:
        best_threshold = float(np.median(y_score_arr))
    elif best_idx < len(thresholds):
        best_threshold = float(thresholds[best_idx])
    else:
        best_threshold = float(thresholds[-1])

    y_pred = (y_score_arr >= best_threshold).astype(int)
    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    return {
        "image_roc_auc": auc,
        "best_f1": best_f1,
        "best_threshold": best_threshold,
        "precision": float(precisions[best_idx]),
        "recall": float(recalls[best_idx]),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def compute_pixel_metrics(
    gt_masks: List[Union[np.ndarray, "torch.Tensor"]],
    anomaly_maps: List[Union[np.ndarray, "torch.Tensor"]],
) -> Dict[str, float]:
    """
    Computes pixel-level localization metrics: Pixel ROC-AUC.
    Supports memory-efficient deterministic subsampling for large tensors.
    """
    if len(gt_masks) == 0 or len(anomaly_maps) == 0:
        return {"pixel_roc_auc": 1.0}

    flat_gt_parts = []
    for m in gt_masks:
        arr = m.detach().cpu().numpy() if hasattr(m, "detach") else np.asarray(m)
        flat_gt_parts.append((arr > 0).astype(int).flatten())
    flat_gt = np.concatenate(flat_gt_parts)

    flat_score_parts = []
    for a in anomaly_maps:
        arr = a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)
        flat_score_parts.append(arr.flatten())
    flat_scores = np.concatenate(flat_score_parts)

    if len(np.unique(flat_gt)) < 2:
        return {"pixel_roc_auc": 1.0}

    # Memory-efficient deterministic uniform subsampling if exceeding 10M elements
    if len(flat_gt) > 10_000_000:
        step = max(1, len(flat_gt) // 10_000_000)
        flat_gt_sub = flat_gt[::step]
        flat_scores_sub = flat_scores[::step]
        if len(np.unique(flat_gt_sub)) == 2:
            flat_gt = flat_gt_sub
            flat_scores = flat_scores_sub

    pixel_auc = float(roc_auc_score(flat_gt, flat_scores))
    return {"pixel_roc_auc": pixel_auc}


def compute_bayesian_cost_optimal_threshold(
    y_true: Union[np.ndarray, List],
    y_score: Union[np.ndarray, List],
    cost_fp: float = 1.0,
    cost_fn: float = 10.0,
    num_thresholds: int = 250,
) -> Tuple[float, float, Dict]:
    """
    Bayesian Decision Theory (Duda, Chapter 2):
    Minimizes expected risk under asymmetric manufacturing misclassification costs:
    R(tau) = Cost_FP * FP(tau) + Cost_FN * FN(tau)
    where Cost_FN >> Cost_FP (an escaped defect incurs orders of magnitude higher loss).
    """
    y_true_arr = (np.asarray(y_true) > 0).astype(int)
    y_score_arr = np.asarray(y_score, dtype=float)

    if len(y_score_arr) == 0:
        return 0.5, 0.0, {"threshold": 0.5, "total_cost": 0.0, "fp": 0, "fn": 0, "tp": 0, "tn": 0}

    min_s = float(np.min(y_score_arr))
    max_s = float(np.max(y_score_arr))

    if min_s == max_s:
        thresholds = np.array([min_s])
    else:
        thresholds = np.linspace(min_s, max_s, num_thresholds)

    best_cost = float("inf")
    best_tau = float(thresholds[0])
    best_details = {}

    n_pos = int(np.sum(y_true_arr == 1))
    n_neg = int(np.sum(y_true_arr == 0))

    for tau in thresholds:
        pred_pos = y_score_arr >= tau
        tp = int(np.sum(pred_pos & (y_true_arr == 1)))
        fp = int(np.sum(pred_pos & (y_true_arr == 0)))
        fn = n_pos - tp
        tn = n_neg - fp
        cost = float(cost_fp * fp + cost_fn * fn)

        if cost < best_cost:
            best_cost = cost
            best_tau = float(tau)
            best_details = {
                "threshold": best_tau,
                "total_cost": best_cost,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "tn": tn,
            }

    return best_tau, best_cost, best_details


def compute_unsupervised_quantile_threshold(
    nominal_scores: Union[np.ndarray, List], quantile: float = 0.995
) -> float:
    """
    Industrial Zero-Leakage Calibration:
    Computes decision threshold from conforming nominal samples alone:
    tau = Quantile_{1 - alpha}(S_nominal), setting an upper bound on acceptable
    factory overkill (false alarm) rate.
    """
    scores = np.asarray(nominal_scores, dtype=float)
    if len(scores) == 0:
        return 0.0
    q = quantile / 100.0 if quantile > 1.0 else quantile
    q = float(np.clip(q, 0.0, 1.0))
    return float(np.percentile(scores, q * 100.0))


def compute_pro_score(
    gt_masks: List[Union[np.ndarray, "torch.Tensor"]],
    anomaly_maps: List[Union[np.ndarray, "torch.Tensor"]],
    max_fpr: float = 0.3,
    num_thresholds: int = 200,
) -> float:
    """
    Computes Per-Region Overlap (PRO) curve metric (Bergmann et al., 2020).
    Evaluates defect segmentation quality normalized per connected ground-truth
    component, eliminating bias towards large anomaly masks.
    """
    if len(gt_masks) == 0 or len(anomaly_maps) == 0:
        return 1.0

    total_components = 0
    labeled_masks = []
    for mask in gt_masks:
        m_np = mask.detach().cpu().numpy() if hasattr(mask, "detach") else np.asarray(mask)
        m_bin = (np.squeeze(m_np) > 0).astype(np.uint8)
        labeled, n_components = label(m_bin)
        if n_components > 0:
            labeled_with_offset = np.where(labeled > 0, labeled + total_components, 0)
            total_components += n_components
        else:
            labeled_with_offset = labeled
        labeled_masks.append(labeled_with_offset)

    if total_components == 0:
        return 1.0

    flat_components = np.concatenate([m.flatten() for m in labeled_masks])
    flat_gt = flat_components > 0

    flat_score_parts = []
    for a in anomaly_maps:
        a_np = a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)
        flat_score_parts.append(np.squeeze(a_np).flatten())
    flat_scores = np.concatenate(flat_score_parts)

    nominal_pixels = ~flat_gt
    n_nom = int(np.sum(nominal_pixels))
    if n_nom == 0:
        return 1.0

    comp_sizes = np.bincount(flat_components)[1:]

    s_min, s_max = float(flat_scores.min()), float(flat_scores.max())
    if s_min == s_max:
        thresholds = np.array([s_min])
    else:
        thresholds = np.linspace(s_min, s_max, num_thresholds)

    pro_list, fpr_list = [], []

    for tau in thresholds:
        pred = flat_scores >= tau
        fpr = float(np.sum(pred & nominal_pixels) / (n_nom + 1e-8))
        if fpr > max_fpr:
            continue

        pred_comp_labels = flat_components[pred]
        intersect_counts = np.bincount(pred_comp_labels, minlength=total_components + 1)[1:]
        overlaps = intersect_counts / comp_sizes
        pro_list.append(float(np.mean(overlaps)))
        fpr_list.append(fpr)

    if len(fpr_list) == 0:
        return 0.0

    order = np.argsort(fpr_list)
    fpr_arr = np.array(fpr_list)[order]
    pro_arr = np.array(pro_list)[order]

    # Ensure curve integration starts at FPR=0.0 and ends at max_fpr
    if fpr_arr[0] > 0.0:
        fpr_arr = np.insert(fpr_arr, 0, 0.0)
        pro_arr = np.insert(pro_arr, 0, 0.0)

    if fpr_arr[-1] < max_fpr:
        pro_at_max = float(np.interp(max_fpr, fpr_arr, pro_arr))
        fpr_arr = np.append(fpr_arr, max_fpr)
        pro_arr = np.append(pro_arr, pro_at_max)

    if len(fpr_arr) < 2:
        return 0.0

    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    return float(trapz_fn(pro_arr, fpr_arr) / max_fpr)
