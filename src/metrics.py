import numpy as np
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score, precision_recall_curve, confusion_matrix
from typing import Dict, Tuple, List, Union


def compute_image_metrics(
    y_true: Union[np.ndarray, List], y_score: Union[np.ndarray, List]
) -> Dict[str, float]:
    """
    Computes image-level binary detection metrics:
    ROC-AUC, Precision, Recall, F1-Score, and F1-optimal operating threshold.
    Returns NaN for ROC-AUC when fewer than two classes are present.
    """
    y_true_arr = (np.asarray(y_true) > 0).astype(int)
    y_score_arr = np.asarray(y_score, dtype=float)

    if len(y_true_arr) == 0:
        return {
            "image_roc_auc": float("nan"),
            "best_f1": 0.0,
            "best_threshold": 0.5,
            "precision": 0.0,
            "recall": 0.0,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "tp": 0,
        }

    if len(np.unique(y_true_arr)) < 2:
        best_threshold = float(np.median(y_score_arr))
        y_pred = (y_score_arr >= best_threshold).astype(int)
        cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * precision * recall / (precision + recall + 1e-8)) if (precision + recall) > 0 else 0.0
        return {
            "image_roc_auc": float("nan"),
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
    Uses deterministic random subsampling (seed=42) when >10M pixels.
    """
    if len(gt_masks) == 0 or len(anomaly_maps) == 0:
        return {"pixel_roc_auc": float("nan")}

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
        return {"pixel_roc_auc": float("nan")}

    if len(flat_gt) > 10_000_000:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(flat_gt), size=10_000_000, replace=False)
        flat_gt_sub = flat_gt[idx]
        flat_scores_sub = flat_scores[idx]
        if len(np.unique(flat_gt_sub)) == 2:
            flat_gt = flat_gt_sub
            flat_scores = flat_scores_sub

    pixel_auc = float(roc_auc_score(flat_gt, flat_scores))
    return {"pixel_roc_auc": pixel_auc}


def compute_bayesian_cost_optimal_threshold(
    y_true: Union[np.ndarray, List],
    y_score: Union[np.ndarray, List],
    cost_fp: float = 1.0,
    cost_fn: float = 100.0,
    pi_0: float = 0.98,
    pi_1: float = 0.02,
    num_thresholds: int = 250,
) -> Tuple[float, float, Dict]:
    """
    Bayesian Decision Theory (Duda et al., Chapter 2):
    Minimizes expected factory risk under realistic manufacturing class priors
    (pi_0=0.98 conforming, pi_1=0.02 defective) and asymmetric misclassification costs:
        R_factory(tau) = C_FP * pi_0 * FPR(tau) + C_FN * pi_1 * FNR(tau)
    Default C_FN=100.0 yields effective escape penalty C_FN*pi_1 = 2.00 > C_FP*pi_0 = 0.98.
    """
    y_true_arr = (np.asarray(y_true) > 0).astype(int)
    y_score_arr = np.asarray(y_score, dtype=float)

    if len(y_score_arr) == 0:
        return 0.5, 0.0, {"threshold": 0.5, "total_cost": 0.0, "fp": 0, "fn": 0, "tp": 0, "tn": 0, "fpr": 0.0, "fnr": 0.0}

    min_s = float(np.min(y_score_arr))
    max_s = float(np.max(y_score_arr))
    thresholds = np.array([min_s]) if min_s == max_s else np.linspace(min_s, max_s, num_thresholds)

    best_cost = float("inf")
    best_tau = float(thresholds[0])
    best_details = {}

    n_pos = max(1, int(np.sum(y_true_arr == 1)))
    n_neg = max(1, int(np.sum(y_true_arr == 0)))

    for tau in thresholds:
        pred_pos = y_score_arr >= tau
        tp = int(np.sum(pred_pos & (y_true_arr == 1)))
        fp = int(np.sum(pred_pos & (y_true_arr == 0)))
        fn = n_pos - tp
        tn = n_neg - fp

        fpr = fp / n_neg
        fnr = fn / n_pos
        risk = float(cost_fp * pi_0 * fpr + cost_fn * pi_1 * fnr)

        if risk < best_cost:
            best_cost = risk
            best_tau = float(tau)
            best_details = {
                "threshold": best_tau,
                "total_cost": best_cost,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "tn": tn,
                "fpr": float(fpr),
                "fnr": float(fnr),
            }

    return best_tau, best_cost, best_details


def compute_unsupervised_quantile_threshold(
    nominal_scores: Union[np.ndarray, List], quantile: float = 0.995
) -> float:
    """
    Industrial Zero-Leakage Calibration:
    Computes decision threshold from conforming nominal samples alone:
    tau = Quantile_{1 - alpha}(S_nominal).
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
    Computes Per-Region Overlap (PRO) curve metric (Bergmann et al., 2020)
    with 8-connectivity component labeling, nominal-quantile threshold sampling,
    exact boundary anchoring at FPR=0.0 and linear interpolation at max_fpr.
    """
    if len(gt_masks) == 0 or len(anomaly_maps) == 0:
        return float("nan")

    structure_8 = np.ones((3, 3), dtype=int)
    total_components = 0
    labeled_masks = []
    for mask in gt_masks:
        m_np = mask.detach().cpu().numpy() if hasattr(mask, "detach") else np.asarray(mask)
        m_bin = (np.squeeze(m_np) > 0).astype(np.uint8)
        labeled, n_components = label(m_bin, structure=structure_8)
        if n_components > 0:
            labeled_with_offset = np.where(labeled > 0, labeled + total_components, 0)
            total_components += n_components
        else:
            labeled_with_offset = labeled
        labeled_masks.append(labeled_with_offset)

    if total_components == 0:
        return float("nan")

    flat_components = np.concatenate([m.flatten() for m in labeled_masks])
    flat_gt = flat_components > 0

    flat_score_parts = []
    for a in anomaly_maps:
        a_np = a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)
        flat_score_parts.append(np.squeeze(a_np).flatten())
    flat_scores = np.concatenate(flat_score_parts)

    nominal_pixels = ~flat_gt
    nominal_scores = flat_scores[nominal_pixels]
    n_nom = len(nominal_scores)
    if n_nom == 0:
        return float("nan")

    comp_sizes = np.bincount(flat_components)[1:]

    s_min, s_max = float(flat_scores.min()), float(flat_scores.max())
    if s_min == s_max:
        thresholds = np.array([s_min])
    else:
        # Dense quantile sampling across the [0, max_fpr] nominal operating window + linear grid
        q_nom = np.quantile(nominal_scores, np.linspace(max(0.0, 1.0 - max_fpr - 0.02), 1.0, num_thresholds))
        lin_grid = np.linspace(s_min, s_max, max(50, num_thresholds // 2))
        thresholds = np.unique(np.concatenate([q_nom, lin_grid]))[::-1]

    pro_list, fpr_list = [], []
    first_above_max = None  # Lowest FPR point strictly above max_fpr for exact linear interpolation

    for tau in thresholds:
        pred = flat_scores >= tau
        fpr = float(np.sum(pred & nominal_pixels) / n_nom)
        pred_comp_labels = flat_components[pred]
        intersect_counts = np.bincount(pred_comp_labels, minlength=total_components + 1)[1:]
        pro = float(np.mean(intersect_counts / comp_sizes))

        if fpr > max_fpr:
            if first_above_max is None or fpr < first_above_max[0]:
                first_above_max = (fpr, pro)
            continue

        pro_list.append(pro)
        fpr_list.append(fpr)

    if len(fpr_list) == 0:
        return 0.0

    order = np.argsort(fpr_list, kind="stable")
    fpr_arr = np.array(fpr_list)[order]
    pro_arr = np.array(pro_list)[order]

    # For identical FPR values, keep maximal PRO to form the upper envelope
    if fpr_arr[0] > 0.0:
        fpr_arr = np.insert(fpr_arr, 0, 0.0)
        pro_arr = np.insert(pro_arr, 0, 0.0)

    if fpr_arr[-1] < max_fpr:
        if first_above_max is not None and first_above_max[0] > fpr_arr[-1]:
            f_hi, p_hi = first_above_max
            f_lo, p_lo = float(fpr_arr[-1]), float(pro_arr[-1])
            alpha = (max_fpr - f_lo) / (f_hi - f_lo)
            pro_at_max = p_lo + alpha * (p_hi - p_lo)
        else:
            pro_at_max = float(pro_arr[-1])
        fpr_arr = np.append(fpr_arr, max_fpr)
        pro_arr = np.append(pro_arr, pro_at_max)

    if len(fpr_arr) < 2:
        return 0.0

    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    return float(np.clip(trapz_fn(pro_arr, fpr_arr) / max_fpr, 0.0, 1.0))
