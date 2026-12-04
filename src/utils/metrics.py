"""
Performance metrics framework for Landslide Prediction and Segmentation.
Calculates:
- Segmentation Metrics: IoU, Dice Coefficient, Precision, Recall, F1, FNR
- Classification Metrics: Binary Accuracy, ROC-AUC, Precision, Recall, F1, FNR
"""
import numpy as np
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, accuracy_score

def compute_segmentation_metrics(y_true, y_pred, threshold=0.5, smooth=1e-6):
    """
    Computes dense segmentation metrics between ground-truth and predicted probability masks.
    Args:
        y_true: Ground truth binary mask (numpy array or tensor converted to numpy, shape [N, H, W] or [H, W])
        y_pred: Predicted probability mask [0, 1]
        threshold: Binarization cutoff (default: 0.5)
        smooth: Laplace smoothing epsilon
    Returns:
        dict: IoU, Dice, Precision, Recall, F1, FNR (False Negative Rate)
    """
    if hasattr(y_true, 'detach'):
        y_true = y_true.detach().cpu().numpy()
    if hasattr(y_pred, 'detach'):
        y_pred = y_pred.detach().cpu().numpy()

    y_true = (y_true > 0.5).astype(np.float32).flatten()
    y_pred_bin = (y_pred >= threshold).astype(np.float32).flatten()

    intersection = np.sum(y_true * y_pred_bin)
    union = np.sum(y_true) + np.sum(y_pred_bin) - intersection

    iou = (intersection + smooth) / (union + smooth)
    dice = (2.0 * intersection + smooth) / (np.sum(y_true) + np.sum(y_pred_bin) + smooth)

    # True positives, false positives, false negatives
    tp = np.sum((y_true == 1) & (y_pred_bin == 1))
    fp = np.sum((y_true == 0) & (y_pred_bin == 1))
    fn = np.sum((y_true == 1) & (y_pred_bin == 0))
    tn = np.sum((y_true == 0) & (y_pred_bin == 0))

    prec = tp / (tp + fp + smooth)
    rec = tp / (tp + fn + smooth)
    f1 = (2.0 * prec * rec) / (prec + rec + smooth)
    fnr = fn / (fn + tp + smooth)  # False Negative Rate = 1 - Recall (Missed landslides)

    return {
        "IoU": float(iou),
        "Dice": float(dice),
        "Precision": float(prec),
        "Recall": float(rec),
        "F1": float(f1),
        "FNR": float(fnr)
    }

def compute_classification_metrics(y_true, y_prob, threshold=0.5):
    """
    Computes slide-level risk classification metrics.
    Args:
        y_true: Binary ground-truth labels (0 = stable slope, 1 = landslide event)
        y_prob: Predicted risk probabilities in [0, 1]
    """
    if hasattr(y_true, 'detach'):
        y_true = y_true.detach().cpu().numpy()
    if hasattr(y_prob, 'detach'):
        y_prob = y_prob.detach().cpu().numpy()

    y_true = np.asarray(y_true).flatten()
    y_prob = np.asarray(y_prob).flatten()
    y_pred = (y_prob >= threshold).astype(int)

    # In case all labels in batch are of single class
    try:
        auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.5
    except Exception:
        auc = 0.5

    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    fnr = 1.0 - rec

    return {
        "Accuracy": float(acc),
        "ROC-AUC": float(auc),
        "Precision": float(prec),
        "Recall": float(rec),
        "F1": float(f1),
        "FNR": float(fnr)
    }

def format_metrics_table(baseline_metrics, proposed_metrics):
    """
    Generates a markdown comparison table between Baseline and Proposed models.
    """
    header = "| Metric | Baseline (3D-CNN / U-Net) | Proposed (Swin + Temporal Attn) | Improvement (%) |\n"
    divider = "| :--- | :---: | :---: | :---: |\n"
    rows = []
    for k in baseline_metrics:
        if k in proposed_metrics:
            b_val = baseline_metrics[k]
            p_val = proposed_metrics[k]
            if k == "FNR":
                # Lower is better for FNR
                if b_val < 1e-4 and p_val < 1e-4:
                    diff_str = "0.0%"
                elif b_val < 1e-4:
                    diff_str = f"{p_val - b_val:+.4f} (abs)"
                else:
                    diff = ((b_val - p_val) / b_val) * 100
                    diff_str = f"{-diff:+.1f}% (Misses)"
            else:
                if b_val < 1e-4:
                    diff_str = f"{p_val - b_val:+.4f} (abs)" if p_val != b_val else "0.0%"
                else:
                    diff = ((p_val - b_val) / b_val) * 100
                    diff_str = f"{diff:+.1f}%"
            rows.append(f"| **{k}** | {b_val:.4f} | **{p_val:.4f}** | {diff_str} |\n")
    return header + divider + "".join(rows)
