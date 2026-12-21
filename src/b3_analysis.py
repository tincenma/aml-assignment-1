import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import balanced_accuracy_score, recall_score, confusion_matrix

GTSRB_CLASS_NAMES = {
    0: "Speed limit (20)", 1: "Speed limit (30)", 2: "Speed limit (50)",
    3: "Speed limit (60)", 4: "Speed limit (70)", 5: "Speed limit (80)",
    6: "End speed limit (80)", 7: "Speed limit (100)", 8: "Speed limit (120)",
    9: "No passing", 10: "No passing (>3.5t)", 11: "Right-of-way next",
    12: "Priority road", 13: "Yield", 14: "Stop", 15: "No vehicles",
    16: "Vehicles >3.5t prohib.", 17: "No entry", 18: "General caution",
    19: "Dangerous curve left", 20: "Dangerous curve right", 21: "Double curve",
    22: "Bumpy road", 23: "Slippery road", 24: "Road narrows right",
    25: "Road work", 26: "Traffic signals", 27: "Pedestrians",
    28: "Children crossing", 29: "Bicycles crossing", 30: "Beware of ice/snow",
    31: "Wild animals crossing", 32: "End speed/passing limits",
    33: "Turn right ahead", 34: "Turn left ahead", 35: "Ahead only",
    36: "Go straight or right", 37: "Go straight or left", 38: "Keep right",
    39: "Keep left", 40: "Roundabout mandatory", 41: "End of no passing",
    42: "End no passing (>3.5t)",
}


def compute_class_weights(y_train: np.ndarray, num_classes: int = 43, power: float = 0.5) -> np.ndarray:
    """
    Smoothed inverse-frequency class weights: w_c proportional to (N / n_c)^power.
    power=0.5 (square-root weighting) boosts rare classes without hurting common-class precision.
    """
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
    weights = (counts.sum() / np.maximum(counts, 1.0)) ** power
    weights /= weights.mean()
    return weights.astype(np.float32)


def imbalance_report(
    y_train: np.ndarray,
    y_true: np.ndarray,
    preds_plain: np.ndarray,
    preds_weighted: np.ndarray,
    num_classes: int = 43,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare unweighted vs class-weighted models on overall, balanced, 5 rarest, and 5 weakest recalls."""
    train_counts = np.bincount(y_train, minlength=num_classes)
    rarest5 = np.argsort(train_counts, kind="stable")[:5]

    rec_plain = recall_score(y_true, preds_plain, labels=np.arange(num_classes), average=None, zero_division=0)
    rec_weighted = recall_score(y_true, preds_weighted, labels=np.arange(num_classes), average=None, zero_division=0)
    weakest5 = np.argsort(rec_plain)[:5]

    summary = pd.DataFrame([
        {
            "Metric": "Overall Accuracy (%)",
            "Without Imbalance Handling": round(float(np.mean(preds_plain == y_true)) * 100, 2),
            "With Class-Weighted Loss": round(float(np.mean(preds_weighted == y_true)) * 100, 2),
        },
        {
            "Metric": "Balanced Accuracy (%)",
            "Without Imbalance Handling": round(float(balanced_accuracy_score(y_true, preds_plain)) * 100, 2),
            "With Class-Weighted Loss": round(float(balanced_accuracy_score(y_true, preds_weighted)) * 100, 2),
        },
        {
            "Metric": "Mean Recall — 5 Rarest Classes (%)",
            "Without Imbalance Handling": round(float(np.mean(rec_plain[rarest5])) * 100, 2),
            "With Class-Weighted Loss": round(float(np.mean(rec_weighted[rarest5])) * 100, 2),
        },
        {
            "Metric": "Mean Recall — 5 Weakest Classes (%)",
            "Without Imbalance Handling": round(float(np.mean(rec_plain[weakest5])) * 100, 2),
            "With Class-Weighted Loss": round(float(np.mean(rec_weighted[weakest5])) * 100, 2),
        },
    ])

    rows = []
    for group_name, cls_list in [("5 Rarest (by train count)", rarest5), ("5 Weakest (by baseline recall)", weakest5)]:
        for c in cls_list:
            rows.append({
                "Group": group_name,
                "Class ID": int(c),
                "Sign Name": GTSRB_CLASS_NAMES[int(c)],
                "Train Count": int(train_counts[c]),
                "Eval Count": int(np.sum(y_true == c)),
                "Recall Plain (%)": round(float(rec_plain[c]) * 100, 2),
                "Recall Weighted (%)": round(float(rec_weighted[c]) * 100, 2),
                "Delta (pp)": round(float(rec_weighted[c] - rec_plain[c]) * 100, 2),
            })
    details = pd.DataFrame(rows)
    return summary, details


def plot_confusion_and_top_errors(
    X_images_uint8: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title_prefix: str = "B3 Model",
) -> list[tuple[int, int, int]]:
    """Plot row-normalized 43x43 confusion matrix and up to 10 images for each of the top 2 confusions."""
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(43))
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-Normalized Recall / Error Rate")
    ax.set_title(f"{title_prefix}: 43×43 Normalized Confusion Matrix")
    ax.set_xlabel("Predicted Class ID")
    ax.set_ylabel("True Class ID")
    ax.set_xticks(range(0, 43, 2))
    ax.set_yticks(range(0, 43, 2))
    plt.tight_layout()
    plt.show()

    # Find top-2 off-diagonal confusion pairs (true_cls, pred_cls)
    cm_off = cm.copy()
    np.fill_diagonal(cm_off, 0)
    flat_order = np.argsort(cm_off.ravel())[::-1]
    top_pairs = []
    for idx in flat_order[:2]:
        t_cls, p_cls = divmod(int(idx), 43)
        cnt = int(cm_off[t_cls, p_cls])
        top_pairs.append((t_cls, p_cls, cnt))

    for rank, (t_cls, p_cls, cnt) in enumerate(top_pairs, start=1):
        err_idx = np.flatnonzero((y_true == t_cls) & (y_pred == p_cls))
        n_show = min(10, len(err_idx))
        fig, axes = plt.subplots(2, 5, figsize=(11, 4.8))
        fig.suptitle(
            f"Top-{rank} Confusion ({cnt} errors): True = [{t_cls}] {GTSRB_CLASS_NAMES[t_cls]} "
            f"→ Pred = [{p_cls}] {GTSRB_CLASS_NAMES[p_cls]}",
            fontsize=11,
        )
        for i, ax in enumerate(axes.ravel()):
            ax.axis("off")
            if i < n_show:
                ax.imshow(X_images_uint8[err_idx[i]])
                ax.set_title(f"idx={err_idx[i]}", fontsize=8)
        plt.tight_layout()
        plt.show()

    return top_pairs