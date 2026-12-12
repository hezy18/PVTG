import numpy as np
from sklearn.metrics import average_precision_score


def _valid_pairs(preds, labels):
    if len(preds) != len(labels):
        raise ValueError("preds and labels must have equal lengths")
    for pred, label in zip(preds, labels):
        p = pred.detach().cpu().numpy() if hasattr(pred, "detach") else np.asarray(pred)
        y = label.detach().cpu().numpy() if hasattr(label, "detach") else np.asarray(label)
        if p.ndim != 1 or y.shape != p.shape:
            raise ValueError("each prediction and label must be matching one-dimensional arrays")
        if p.size and np.any(y > 0):
            yield p, y > 0


def compute_map(preds, labels):
    aps = [average_precision_score(y, p) for p, y in _valid_pairs(preds, labels)]
    return float(np.mean(aps)) if aps else 0.0


def compute_recall(preds, labels, Ks=(1, 3, 5, 10)):
    recalls = {k: [] for k in Ks}
    for p, y in _valid_pairs(preds, labels):
        order = np.argsort(-p, kind="stable")
        num_gt = int(y.sum())
        for k in Ks:
            recalls[k].append(float(y[order[:k]].sum()) / num_gt)
    return {k: float(np.mean(values)) if values else 0.0 for k, values in recalls.items()}


def compute_nmsd(preds, labels, majority_ratio=0.5):
    values = []
    for p, y in _valid_pairs(preds, labels):
        order = np.argsort(-p, kind="stable")
        num_gt = int(y.sum())
        relevant_ranks = np.flatnonzero(y[order]) + 1
        ideal_ranks = np.arange(1, num_gt + 1)
        max_displacement = len(y) - num_gt
        if max_displacement == 0:
            values.append(0.0)
        else:
            displacement = relevant_ranks - ideal_ranks
            values.append(float(np.mean(displacement ** 2)) / max_displacement ** 2)
    return float(np.mean(values)) if values else 0.0


def eval_metrics(preds, labels):
    return compute_map(preds, labels), compute_recall(preds, labels), compute_nmsd(preds, labels)
