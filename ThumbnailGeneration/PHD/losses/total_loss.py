import torch
import torch.nn.functional as F


def my_sigmoid_focal_loss(pred, targets, alpha, gamma, reduction="mean", exposure_prob=None, mask=None):
    if pred.shape != targets.shape:
        raise ValueError("pred and targets must have the same shape")
    if mask is not None and mask.shape != pred.shape:
        raise ValueError("mask must have the same shape as pred")
    valid = torch.ones_like(pred, dtype=torch.bool) if mask is None else mask.bool()
    logits = pred.masked_fill(~valid, 0.0)
    targets = targets.to(dtype=pred.dtype).masked_fill(~valid, 0.0)
    probabilities = torch.sigmoid(logits)
    if exposure_prob is not None:
        probabilities = probabilities * torch.as_tensor(
            exposure_prob, device=pred.device, dtype=pred.dtype
        )
    ce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = probabilities * targets + (1.0 - probabilities) * (1.0 - targets)
    loss = ce_loss * (1.0 - p_t).pow(gamma)
    if alpha >= 0:
        alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
        loss = alpha_t * loss
    loss = loss.masked_fill(~valid, 0.0)
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    if reduction == "mean":
        return loss.sum() / valid.sum().clamp_min(1)
    raise ValueError("reduction must be none, mean, or sum")


def total_loss(pred, target, mask, cfg):
    unsupported = ("w_interestCE", "w_interestKL", "w_interestBPR")
    if any(cfg.loss.get(key, 0.0) != 0.0 for key in unsupported):
        raise ValueError("Stage 1 uses focal loss; CE, KL, and BPR weights must be zero")
    return cfg.loss.get("w_focalLoss", 1.0) * my_sigmoid_focal_loss(
        pred,
        target,
        alpha=cfg.loss["focal_alpha"],
        gamma=cfg.loss["focal_gamma"],
        mask=mask,
    )
