"""LPIPS perceptual distance metric using AlexNet backbone."""

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor, resize


def load(device: str):
    import lpips
    return lpips.LPIPS(net="alex").to(device).eval()


def score_frames(lpips_fn, pred_paths: list[str], gt_paths: list[str],
                 device: str) -> float:
    """Avg LPIPS between each pred frame and each GT frame.

    Resizes pred to match GT size for fair comparison.
    Returns mean LPIPS distance (lower = more similar).
    """
    if not pred_paths or not gt_paths:
        return float("nan")

    scores = []
    for pred_path in pred_paths:
        pred_img = Image.open(pred_path).convert("RGB")
        for gt_path in gt_paths:
            gt_img = Image.open(gt_path).convert("RGB")
            gt_tensor = to_tensor(gt_img).unsqueeze(0).to(device)
            # Resize pred to GT dimensions
            h, w = gt_tensor.shape[2], gt_tensor.shape[3]
            pred_tensor = to_tensor(pred_img).unsqueeze(0).to(device)
            pred_tensor = resize(pred_tensor, [h, w], antialias=True)
            # LPIPS expects [-1, 1]
            pred_tensor = pred_tensor * 2 - 1
            gt_tensor = gt_tensor * 2 - 1
            with torch.no_grad():
                d = lpips_fn(pred_tensor, gt_tensor)
            scores.append(d.item())

    return sum(scores) / len(scores) if scores else float("nan")
