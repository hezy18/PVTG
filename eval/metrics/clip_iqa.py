"""CLIP-IQA quality score via torchmetrics."""

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor


def load(device: str):
    try:
        from torchmetrics.multimodal import CLIPImageQualityAssessment
    except ImportError:
        from torchmetrics.image import CLIPImageQualityAssessment
    return CLIPImageQualityAssessment(prompts=(("A clean frame.", "A cluttered frame."),)).to(device)


def _as_score_list(batch_scores) -> list[float]:
    if isinstance(batch_scores, dict):
        batch_scores = next(iter(batch_scores.values()))
    if isinstance(batch_scores, torch.Tensor):
        return batch_scores.detach().cpu().reshape(-1).tolist()
    return [float(batch_scores)]


def score_images(model, image_paths: list, device: str, batch_size: int = 64) -> list[float]:
    """Score images in batches without changing per-image CLIP-IQA outputs."""
    scores = []
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i + batch_size]
        tensors = []
        for path in batch_paths:
            with Image.open(path) as img:
                tensors.append(to_tensor(img.convert("RGB")))

        # Preserve exact inputs by only stacking images with identical tensor shapes.
        grouped_by_shape: dict[tuple[int, ...], list[tuple[int, torch.Tensor]]] = {}
        for idx, tensor in enumerate(tensors):
            grouped_by_shape.setdefault(tuple(tensor.shape), []).append((idx, tensor))

        batch_scores = [0.0] * len(batch_paths)
        for group in grouped_by_shape.values():
            input_tensor = torch.stack([tensor for _, tensor in group]).to(device)
            with torch.inference_mode():
                model.update(input_tensor)
                group_scores = _as_score_list(model.compute())
                model.reset()
            for (idx, _), score in zip(group, group_scores):
                batch_scores[idx] = float(score)

        scores.extend(batch_scores)
    return scores
