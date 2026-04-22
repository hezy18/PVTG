"""MUSIQ image quality score via pyiqa."""

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor


def load(device: str):
    import pyiqa
    return pyiqa.create_metric("musiq", device=device)


def score_images(model, image_paths: list, device: str, batch_size: int = 32) -> list[float]:
    """Score images individually (varying sizes prevent batching)."""
    scores = []
    for p in image_paths:
        img = Image.open(p).convert("RGB")
        tensor = to_tensor(img).unsqueeze(0).to(device)
        with torch.no_grad():
            score = model(tensor)
        scores.append(score.item())
    return scores
