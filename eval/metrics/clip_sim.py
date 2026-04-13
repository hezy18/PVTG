"""CLIP image-image cosine similarity."""

import torch
from PIL import Image


def load(device: str):
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    return model, processor


def _encode_images(model, processor, image_paths: list, device: str, batch_size: int = 64) -> torch.Tensor:
    all_embeds = []
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i + batch_size]
        images = []
        for path in batch_paths:
            with Image.open(path) as img:
                images.append(img.convert("RGB"))
        inputs = processor(images=images, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model.get_image_features(**inputs)
            if not isinstance(outputs, torch.Tensor):
                outputs = outputs.pooler_output
        embeds = outputs / outputs.norm(p=2, dim=-1, keepdim=True)
        all_embeds.append(embeds)
    return torch.cat(all_embeds, dim=0)


def encode_path_map(model_and_processor, image_paths: list[str],
                    device: str, batch_size: int = 64) -> dict[str, torch.Tensor]:
    """Encode unique image paths once and return a per-path embedding cache."""
    if not image_paths:
        return {}

    model, processor = model_and_processor
    unique_paths = list(dict.fromkeys(image_paths))
    embeds = _encode_images(model, processor, unique_paths, device, batch_size)
    return {path: embed for path, embed in zip(unique_paths, embeds)}


def score_pairs(model_and_processor, pred_gt_pairs: list[tuple[str, list[str]]],
                device: str, gt_embed_cache: dict, batch_size: int = 64) -> list[float]:
    """Compute cosine similarity scores for multiple prediction/GT groups in batches."""
    if not pred_gt_pairs:
        return []

    pred_embed_cache = encode_path_map(
        model_and_processor, [pred_path for pred_path, _ in pred_gt_pairs], device, batch_size
    )
    model, processor = model_and_processor
    scores = []

    for pred_path, gt_paths in pred_gt_pairs:
        cache_key = tuple(sorted(gt_paths))
        if cache_key not in gt_embed_cache:
            gt_embed_cache[cache_key] = _encode_images(model, processor, gt_paths, device, batch_size)
        pred_embed = pred_embed_cache[pred_path].unsqueeze(0)
        gt_embeds = gt_embed_cache[cache_key]
        similarities = (pred_embed @ gt_embeds.T).squeeze(0)
        scores.append(similarities.mean().item())

    return scores


def score_pair(model_and_processor, pred_path: str, gt_paths: list[str],
               device: str, gt_embed_cache: dict, batch_size: int = 64) -> float:
    """Compute max cosine similarity between predicted thumbnail and GT frames."""
    return score_pairs(
        model_and_processor, [(pred_path, gt_paths)], device, gt_embed_cache, batch_size
    )[0]
