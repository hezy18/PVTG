"""CLIP image-text cosine similarity between edited thumbnails and video captions."""

import torch
from pathlib import Path

from eval.metrics.clip_sim import _encode_images


def _encode_texts(model, processor, texts: list[str], device: str, batch_size: int = 64) -> torch.Tensor:
    """Encode text strings into L2-normalized CLIP text embeddings."""
    all_embeds = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        inputs = processor(text=batch_texts, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model.get_text_features(**inputs)
            if not isinstance(outputs, torch.Tensor):
                outputs = outputs.pooler_output
        embeds = outputs / outputs.norm(p=2, dim=-1, keepdim=True)
        all_embeds.append(embeds)
    return torch.cat(all_embeds, dim=0)


def _get_caption_text(caption) -> str | None:
    """Extract English caption string from either TikTok or YouTube format."""
    if isinstance(caption, list):
        return caption[1] if len(caption) > 1 else caption[0]
    if isinstance(caption, str):
        return caption
    return None


def score_predictions(model_and_processor, predictions: dict[str, str],
                      captions: dict[str, str | list], device: str,
                      batch_size: int = 64) -> list[float]:
    """Compute CLIP cosine similarity between prediction images and their video captions.

    Args:
        predictions: {user_id/vid_id: image_path}
        captions: {vid_id: caption_string_or_list}
    """
    model, processor = model_and_processor

    # Build aligned lists of image paths and caption texts
    keys = []
    image_paths = []
    caption_texts = []
    for key, pred_path in predictions.items():
        if not Path(pred_path).exists():
            continue
        vid_id = key.split("/")[-1]
        caption = captions.get(vid_id)
        if caption is None:
            continue
        text = _get_caption_text(caption)
        if not text:
            continue
        keys.append(key)
        image_paths.append(pred_path)
        caption_texts.append(text)

    if not image_paths:
        return []

    # Encode images and texts
    image_embeds = _encode_images(model, processor, image_paths, device, batch_size)

    # Encode unique captions efficiently
    unique_texts = list(dict.fromkeys(caption_texts))
    unique_embeds = _encode_texts(model, processor, unique_texts, device, batch_size)
    text_embed_map = {t: e for t, e in zip(unique_texts, unique_embeds)}
    text_embeds = torch.stack([text_embed_map[t] for t in caption_texts])

    # Per-pair cosine similarity
    scores = (image_embeds * text_embeds).sum(dim=-1).tolist()
    return scores
