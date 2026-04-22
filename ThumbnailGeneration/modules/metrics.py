"""LPIPS, CLIP-Score, CLIP-IQA metrics."""

import torch
from PIL import Image

METRIC_KEYS = ("lpips", "lpips_mean", "clip_score", "clip_iqa_input", "clip_iqa_output")


def load_metrics(device: str):
    import lpips
    from transformers import CLIPModel, CLIPProcessor

    try:
        from torchmetrics.multimodal import CLIPImageQualityAssessment
    except ImportError:
        from torchmetrics.image import CLIPImageQualityAssessment

    lpips_fn = lpips.LPIPS(net="alex").to(device)
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    clip_iqa_fn = CLIPImageQualityAssessment(prompts=("quality",)).to(device)
    return lpips_fn, (clip_model, clip_processor), clip_iqa_fn


def compute_metrics(
    source: Image.Image,
    generated: Image.Image,
    text: str | None,
    lpips_fn,
    clip_score_fn,
    clip_iqa_fn,
    device: str,
    all_sources: list[Image.Image] | None = None,
) -> dict:
    import torchvision.transforms.functional as TF

    generated_resized = generated.resize(source.size, Image.LANCZOS)
    source_tensor = TF.to_tensor(source).unsqueeze(0).to(device) * 2 - 1
    generated_tensor = TF.to_tensor(generated_resized).unsqueeze(0).to(device) * 2 - 1
    lpips_val = lpips_fn(source_tensor, generated_tensor).item()

    lpips_mean = None
    if all_sources:
        lpips_values = []
        for src in all_sources:
            resized = generated.resize(src.size, Image.LANCZOS)
            src_t = TF.to_tensor(src).unsqueeze(0).to(device) * 2 - 1
            gen_t = TF.to_tensor(resized).unsqueeze(0).to(device) * 2 - 1
            lpips_values.append(lpips_fn(src_t, gen_t).item())
        lpips_mean = sum(lpips_values) / len(lpips_values)

    clip_score_val = None
    if text:
        clip_model, clip_processor = clip_score_fn
        inputs = clip_processor(
            text=[text], images=[generated], return_tensors="pt", padding=True,
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            outputs = clip_model(**inputs)
        image_embeds = outputs.image_embeds
        text_embeds = outputs.text_embeds
        image_embeds = image_embeds / image_embeds.norm(p=2, dim=-1, keepdim=True)
        text_embeds = text_embeds / text_embeds.norm(p=2, dim=-1, keepdim=True)
        clip_score_val = torch.clamp((image_embeds * text_embeds).sum(dim=-1), 0.0, 1.0).item()

    def compute_clip_iqa(image: Image.Image) -> float:
        image_tensor = TF.to_tensor(image).unsqueeze(0).to(device)
        clip_iqa_fn.update(image_tensor)
        score = clip_iqa_fn.compute().item()
        clip_iqa_fn.reset()
        return score

    return {
        "lpips": lpips_val,
        "lpips_mean": lpips_mean,
        "clip_score": clip_score_val,
        "clip_iqa_input": compute_clip_iqa(source),
        "clip_iqa_output": compute_clip_iqa(generated),
    }


def summarize_metrics(records: list[dict]) -> dict:
    summary = {}
    for key in METRIC_KEYS:
        values = [record[key] for record in records if record[key] is not None]
        summary[key] = (sum(values) / len(values)) if values else None
    return summary


def format_metric(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"
