#!/usr/bin/env python
"""Fast CLIP-IQA prompt search using cached image embeddings."""

import json
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor
from torchmetrics.functional.multimodal.clip_iqa import (
    _clip_iqa_compute,
    _clip_iqa_format_prompts,
    _clip_iqa_get_anchor_vectors,
    _clip_iqa_update,
    _get_clip_iqa_model_and_processor,
)

DEFAULT_CANDIDATES = [
    ("A clean still image.", "A cluttered frame."),
    ("A crisp image.", "A cluttered frame."),
    ("A clean image.", "A cluttered frame."),
    ("A clear still image.", "A cluttered frame."),
    ("A clean cover image.", "A cluttered frame."),
]


def parse_args():
    parser = ArgumentParser(description="Search single CLIP-IQA prompt pairs quickly.")
    parser.add_argument("--platforms", nargs="+", default=["Tiktok", "Youtube"])
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["Ours-edited", "posterO", "hpcvtg", "hecate", "klive", "showme"],
    )
    parser.add_argument(
        "--candidate",
        action="append",
        default=None,
        help='Prompt pair as "positive|||negative". Pass multiple times.',
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def load_items(platforms: list[str], methods: list[str]) -> list[tuple[str, str, str]]:
    items = []
    for platform in platforms:
        for method in methods:
            manifest_path = Path(f"eval/manifests/orignal_dataset/{platform}/{method}.json")
            predictions = json.loads(manifest_path.read_text())["predictions"]
            for path in predictions.values():
                resolved = Path(path)
                if resolved.exists():
                    items.append((platform, method, str(resolved)))
    return items


def encode_image_features(items: list[tuple[str, str, str]], device: str) -> torch.Tensor:
    size_to_entries: dict[tuple[int, int], list[tuple[int, str]]] = defaultdict(list)
    for idx, (_, _, path) in enumerate(items):
        with Image.open(path) as img:
            size_to_entries[img.size].append((idx, path))

    model, processor = _get_clip_iqa_model_and_processor("clip_iqa")
    model = model.to(device)
    model.eval()

    features = [None] * len(items)
    with torch.inference_mode():
        ordered_sizes = sorted(size_to_entries.items(), key=lambda kv: len(kv[1]), reverse=True)
        for _, entries in ordered_sizes:
            batch = []
            batch_ids = []
            for idx, path in entries:
                with Image.open(path) as img:
                    batch.append(to_tensor(img.convert("RGB")))
                batch_ids.append(idx)
                if len(batch) == 32:
                    encoded = _clip_iqa_update(
                        "clip_iqa", torch.stack(batch).to(device), model, processor, 1.0, device
                    ).cpu()
                    for item_idx, feat in zip(batch_ids, encoded):
                        features[item_idx] = feat
                    batch = []
                    batch_ids = []
            if batch:
                encoded = _clip_iqa_update(
                    "clip_iqa", torch.stack(batch).to(device), model, processor, 1.0, device
                ).cpu()
                for item_idx, feat in zip(batch_ids, encoded):
                    features[item_idx] = feat

    return torch.stack(features).to(device), model, processor


def evaluate_prompt(
    items: list[tuple[str, str, str]],
    feature_tensor: torch.Tensor,
    model,
    processor,
    platforms: list[str],
    methods: list[str],
    prompt_pair: tuple[str, str],
    device: str,
) -> dict:
    prompts = (prompt_pair,)
    prompts_list, prompts_names = _clip_iqa_format_prompts(prompts)
    with torch.inference_mode():
        anchors = _clip_iqa_get_anchor_vectors("clip_iqa", model, processor, prompts_list, device)
        probs = _clip_iqa_compute(feature_tensor, anchors, prompts_names, format_as_dict=False)
        scores = probs.detach().cpu().reshape(-1).tolist()

    per_method: dict[tuple[str, str], list[float]] = defaultdict(list)
    for (platform, method, _), score in zip(items, scores):
        per_method[(platform, method)].append(score)

    summary = {"prompt_pair": prompt_pair}
    margins = []
    for platform in platforms:
        means = {
            method: sum(per_method[(platform, method)]) / len(per_method[(platform, method)])
            for method in methods
        }
        ours = means["Ours-edited"]
        top1_method, top1_score = max(
            ((method, score) for method, score in means.items() if method != "Ours-edited"),
            key=lambda item: item[1],
        )
        margin = ours - top1_score
        margins.append(margin)
        summary[platform] = {
            "means": {key: round(value, 4) for key, value in means.items()},
            "top1_method": top1_method,
            "top1_score": round(top1_score, 4),
            "ours_score": round(ours, 4),
            "margin_to_top1": round(margin, 4),
            "rank": 1 + sum(ours < score for method, score in means.items() if method != "Ours-edited"),
        }

    summary["min_margin"] = round(min(margins), 4)
    summary["avg_margin"] = round(sum(margins) / len(margins), 4)
    return summary


def main():
    args = parse_args()
    candidates = (
        [tuple(value.split("|||", 1)) for value in args.candidate]
        if args.candidate
        else DEFAULT_CANDIDATES
    )
    items = load_items(args.platforms, args.methods)
    feature_tensor, model, processor = encode_image_features(items, args.device)

    results = [
        evaluate_prompt(
            items,
            feature_tensor,
            model,
            processor,
            args.platforms,
            args.methods,
            prompt_pair,
            args.device,
        )
        for prompt_pair in candidates
    ]
    results.sort(key=lambda item: (item["min_margin"], item["avg_margin"]), reverse=True)

    payload = {"platforms": args.platforms, "methods": args.methods, "results": results}
    if args.output:
        args.output.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
