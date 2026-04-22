"""Training-free CLIP-based intensity prediction for thumbnail personalization."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from PIL import Image

DEFAULT_CLIP_MODEL_ID = "openai/clip-vit-large-patch14"

MODEL_REGISTRY = {
    "clip": "openai/clip-vit-large-patch14",
    "siglip": "google/siglip-so400m-patch14-384",
    "siglip2": "google/siglip2-so400m-patch14-384",
}
DEFAULT_MODEL_NAME = "clip"
PROFILE_ALIGNMENT_METHODS = ("none", "mean_shift", "z_align", "coral")

INTENSITY_ORDER = ("low", "medium", "high", "extra_high")
REFERENCE_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
DEFAULT_IMAGE_BATCH_SIZE = 64
MAX_HISTORY_IMAGES = 10

YOUTUBE_STYLE_AXES = (
    {
        "name": "subject_popout",
        "low": "an ordinary frame where the subject is not clearly highlighted",
        "high": "a thumbnail where the subject is clearly spotlighted and visually separated",
    },
    {
        "name": "subject_dominance",
        "low": "a thumbnail with the subject small in the frame",
        "high": "a thumbnail with the subject filling most of the frame",
    },
    {
        "name": "semantic_cue_density",
        "low": "a thumbnail with one main subject or object and very few secondary elements",
        "high": "a thumbnail with several large secondary objects, props, faces, or context elements around the main subject",
    },
    {
        "name": "scene_stylization",
        "low": "a thumbnail with natural scene lighting and an ordinary real-world background",
        "high": "a thumbnail with cinematic lighting, dramatic atmosphere, and a strongly redesigned or stylized background",
    },
)

TIKTOK_STYLE_AXES = (
    {
        "name": "subject_popout",
        "low": "a casual frame with no strong focal point",
        "high": "a cover image with a single clear focal point and strong subject emphasis",
    },
    {
        "name": "subject_dominance",
        "low": "a thumbnail showing the subject from far away in a wider shot",
        "high": "a thumbnail showing the subject in a tight crop or close-up that fills much of the frame",
    },
    {
        "name": "semantic_cue_density",
        "low": "a very sparse cover with almost no supporting items",
        "high": "a layered cover with several supporting items that explain the topic",
    },
    {
        "name": "scene_stylization",
        "low": "a thumbnail with ordinary lighting and a realistic background",
        "high": "a thumbnail with strong mood lighting, vivid color contrast, and a visually designed background",
    },
)

STYLE_AXES_BY_PLATFORM = {
    "Youtube": YOUTUBE_STYLE_AXES,
    "Tiktok": TIKTOK_STYLE_AXES,
}

AXIS_NAMES = tuple(axis["name"] for axis in YOUTUBE_STYLE_AXES)


@dataclass(slots=True)
class ClipEmbedder:
    """Thin wrapper around CLIP text/image feature extraction."""

    model: Any
    processor: Any
    device: str
    model_id: str = DEFAULT_CLIP_MODEL_ID

    @classmethod
    def from_pretrained(
        cls,
        device: str,
        model_id: str = DEFAULT_CLIP_MODEL_ID,
    ) -> "ClipEmbedder":
        from transformers import AutoModel, AutoProcessor

        model = AutoModel.from_pretrained(model_id).to(device).eval()
        processor = AutoProcessor.from_pretrained(model_id)
        return cls(model=model, processor=processor, device=device, model_id=model_id)

    def encode_texts(self, prompts: Sequence[str]) -> torch.Tensor:
        inputs = self.processor(
            text=list(prompts),
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.no_grad():
            features = self.model.get_text_features(**inputs)
        return l2_normalize(features).cpu()

    def encode_images(self, images: Sequence[Image.Image]) -> torch.Tensor:
        inputs = self.processor(
            images=list(images),
            return_tensors="pt",
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.no_grad():
            features = self.model.get_image_features(**inputs)
        return l2_normalize(features).cpu()


def l2_normalize(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor.float()
    return tensor / tensor.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-12)


def _ensure_embedder(
    embedder: ClipEmbedder | Any | None,
    device: str,
    model_id: str,
) -> ClipEmbedder | Any:
    if embedder is not None:
        return embedder
    return ClipEmbedder.from_pretrained(device=device, model_id=model_id)


def _coerce_vector(vector: Sequence[float] | torch.Tensor, expected_dim: int | None = None) -> torch.Tensor:
    tensor = torch.as_tensor(vector, dtype=torch.float32)
    if tensor.ndim != 1:
        raise ValueError(f"Expected a 1D vector, got shape {tuple(tensor.shape)}")
    if expected_dim is not None and tensor.numel() != expected_dim:
        raise ValueError(f"Expected vector of size {expected_dim}, got {tensor.numel()}")
    return tensor


def _is_style_vector(value: object) -> bool:
    if torch.is_tensor(value):
        return value.ndim == 1 and value.numel() == len(AXIS_NAMES)
    if isinstance(value, (list, tuple)):
        return len(value) == len(AXIS_NAMES) and all(isinstance(v, int | float) for v in value)
    return False


def build_axis_text_cache(
    platform: str,
    device: str = "cpu",
    model_id: str = DEFAULT_CLIP_MODEL_ID,
    cache_path: str | Path | None = None,
    embedder: ClipEmbedder | Any | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Precompute normalized CLIP text embeddings for platform-specific style axes."""

    if platform not in STYLE_AXES_BY_PLATFORM:
        raise ValueError(f"Unknown platform '{platform}'. Known: {list(STYLE_AXES_BY_PLATFORM)}")
    style_axes = STYLE_AXES_BY_PLATFORM[platform]

    cache_file = Path(cache_path) if cache_path is not None else None
    if cache_file is not None and cache_file.exists() and not force:
        payload = torch.load(cache_file, map_location="cpu")
        validate_axis_text_cache(payload, platform=platform, model_id=model_id)
        return payload

    model = _ensure_embedder(embedder, device=device, model_id=model_id)
    prompts: list[str] = []
    for axis in style_axes:
        prompts.extend((axis["low"], axis["high"]))
    text_embeddings = model.encode_texts(prompts).reshape(len(style_axes), 2, -1)
    payload = {
        "platform": platform,
        "model_id": model_id,
        "axis_names": [axis["name"] for axis in style_axes],
        "axes": [dict(axis) for axis in style_axes],
        "text_embeddings": l2_normalize(text_embeddings),
    }
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, cache_file)
    return payload


def validate_axis_text_cache(
    axis_cache: Mapping[str, Any],
    platform: str | None = None,
    model_id: str | None = None,
) -> None:
    axis_names = tuple(axis_cache.get("axis_names", []))
    if axis_names != AXIS_NAMES:
        raise ValueError(f"Axis order mismatch: expected {AXIS_NAMES}, got {axis_names}")
    if platform is not None:
        cached_platform = axis_cache.get("platform")
        if cached_platform != platform:
            raise ValueError(
                f"Platform mismatch: cache was built for '{cached_platform}', expected '{platform}'"
            )
    if model_id is not None:
        cached_model_id = axis_cache.get("model_id")
        if cached_model_id is not None and cached_model_id != model_id:
            raise ValueError(
                f"Model mismatch: cache was built with '{cached_model_id}', expected '{model_id}'"
            )
    text_embeddings = axis_cache.get("text_embeddings")
    if not torch.is_tensor(text_embeddings):
        raise ValueError("Axis cache is missing tensor field 'text_embeddings'")
    n_axes = len(axis_names)
    if text_embeddings.ndim != 3 or text_embeddings.shape[:2] != (n_axes, 2):
        raise ValueError(
            f"Axis text embeddings must have shape ({n_axes}, 2, D), "
            f"got {tuple(text_embeddings.shape)}"
        )


def compute_style_scores(
    image_embedding: Sequence[float] | torch.Tensor,
    text_embeddings: torch.Tensor,
) -> torch.Tensor:
    """Return the 4D style score vector for a normalized image embedding."""

    return compute_style_scores_batch(image_embedding, text_embeddings).squeeze(0)


def compute_style_scores_batch(
    image_embeddings: Sequence[Sequence[float]] | torch.Tensor,
    text_embeddings: torch.Tensor,
) -> torch.Tensor:
    """Return 4D style score vectors for one or more normalized image embeddings."""

    image_tensor = torch.as_tensor(image_embeddings, dtype=torch.float32)
    if image_tensor.ndim == 1:
        image_tensor = image_tensor.unsqueeze(0)
    if image_tensor.ndim != 2:
        raise ValueError(f"Expected image embeddings with shape (N, D), got {tuple(image_tensor.shape)}")
    image_tensor = l2_normalize(image_tensor)
    if text_embeddings.ndim != 3 or text_embeddings.shape[1] != 2:
        raise ValueError(
            f"Text embeddings must have shape (N_axes, 2, D), got {tuple(text_embeddings.shape)}"
        )
    normalized_text = l2_normalize(text_embeddings)
    if image_tensor.shape[-1] != normalized_text.shape[-1]:
        raise ValueError(
            "Image embedding dimension does not match text embeddings: "
            f"{image_tensor.shape[-1]} vs {normalized_text.shape[-1]}"
        )
    low_text = normalized_text[:, 0, :].transpose(0, 1)
    high_text = normalized_text[:, 1, :].transpose(0, 1)
    low_scores = image_tensor @ low_text
    high_scores = image_tensor @ high_text
    return high_scores - low_scores


def _open_rgb_image(path: str | Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def _score_style_input(
    value: object,
    axis_cache: Mapping[str, Any] | None,
    embedder: ClipEmbedder | Any | None,
    device: str,
    model_id: str,
) -> torch.Tensor:
    if _is_style_vector(value):
        return _coerce_vector(value, expected_dim=len(AXIS_NAMES))
    if axis_cache is None:
        raise ValueError("axis_cache is required when scoring image inputs")
    validate_axis_text_cache(axis_cache)
    text_embeddings = axis_cache["text_embeddings"]

    if torch.is_tensor(value):
        return compute_style_scores(value, text_embeddings)

    if isinstance(value, Image.Image):
        image = value.convert("RGB")
    elif isinstance(value, (str, Path)):
        image = _open_rgb_image(value)
    else:
        raise TypeError(f"Unsupported history input type: {type(value)!r}")

    model = _ensure_embedder(embedder, device=device, model_id=model_id)
    image_embedding = model.encode_images([image])[0]
    return compute_style_scores(image_embedding, text_embeddings)


def score_style_inputs(
    values: Sequence[object],
    axis_cache: Mapping[str, Any] | None,
    *,
    embedder: ClipEmbedder | Any | None = None,
    device: str = "cpu",
    model_id: str = DEFAULT_CLIP_MODEL_ID,
    image_batch_size: int = DEFAULT_IMAGE_BATCH_SIZE,
) -> torch.Tensor:
    """Return a batch of 4D style score vectors for mixed input types."""

    if not values:
        return torch.empty((0, len(AXIS_NAMES)), dtype=torch.float32)
    if image_batch_size <= 0:
        raise ValueError(f"image_batch_size must be positive, got {image_batch_size}")

    text_embeddings = None
    model = None

    style_vectors: list[torch.Tensor | None] = [None] * len(values)
    image_positions: list[int] = []
    image_inputs: list[Image.Image] = []
    embedding_positions: list[int] = []
    embedding_inputs: list[torch.Tensor] = []

    for index, value in enumerate(values):
        if _is_style_vector(value):
            style_vectors[index] = _coerce_vector(value, expected_dim=len(AXIS_NAMES))
            continue
        if torch.is_tensor(value):
            if axis_cache is None:
                raise ValueError("axis_cache is required when scoring embedding inputs")
            embedding_positions.append(index)
            embedding_inputs.append(_coerce_vector(value))
            continue
        if isinstance(value, Image.Image):
            image = value.convert("RGB")
        elif isinstance(value, (str, Path)):
            if axis_cache is None:
                raise ValueError("axis_cache is required when scoring image inputs")
            image = _open_rgb_image(value)
        else:
            raise TypeError(f"Unsupported history input type: {type(value)!r}")
        image_positions.append(index)
        image_inputs.append(image)

    if embedding_inputs or image_inputs:
        if axis_cache is None:
            raise ValueError("axis_cache is required when scoring image or embedding inputs")
        validate_axis_text_cache(axis_cache)
        text_embeddings = axis_cache["text_embeddings"]

    if embedding_inputs:
        assert text_embeddings is not None
        embedding_scores = compute_style_scores_batch(torch.stack(embedding_inputs), text_embeddings)
        for index, score in zip(embedding_positions, embedding_scores):
            style_vectors[index] = score

    if image_inputs:
        assert text_embeddings is not None
        model = _ensure_embedder(embedder, device=device, model_id=model_id)
        for start in range(0, len(image_inputs), image_batch_size):
            stop = start + image_batch_size
            batch_images = image_inputs[start:stop]
            batch_positions = image_positions[start:stop]
            batch_embeddings = model.encode_images(batch_images)
            batch_scores = compute_style_scores_batch(batch_embeddings, text_embeddings)
            for index, score in zip(batch_positions, batch_scores):
                style_vectors[index] = score

    if any(vector is None for vector in style_vectors):
        raise RuntimeError("Failed to score all inputs")
    return torch.stack([vector for vector in style_vectors if vector is not None])


def score_image_style(
    image: str | Path | Image.Image | torch.Tensor,
    axis_cache: Mapping[str, Any] | None,
    *,
    embedder: ClipEmbedder | Any | None = None,
    device: str = "cpu",
    model_id: str = DEFAULT_CLIP_MODEL_ID,
    image_batch_size: int = DEFAULT_IMAGE_BATCH_SIZE,
) -> torch.Tensor:
    """Return the 4D style score vector for one image."""

    return score_style_inputs(
        [image],
        axis_cache,
        embedder=embedder,
        device=device,
        model_id=model_id,
        image_batch_size=image_batch_size,
    )[0]


def build_user_profile(
    ordered_history: Sequence[object],
    axis_cache: Mapping[str, Any] | None = None,
    lambda_decay: float = 1.0,
    *,
    embedder: ClipEmbedder | Any | None = None,
    device: str = "cpu",
    model_id: str = DEFAULT_CLIP_MODEL_ID,
    image_batch_size: int = DEFAULT_IMAGE_BATCH_SIZE,
) -> torch.Tensor:
    """Aggregate ordered history into a single 4D style profile."""

    if not ordered_history:
        raise ValueError("ordered_history must not be empty")
    if not (0.0 < lambda_decay <= 1.0):
        raise ValueError(f"lambda_decay must be in (0, 1], got {lambda_decay}")

    style_vectors = score_style_inputs(
        ordered_history,
        axis_cache,
        embedder=embedder,
        device=device,
        model_id=model_id,
        image_batch_size=image_batch_size,
    )
    num_items = style_vectors.shape[0]
    weights = torch.tensor(
        [lambda_decay ** (num_items - index - 1) for index in range(num_items)],
        dtype=torch.float32,
    )
    return (style_vectors * weights.unsqueeze(1)).sum(dim=0) / weights.sum()


def calibrate_intensity_prototypes(
    samples_by_intensity: Mapping[str, Sequence[object]],
    axis_cache: Mapping[str, Any] | None = None,
    *,
    embedder: ClipEmbedder | Any | None = None,
    device: str = "cpu",
    model_id: str = DEFAULT_CLIP_MODEL_ID,
    image_batch_size: int = DEFAULT_IMAGE_BATCH_SIZE,
) -> dict[str, torch.Tensor]:
    """Average 4D style scores per intensity to build prototype anchors."""

    prototypes: dict[str, torch.Tensor] = {}
    for intensity in INTENSITY_ORDER:
        samples = list(samples_by_intensity.get(intensity, []))
        if not samples:
            raise ValueError(f"Missing calibration samples for intensity '{intensity}'")
        if axis_cache is None:
            raise ValueError("axis_cache is required when calibrating from image inputs")
        style_vectors = score_style_inputs(
            samples,
            axis_cache,
            embedder=embedder,
            device=device,
            model_id=model_id,
            image_batch_size=image_batch_size,
        )
        prototypes[intensity] = style_vectors.mean(dim=0)
    return prototypes


def predict_intensity(
    user_profile: Sequence[float] | torch.Tensor,
    prototypes: Mapping[str, Sequence[float] | torch.Tensor],
    allowed_intensities: Sequence[str] | None = None,
) -> str:
    """Pick the nearest intensity prototype by L2 distance."""

    profile = _coerce_vector(user_profile, expected_dim=len(AXIS_NAMES))
    intensities = tuple(allowed_intensities) if allowed_intensities is not None else INTENSITY_ORDER
    if not intensities:
        raise ValueError("allowed_intensities must not be empty")
    best_intensity: str | None = None
    best_distance: float | None = None
    for intensity in intensities:
        if intensity not in INTENSITY_ORDER:
            raise ValueError(f"Unknown intensity label '{intensity}'")
        if intensity not in prototypes:
            raise ValueError(f"Missing prototype for intensity '{intensity}'")
        prototype = _coerce_vector(prototypes[intensity], expected_dim=len(AXIS_NAMES))
        distance = torch.linalg.vector_norm(profile - prototype, ord=2).item()
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_intensity = intensity
    assert best_intensity is not None
    return best_intensity


def vector_to_list(vector: Sequence[float] | torch.Tensor) -> list[float]:
    return [float(value) for value in _coerce_vector(vector)]


def prototypes_to_serializable(
    prototypes: Mapping[str, Sequence[float] | torch.Tensor],
) -> dict[str, list[float]]:
    return {intensity: vector_to_list(prototypes[intensity]) for intensity in INTENSITY_ORDER}


def load_prototypes(path: str | Path) -> dict[str, torch.Tensor]:
    prototype_path = Path(path)
    if not prototype_path.exists():
        raise FileNotFoundError(f"Prototype artifact not found: {prototype_path}")
    payload = json.loads(prototype_path.read_text())
    intensities = payload.get("intensities", {})
    return {
        intensity: _coerce_vector(intensities[intensity], expected_dim=len(AXIS_NAMES))
        for intensity in INTENSITY_ORDER
    }


def load_history_manifest(path: str | Path) -> dict[str, dict[str, list[str]]]:
    manifest_path = Path(path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"History manifest not found: {manifest_path}")
    payload = json.loads(manifest_path.read_text())
    if not isinstance(payload, dict):
        raise ValueError("history_manifest.json must contain a JSON object")
    return payload


def _natural_sort_key(value: str) -> tuple[tuple[int, int | str], ...]:
    parts = re.split(r"(\d+)", value)
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part)
        for part in parts
        if part
    )


def resolve_ordered_history_paths(
    history_root: str | Path,
    history_manifest: Mapping[str, Mapping[str, Sequence[str]]],
    platform: str,
    user_id: str,
) -> list[Path]:
    platform_manifest = history_manifest.get(platform)
    if platform_manifest is None:
        raise KeyError(f"Missing manifest section for platform '{platform}'")
    filenames = platform_manifest.get(user_id)
    if filenames is None:
        raise KeyError(f"Missing history manifest entry for {platform}/{user_id}")
    ordered_filenames = list(filenames)
    if not ordered_filenames:
        raise ValueError(f"History manifest entry for {platform}/{user_id} is empty")
    ordered_filenames = ordered_filenames[:MAX_HISTORY_IMAGES]

    root = Path(history_root)
    resolved: list[Path] = []
    for filename in ordered_filenames:
        path = root / platform / user_id / filename
        if not path.exists():
            raise FileNotFoundError(f"History image not found: {path}")
        resolved.append(path)
    return resolved


def expand_prediction_to_videos(
    predicted_intensity: str,
    video_ids: Sequence[str],
) -> dict[str, str]:
    if predicted_intensity not in INTENSITY_ORDER:
        raise ValueError(f"Unknown intensity label '{predicted_intensity}'")
    return {video_id: predicted_intensity for video_id in video_ids}


def load_target_video_ids_by_user(dataset_dir: str | Path) -> dict[str, list[str]]:
    sampled_path = Path(dataset_dir) / "sampled_vids.json"
    if not sampled_path.exists():
        raise FileNotFoundError(f"sampled_vids.json not found: {sampled_path}")
    payload = json.loads(sampled_path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"Expected object in {sampled_path}")

    first_value = next(iter(payload.values()), None)
    if not isinstance(first_value, dict):
        raise ValueError(
            f"{sampled_path} must be user-grouped for intensity prediction outputs"
        )
    return {
        user_id: sorted(video_map.keys())
        for user_id, video_map in sorted(payload.items())
    }


def load_reference_samples(
    reference_root: str | Path,
    platform: str,
    max_per_intensity: int | None = None,
) -> dict[str, list[Path]]:
    root = Path(reference_root) / platform
    samples_by_intensity: dict[str, list[Path]] = {}
    for intensity in INTENSITY_ORDER:
        intensity_dir = root / intensity
        if not intensity_dir.is_dir():
            raise FileNotFoundError(f"Reference directory not found: {intensity_dir}")
        images = sorted(
            path
            for path in intensity_dir.iterdir()
            if path.is_file() and path.suffix.lower() in REFERENCE_IMAGE_EXTENSIONS
        )
        if not images:
            raise ValueError(f"No reference thumbnails found in {intensity_dir}")
        if max_per_intensity is not None:
            images = images[:max_per_intensity]
        samples_by_intensity[intensity] = images
    return samples_by_intensity


def summarize_style_distribution(style_vectors: Sequence[Sequence[float]] | torch.Tensor) -> dict[str, torch.Tensor]:
    tensor = torch.as_tensor(style_vectors, dtype=torch.float32)
    if tensor.ndim != 2 or tensor.shape[1] != len(AXIS_NAMES):
        raise ValueError(
            f"Expected style vectors with shape (N, {len(AXIS_NAMES)}), got {tuple(tensor.shape)}"
        )
    mean = tensor.mean(dim=0)
    std = tensor.std(dim=0, unbiased=False).clamp_min(1e-6)
    centered = tensor - mean
    denom = max(int(tensor.shape[0]), 1)
    covariance = centered.transpose(0, 1) @ centered / denom
    return {
        "mean": mean,
        "std": std,
        "covariance": covariance,
    }


def compute_reference_style_stats(
    reference_root: str | Path,
    platform: str,
    axis_cache: Mapping[str, Any],
    *,
    embedder: ClipEmbedder | Any | None = None,
    device: str = "cpu",
    model_id: str = DEFAULT_CLIP_MODEL_ID,
    image_batch_size: int = DEFAULT_IMAGE_BATCH_SIZE,
    max_per_intensity: int | None = None,
) -> dict[str, torch.Tensor]:
    samples_by_intensity = load_reference_samples(
        reference_root=reference_root,
        platform=platform,
        max_per_intensity=max_per_intensity,
    )
    style_vectors = [
        score_style_inputs(
            samples_by_intensity[intensity],
            axis_cache,
            embedder=embedder,
            device=device,
            model_id=model_id,
            image_batch_size=image_batch_size,
        )
        for intensity in INTENSITY_ORDER
    ]
    return summarize_style_distribution(torch.cat(style_vectors, dim=0))


def _matrix_symmetric_sqrt(matrix: torch.Tensor, inverse: bool = False, eps: float = 1e-6) -> torch.Tensor:
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Expected a square matrix, got shape {tuple(matrix.shape)}")
    dim = matrix.shape[0]
    stabilized = matrix.float() + torch.eye(dim, dtype=torch.float32) * eps
    eigenvalues, eigenvectors = torch.linalg.eigh(stabilized)
    if inverse:
        scales = eigenvalues.clamp_min(eps).rsqrt()
    else:
        scales = eigenvalues.clamp_min(0.0).sqrt()
    return (eigenvectors * scales.unsqueeze(0)) @ eigenvectors.transpose(0, 1)


def align_style_profiles(
    style_profiles: Sequence[Sequence[float]] | torch.Tensor,
    reference_stats: Mapping[str, Sequence[float] | torch.Tensor],
    method: str = "none",
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    if method not in PROFILE_ALIGNMENT_METHODS:
        raise ValueError(f"Unknown profile alignment method '{method}'. Known: {PROFILE_ALIGNMENT_METHODS}")
    profiles = torch.as_tensor(style_profiles, dtype=torch.float32)
    if profiles.ndim != 2 or profiles.shape[1] != len(AXIS_NAMES):
        raise ValueError(
            f"Expected style profiles with shape (N, {len(AXIS_NAMES)}), got {tuple(profiles.shape)}"
        )
    if method == "none":
        return profiles

    user_stats = summarize_style_distribution(profiles)
    ref_mean = _coerce_vector(reference_stats["mean"], expected_dim=len(AXIS_NAMES))
    user_mean = user_stats["mean"]

    if method == "mean_shift":
        return profiles - user_mean + ref_mean

    ref_std = _coerce_vector(reference_stats["std"], expected_dim=len(AXIS_NAMES)).clamp_min(eps)
    user_std = user_stats["std"].clamp_min(eps)
    centered = profiles - user_mean

    if method == "z_align":
        return centered / user_std * ref_std + ref_mean

    assert method == "coral"
    ref_covariance = torch.as_tensor(reference_stats["covariance"], dtype=torch.float32)
    user_covariance = user_stats["covariance"]
    transform = _matrix_symmetric_sqrt(ref_covariance, inverse=False, eps=eps) @ _matrix_symmetric_sqrt(
        user_covariance,
        inverse=True,
        eps=eps,
    )
    return centered @ transform.transpose(0, 1) + ref_mean


def build_platform_predictions(
    platform: str,
    history_root: str | Path,
    history_manifest: Mapping[str, Mapping[str, Sequence[str]]],
    target_video_ids_by_user: Mapping[str, Sequence[str]],
    prototypes: Mapping[str, Sequence[float] | torch.Tensor],
    axis_cache: Mapping[str, Any],
    reference_stats: Mapping[str, Sequence[float] | torch.Tensor] | None = None,
    lambda_decay: float = 1.0,
    profile_alignment: str = "mean_shift",
    *,
    embedder: ClipEmbedder | Any | None = None,
    device: str = "cpu",
    model_id: str = DEFAULT_CLIP_MODEL_ID,
    image_batch_size: int = DEFAULT_IMAGE_BATCH_SIZE,
) -> dict[str, Any]:
    if profile_alignment != "none" and reference_stats is None:
        raise ValueError("reference_stats is required when profile_alignment is not 'none'")

    users: dict[str, Any] = {}
    skipped_users: dict[str, str] = {}
    raw_profiles: list[torch.Tensor] = []
    user_order: list[str] = []
    for user_id in sorted(target_video_ids_by_user):
        try:
            ordered_history = resolve_ordered_history_paths(
                history_root=history_root,
                history_manifest=history_manifest,
                platform=platform,
                user_id=user_id,
            )
        except (KeyError, FileNotFoundError, ValueError) as exc:
            skipped_users[user_id] = str(exc)
            continue
        user_profile = build_user_profile(
            ordered_history,
            axis_cache=axis_cache,
            lambda_decay=lambda_decay,
            embedder=embedder,
            device=device,
            model_id=model_id,
            image_batch_size=image_batch_size,
        )
        users[user_id] = {
            "history_images": [str(path) for path in ordered_history],
            "raw_user_profile": vector_to_list(user_profile),
        }
        raw_profiles.append(user_profile)
        user_order.append(user_id)

    if raw_profiles:
        raw_profile_tensor = torch.stack(raw_profiles)
        aligned_profiles = align_style_profiles(
            raw_profile_tensor,
            reference_stats if reference_stats is not None else {},
            method=profile_alignment,
        )
        for index, user_id in enumerate(user_order):
            user_profile = aligned_profiles[index]
            predicted_intensity = predict_intensity(user_profile, prototypes)
            users[user_id]["user_profile"] = vector_to_list(user_profile)
            users[user_id]["predicted_intensity"] = predicted_intensity
            users[user_id]["per_video"] = expand_prediction_to_videos(
                predicted_intensity,
                target_video_ids_by_user[user_id],
            )

    return {
        "platform": platform,
        "lambda": lambda_decay,
        "profile_alignment": profile_alignment,
        "users": users,
        "skipped_users": skipped_users,
    }


HISTORY_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


def build_history_manifest_from_root(
    history_root: str | Path,
    platforms: Sequence[str],
) -> dict[str, dict[str, list[str]]]:
    """Scan history_root/{platform}/{user_id}/ to build an ordered manifest of click-history images."""
    history_root = Path(history_root)
    payload: dict[str, dict[str, list[str]]] = {}
    for platform in platforms:
        platform_root = history_root / platform
        if not platform_root.is_dir():
            raise FileNotFoundError(f"History platform directory not found: {platform_root}")

        users: dict[str, list[str]] = {}
        for user_dir in sorted(path for path in platform_root.iterdir() if path.is_dir()):
            filenames = sorted(
                [
                    path.name
                    for path in user_dir.iterdir()
                    if path.is_file() and path.suffix.lower() in HISTORY_IMAGE_EXTENSIONS
                ],
                key=_natural_sort_key,
            )
            if not filenames:
                continue
            users[user_dir.name] = filenames

        if not users:
            raise ValueError(f"No history images found under {platform_root}")
        payload[platform] = users
    return payload
