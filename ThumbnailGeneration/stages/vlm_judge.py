"""Stage: score and select best candidates via VLM."""

import json
from pathlib import Path

from openai import OpenAI

from modules.vlm import encode_image_b64, parse_json_response

RATING_ORDER = {"Poor": 0, "Fair": 1, "Good": 2, "Very Good": 3, "Perfect": 4}
QUALITY_THRESHOLD = "Very Good"
CHECK_STATUSES = {"pass", "partial", "fail"}
SCORE_FILENAME = "judge_score.json"

TASK_CRITERIA = {
    "remove_text": (
        "Evaluate only preservation of the original non-text visual content from Image 1 to Image 2.\n\n"
        "Use exactly these checks in this order:\n"
        '1. {"id": "non_text_preservation", "label": "Subject and prop preservation", ...}\n'
        "   - Check whether the person's face, glasses, hands, limbs, held props, clothing, and pose are preserved.\n"
        '2. {"id": "scene_structure_preservation", "label": "Scene structure preservation", ...}\n'
        "   - Check whether major background structure such as door edges, wall boundaries, shadows, and layout are preserved.\n"
        '3. {"id": "artifact_level", "label": "Non-text artifact level", ...}\n'
        "   - Check for smearing, duplicated texture, broken anatomy, warped objects, or unnatural reconstruction affecting non-text regions.\n\n"
        "Rating rules:\n"
        "- If subject and prop preservation fails, overall rating cannot exceed Fair.\n"
        "- If scene structure preservation fails badly, overall rating cannot exceed Fair.\n"
        "- Perfect requires all three checks to be pass."
    ),
    "image_edit": (
        "First rewrite the editing prompt into 1 to 4 material requested edits.\n"
        "Then evaluate Image 2 with these checks:\n"
        '- One check per material edit using ids "material_edit_1", "material_edit_2", etc. and short labels.\n'
        '  Example label: "blur background door".\n'
        '  For each material edit, set status to pass, partial, or fail based only on what is clearly visible in Image 2.\n'
        '  Do not give credit for an edit unless it is clearly visible.\n'
        '  Ignore tiny cosmetic differences that are not material to the request.\n'
        'Finally include these two checks:\n'
        '  {"id": "visual_coherence", "label": "Visual coherence and artifacts", ...}\n'
        '  {"id": "subject_preservation", "label": "Subject/identity preservation", ...}\n\n'
        "Rating rules:\n"
        "- If one material requested edit clearly fails, overall rating cannot exceed Good.\n"
        "- If two or more material requested edits clearly fail, overall rating cannot exceed Fair.\n"
        "- If subject preservation fails or visual coherence fails badly, overall rating cannot exceed Fair.\n"
        "- Perfect requires all material edits to pass and no meaningful artifacts."
    ),
    "add_text": (
        "Ignore all text-related quality entirely.\n"
        "Do not check spelling, legibility, typography, wording, or headline style.\n"
        "Evaluate only whether the original non-text visual content from Image 1 is preserved in Image 2 after the overlay was added.\n\n"
        "Use exactly these checks in this order:\n"
        '1. {"id": "background_preservation", "label": "Underlying image preservation", ...}\n'
        "   - Check for cropping, warping, repainting, or damage to the original image content.\n"
        '2. {"id": "subject_visibility_preservation", "label": "Important content visibility preservation", ...}\n'
        "   - Check whether important non-text content such as face, hands, props, and key scene elements remain visible and not badly occluded.\n"
        '3. {"id": "artifact_level", "label": "Overlay side-effect artifact level", ...}\n'
        "   - Check for blur, distortion, compositing damage, or unnatural changes outside the text itself.\n\n"
        "Rating rules:\n"
        "- If the underlying image is cropped, warped, or visibly degraded, overall rating cannot exceed Good.\n"
        "- If important original content is badly obscured or damaged, overall rating cannot exceed Fair.\n"
        "- Perfect requires all three checks to be pass."
    ),
}

JUDGE_TEMPLATE = (
    "You are a strict quality judge for image editing.\n\n"
    "Follow this procedure exactly:\n"
    "1. Inspect Image 2 on its own.\n"
    "2. Compare Image 2 against Image 1.\n"
    "3. Evaluate each required check independently using only visible evidence.\n"
    "4. If uncertain, write that uncertainty explicitly instead of inventing details.\n"
    "5. Do not claim an issue exists unless it is visible in Image 2.\n\n"
    "Critical anti-hallucination rules:\n"
    "- Never confuse content visible in Image 1 with content visible in Image 2.\n"
    "- For preservation-only tasks, ignore text presence and text quality entirely.\n"
    "- Focus on whether non-text content from Image 1 is preserved in Image 2.\n"
    "- Give credit only for edits that are clearly visible in Image 2.\n\n"
    "{task_criteria}\n\n"
    "The editing prompt was:\n"
    '"{editing_prompt}"\n\n'
    "Image 1 is the original source. Image 2 is the edited result.\n\n"
    "Rate the result using exactly one of these levels:\n"
    "- Poor: Major failures, unusable result\n"
    "- Fair: Noticeable issues, partially successful\n"
    "- Good: Acceptable result with minor flaws\n"
    "- Very Good: High quality, nearly flawless\n"
    "- Perfect: Flawless execution of all criteria\n\n"
    "Respond with JSON only using this schema:\n"
    "{{\n"
    '  "checks": [\n'
    '    {{"id": "<stable id>", "label": "<short label>", "status": "pass|partial|fail", "evidence": "<grounded visual evidence>"}}\n'
    "  ],\n"
    '  "hard_fail_reasons": ["<optional hard fail reason>"],\n'
    '  "uncertain_points": ["<optional uncertainty>"],\n'
    '  "rating": "<level>",\n'
    '  "reasoning": "<brief grounded summary based only on visible evidence>"\n'
    "}}"
)


def _build_judge_prompt(task: str, editing_prompt: str) -> str:
    return JUDGE_TEMPLATE.format(
        task_criteria=TASK_CRITERIA[task],
        editing_prompt=editing_prompt,
    )


def _build_judge_content(source_path: Path, candidate_path: Path) -> list[dict]:
    src_b64 = encode_image_b64(source_path)
    cand_b64 = encode_image_b64(candidate_path)
    return [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{src_b64}"}},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{cand_b64}"}},
    ]


def _normalize_string_list(value) -> list[str]:
    if isinstance(value, list):
        items = value
    elif isinstance(value, str):
        items = [value]
    else:
        return []
    normalized = []
    for item in items:
        text = str(item).strip()
        if text:
            normalized.append(text)
    return normalized


def _normalize_checks(value) -> list[dict]:
    if not isinstance(value, list):
        return []

    checks = []
    for idx, item in enumerate(value, start=1):
        if not isinstance(item, dict):
            continue

        check_id = str(item.get("id") or f"check_{idx}").strip()
        label = str(item.get("label") or check_id).strip()
        status = str(item.get("status") or "").strip().lower()
        if status not in CHECK_STATUSES:
            status = "fail" if status else "partial"
        evidence = str(item.get("evidence") or "").strip()

        checks.append({
            "id": check_id,
            "label": label,
            "status": status,
            "evidence": evidence,
        })
    return checks


def _cap_rating(rating: str, max_rating: str) -> str:
    if rating not in RATING_ORDER:
        return max_rating
    if RATING_ORDER[rating] > RATING_ORDER[max_rating]:
        return max_rating
    return rating


def _apply_rating_guardrails(task: str, checks: list[dict], rating: str) -> str:
    status_by_id = {check["id"]: check["status"] for check in checks}

    if task == "remove_text":
        if status_by_id.get("non_text_preservation") == "fail":
            rating = _cap_rating(rating, "Fair")
        if status_by_id.get("scene_structure_preservation") == "fail":
            rating = _cap_rating(rating, "Fair")
    elif task == "image_edit":
        material_failures = sum(
            1 for check in checks
            if check["id"].startswith("material_edit_") and check["status"] == "fail"
        )
        if material_failures >= 2:
            rating = _cap_rating(rating, "Fair")
        elif material_failures == 1:
            rating = _cap_rating(rating, "Good")
        if status_by_id.get("visual_coherence") == "fail":
            rating = _cap_rating(rating, "Fair")
        if status_by_id.get("subject_preservation") == "fail":
            rating = _cap_rating(rating, "Fair")
    elif task == "add_text":
        if status_by_id.get("background_preservation") == "fail":
            rating = _cap_rating(rating, "Good")
        if status_by_id.get("subject_visibility_preservation") == "fail":
            rating = _cap_rating(rating, "Fair")
        if status_by_id.get("artifact_level") == "fail":
            rating = _cap_rating(rating, "Good")

    return rating


def _normalize_judge_result(task: str, result: dict) -> dict:
    checks = _normalize_checks(result.get("checks"))
    rating = str(result.get("rating", "")).strip()
    if rating not in RATING_ORDER:
        rating = "Poor"
    rating = _apply_rating_guardrails(task, checks, rating)

    reasoning = str(result.get("reasoning") or "").strip()
    if not reasoning:
        reasoning = "No grounded reasoning provided."

    return {
        "checks": checks,
        "hard_fail_reasons": _normalize_string_list(result.get("hard_fail_reasons")),
        "uncertain_points": _normalize_string_list(result.get("uncertain_points")),
        "rating": rating,
        "reasoning": reasoning,
    }


def _rate_candidate(
    client: OpenAI,
    source_path: Path,
    candidate_path: Path,
    task: str,
    editing_prompt: str,
    temperature: float = 0.1,
    model: str = "Qwen/Qwen3.5-27B",
) -> dict:
    prompt_text = _build_judge_prompt(task, editing_prompt)
    content = [{"type": "text", "text": prompt_text}]
    content.extend(_build_judge_content(source_path, candidate_path))

    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": content}],
        temperature=temperature,
        max_tokens=768,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    result = parse_json_response(resp.choices[0].message.content)
    return _normalize_judge_result(task, result)


def _judge_candidates(
    client: OpenAI,
    source_path: Path,
    candidate_paths: list[Path],
    task: str,
    editing_prompt: str,
    model: str = "Qwen/Qwen3.5-27B",
) -> dict:
    candidates = []
    best_index = 0
    best_score = -1

    for i, cpath in enumerate(candidate_paths):
        result = _rate_candidate(client, source_path, cpath, task, editing_prompt, model=model)
        entry = {
            "path": cpath.name,
            "rating": result["rating"],
            "reasoning": result.get("reasoning", ""),
        }
        if result.get("checks"):
            entry["checks"] = result["checks"]
        if result.get("hard_fail_reasons"):
            entry["hard_fail_reasons"] = result["hard_fail_reasons"]
        if result.get("uncertain_points"):
            entry["uncertain_points"] = result["uncertain_points"]
        candidates.append(entry)

        score = RATING_ORDER.get(result["rating"], 0)
        if score > best_score:
            best_score = score
            best_index = i

    return {
        "candidates": candidates,
        "best_index": best_index,
        "best_path": candidate_paths[best_index].name,
        "best_rating": candidates[best_index]["rating"],
    }


def _make_score_entry(rating: str) -> dict[str, str | int]:
    normalized = rating if rating in RATING_ORDER else "Poor"
    return {
        "rating": normalized,
        "score": RATING_ORDER[normalized],
    }


def _detail_candidates_by_path(group_result: dict) -> dict[str, dict]:
    if not isinstance(group_result, dict):
        return {}

    candidates = group_result.get("candidates")
    if not isinstance(candidates, list):
        return {}

    entries: dict[str, dict] = {}
    for item in candidates:
        if not isinstance(item, dict):
            continue
        path = str(item.get("path") or "").strip()
        if not path:
            continue
        entry = dict(item)
        rating = str(entry.get("rating", "")).strip()
        entry["rating"] = rating if rating in RATING_ORDER else "Poor"
        entry["path"] = path
        entries[path] = entry
    return entries


def _score_candidates_by_path(group_result: dict) -> dict[str, dict]:
    if not isinstance(group_result, dict):
        return {}

    candidates = group_result.get("candidates")
    if not isinstance(candidates, dict):
        return {}

    entries: dict[str, dict] = {}
    for path, item in candidates.items():
        if not isinstance(item, dict):
            continue
        normalized_path = str(path).strip()
        if not normalized_path:
            continue
        rating = str(item.get("rating", "")).strip()
        score = item.get("score")
        if rating not in RATING_ORDER:
            rating = "Poor"
        if not isinstance(score, int):
            score = RATING_ORDER[rating]
        entries[normalized_path] = {
            "rating": rating,
            "score": score,
        }
    return entries


def _build_score_judgments_from_detail(judgments: dict[str, dict]) -> dict[str, dict]:
    converted: dict[str, dict] = {}

    for key, result in judgments.items():
        detail_by_path = _detail_candidates_by_path(result)
        if not detail_by_path:
            continue

        ordered_names = sorted(detail_by_path)
        best_path = ""
        best_score = -1
        for name in ordered_names:
            rating = str(detail_by_path[name].get("rating", "")).strip()
            score = RATING_ORDER.get(rating, 0)
            if score > best_score:
                best_score = score
                best_path = name

        if not best_path:
            continue

        converted[key] = {
            "candidates": {
                name: _make_score_entry(str(detail_by_path[name].get("rating", "")).strip())
                for name in ordered_names
            },
            "best_path": best_path,
            "best_rating": detail_by_path[best_path]["rating"],
        }

    return converted


def _select_best_from_scores(
    active_names: list[str],
    score_by_path: dict[str, dict],
) -> tuple[str | None, str | None]:
    best_path: str | None = None
    best_score = -1

    for name in sorted(active_names):
        entry = score_by_path.get(name)
        if not isinstance(entry, dict):
            continue
        score = entry.get("score")
        if not isinstance(score, int):
            rating = str(entry.get("rating", "")).strip()
            score = RATING_ORDER.get(rating, 0)
        if score > best_score:
            best_score = score
            best_path = name

    if best_path is None:
        return None, None
    return best_path, str(score_by_path[best_path]["rating"]).strip()


def _finalize_group_outputs(
    active_names: list[str],
    detail_by_path: dict[str, dict],
    score_by_path: dict[str, dict],
) -> tuple[dict | None, dict | None]:
    best_path, best_rating = _select_best_from_scores(active_names, score_by_path)
    if best_path is None or best_rating is None:
        return None, None

    ordered_names = [name for name in sorted(active_names) if name in score_by_path]
    if not ordered_names:
        return None, None

    detail_candidates = []
    for name in ordered_names:
        entry = detail_by_path.get(name)
        if entry is None:
            entry = {
                "path": name,
                "rating": score_by_path[name]["rating"],
            }
        detail_candidates.append(entry)

    detail_group = {
        "candidates": detail_candidates,
        "best_index": ordered_names.index(best_path),
        "best_path": best_path,
        "best_rating": best_rating,
    }
    score_group = {
        "candidates": {
            name: score_by_path[name]
            for name in ordered_names
        },
        "best_path": best_path,
        "best_rating": best_rating,
    }
    return detail_group, score_group


def _judge_group_incrementally(
    client: OpenAI,
    source_path: Path,
    candidate_paths: list[Path],
    task: str,
    editing_prompt: str,
    existing_detail: dict | None,
    existing_score: dict | None,
    model: str = "Qwen/Qwen3.5-27B",
) -> tuple[dict | None, dict | None]:
    detail_by_path = _detail_candidates_by_path(existing_detail or {})
    score_by_path = _score_candidates_by_path(existing_score or {})

    for path, detail in detail_by_path.items():
        if path not in score_by_path:
            score_by_path[path] = _make_score_entry(str(detail.get("rating", "")).strip())

    active_candidates = sorted(candidate_paths)
    active_names = [path.name for path in active_candidates]
    unseen_candidates = [
        path for path in active_candidates
        if path.name not in score_by_path
    ]

    for cpath in unseen_candidates:
        result = _rate_candidate(client, source_path, cpath, task, editing_prompt, model=model)
        entry = {
            "path": cpath.name,
            "rating": result["rating"],
            "reasoning": result.get("reasoning", ""),
        }
        if result.get("checks"):
            entry["checks"] = result["checks"]
        if result.get("hard_fail_reasons"):
            entry["hard_fail_reasons"] = result["hard_fail_reasons"]
        if result.get("uncertain_points"):
            entry["uncertain_points"] = result["uncertain_points"]
        detail_by_path[cpath.name] = entry
        score_by_path[cpath.name] = _make_score_entry(result["rating"])

    return _finalize_group_outputs(active_names, detail_by_path, score_by_path)


def _symlink_best(out_dir: Path, key: str, best_path: str) -> None:
    link = out_dir / f"best_{key}.jpg"
    target = out_dir / best_path
    if link.exists() or link.is_symlink():
        link.unlink()
    link.symlink_to(target.name)


def _save_judgment(out_dir: Path, video_id: str, task: str, judgments: dict) -> None:
    payload = {"video_id": video_id, "task": task, "judgments": judgments}
    judge_path = out_dir / "judge.json"
    judge_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"  saved {judge_path}")


def _save_score_judgment(out_dir: Path, video_id: str, task: str, judgments: dict) -> None:
    payload = {"video_id": video_id, "task": task, "judgments": judgments}
    judge_path = out_dir / SCORE_FILENAME
    judge_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"  saved {judge_path}")


def _load_existing_judgments(out_dir: Path, task: str) -> dict[str, dict]:
    judge_path = out_dir / "judge.json"
    if not judge_path.exists():
        return {}

    try:
        payload = json.loads(judge_path.read_text())
    except json.JSONDecodeError:
        return {}

    if payload.get("task") != task:
        return {}
    judgments = payload.get("judgments")
    return judgments if isinstance(judgments, dict) else {}


def _load_existing_score_judgments(out_dir: Path, task: str) -> dict[str, dict]:
    judge_path = out_dir / SCORE_FILENAME
    if judge_path.exists():
        try:
            payload = json.loads(judge_path.read_text())
        except json.JSONDecodeError:
            payload = {}
        if payload.get("task") == task:
            judgments = payload.get("judgments")
            if isinstance(judgments, dict):
                return judgments

    return _build_score_judgments_from_detail(_load_existing_judgments(out_dir, task))


def _worst_rating_from_judgments(judgments: dict[str, dict]) -> str | None:
    worst_rating: str | None = None
    for result in judgments.values():
        if not isinstance(result, dict):
            continue
        rating = str(result.get("best_rating", "")).strip()
        if rating not in RATING_ORDER:
            continue
        if worst_rating is None or RATING_ORDER[rating] < RATING_ORDER[worst_rating]:
            worst_rating = rating
    return worst_rating


def run(
    client: OpenAI,
    task: str,
    exp_root: Path,
    instruction_dir: Path,
    sampled_vids: dict[str, list[Path]] | None = None,
    force: bool = False,
    video_ids: list[str] | None = None,
    retry_targets: dict[str, list[str]] | None = None,
    model: str = "Qwen/Qwen3.5-27B",
    reset_cache: bool = False,
) -> dict[str, str]:
    """Score candidates per video, select best, and cache minimal scores incrementally."""
    results: dict[str, str] = {}

    if task == "remove_text":
        results = _judge_remove_text(
            client, sampled_vids or {}, exp_root, force,
            video_ids, model=model, reset_cache=reset_cache,
        )
    elif task == "image_edit":
        results = _judge_image_edit(
            client, exp_root, instruction_dir, force, video_ids, retry_targets,
            model=model, reset_cache=reset_cache,
        )
    elif task == "add_text":
        results = _judge_add_text(
            client, exp_root, instruction_dir, force, video_ids,
            model=model, reset_cache=reset_cache,
        )

    return results


def _judge_remove_text(
    client: OpenAI, sampled_vids: dict[str, list[Path]], exp_root: Path, force: bool,
    video_ids: list[str] | None = None, model: str = "Qwen/Qwen3.5-27B",
    reset_cache: bool = False,
) -> dict[str, str]:
    results: dict[str, str] = {}
    for video_id, frame_list in sorted(sampled_vids.items()):
        if video_ids is not None and video_id not in video_ids:
            continue
        out_dir = exp_root / video_id / "text_removed"
        if not out_dir.is_dir():
            continue
        if (out_dir / "judge.json").exists() and not force:
            print(f"[vlm_judge][{video_id}] skipping -- judge.json exists")
            continue

        judgments = {} if reset_cache else _load_existing_judgments(out_dir, "remove_text")
        score_judgments = {} if reset_cache else _load_existing_score_judgments(out_dir, "remove_text")
        for idx, source_path in enumerate(frame_list):
            if not source_path.exists():
                continue
            candidates = sorted(out_dir.glob(f"{idx + 1}_*.jpg"))
            if not candidates:
                continue

            editing_prompt = (
                "Ignore text removal success. "
                "Judge only whether the original non-text visual content is preserved."
            )
            key = str(idx + 1)
            detail_group, score_group = _judge_group_incrementally(
                client, source_path, candidates, "remove_text", editing_prompt,
                judgments.get(key), score_judgments.get(key), model=model,
            )
            if detail_group is None or score_group is None:
                continue
            judgments[key] = detail_group
            score_judgments[key] = score_group
            _symlink_best(out_dir, key, score_group["best_path"])
            print(
                f"[vlm_judge][{video_id}] frame {key}: "
                f"best={score_group['best_path']} ({score_group['best_rating']})"
            )

        if score_judgments:
            _save_score_judgment(out_dir, video_id, "remove_text", score_judgments)
            _save_judgment(out_dir, video_id, "remove_text", judgments)
            worst_rating = _worst_rating_from_judgments(score_judgments)
            if worst_rating is not None:
                results[video_id] = worst_rating

    return results


def _judge_image_edit(
    client: OpenAI, exp_root: Path, instruction_dir: Path,
    force: bool, video_ids: list[str] | None = None,
    retry_targets: dict[str, list[str]] | None = None,
    model: str = "Qwen/Qwen3.5-27B",
    reset_cache: bool = False,
) -> dict[str, str]:
    results: dict[str, str] = {}

    for vid_dir in sorted(exp_root.iterdir()):
        if not vid_dir.is_dir():
            continue
        video_id = vid_dir.name
        if video_ids is not None and video_id not in video_ids:
            continue
        video_dir = vid_dir / "image_edit"
        if not video_dir.is_dir():
            continue
        if (video_dir / "judge.json").exists() and not force:
            print(f"[vlm_judge][{video_id}] skipping -- judge.json exists")
            continue

        ref_dir = video_dir / "ref"
        if ref_dir.is_dir():
            ref_frames = sorted(ref_dir.glob("*.jpg"))
            source_path = ref_frames[0] if ref_frames else None
        else:
            source_path = vid_dir / "text_removed" / "best_1.jpg"
        if source_path is None or not source_path.exists():
            print(f"[vlm_judge][{video_id}] skipping -- no source frame")
            continue

        judgments = {} if reset_cache else _load_existing_judgments(video_dir, "image_edit")
        score_judgments = {} if reset_cache else _load_existing_score_judgments(video_dir, "image_edit")

        if retry_targets is None:
            target_intensities = ["low", "medium", "high", "extra_high"]
        else:
            target_intensities = [
                intensity for intensity in ("low", "medium", "high", "extra_high")
                if intensity in retry_targets.get(video_id, [])
            ]
            if not target_intensities and not score_judgments:
                continue

        for intensity in target_intensities:
            candidates = sorted(video_dir.glob(f"cover_{intensity}_*.jpg"))
            if not candidates:
                continue

            prompt_file = video_dir / f"prompt_{intensity}.txt"
            if prompt_file.exists():
                editing_prompt = prompt_file.read_text().strip()
            else:
                inst_path = instruction_dir / f"{video_id}.json"
                if inst_path.exists():
                    inst = json.loads(inst_path.read_text())
                    editing_prompt = inst.get("stage1_execution_prompts", {}).get(intensity, "")
                else:
                    editing_prompt = ""

            detail_group, score_group = _judge_group_incrementally(
                client, source_path, candidates, "image_edit", editing_prompt,
                judgments.get(intensity), score_judgments.get(intensity), model=model,
            )
            if detail_group is None or score_group is None:
                continue
            judgments[intensity] = detail_group
            score_judgments[intensity] = score_group
            _symlink_best(video_dir, intensity, score_group["best_path"])
            print(
                f"[vlm_judge][{video_id}] {intensity}: "
                f"best={score_group['best_path']} ({score_group['best_rating']})"
            )

        if score_judgments:
            _save_score_judgment(video_dir, video_id, "image_edit", score_judgments)
            _save_judgment(video_dir, video_id, "image_edit", judgments)
            worst_rating = _worst_rating_from_judgments(score_judgments)
            if worst_rating is not None:
                results[video_id] = worst_rating

    return results


def _judge_add_text(
    client: OpenAI, exp_root: Path, instruction_dir: Path,
    force: bool, video_ids: list[str] | None = None,
    model: str = "Qwen/Qwen3.5-27B",
    reset_cache: bool = False,
) -> dict[str, str]:
    results: dict[str, str] = {}

    for vid_dir in sorted(exp_root.iterdir()):
        if not vid_dir.is_dir():
            continue
        video_id = vid_dir.name
        if video_ids is not None and video_id not in video_ids:
            continue
        video_dir = vid_dir / "text_added"
        if not video_dir.is_dir():
            continue
        if (video_dir / "judge.json").exists() and not force:
            print(f"[vlm_judge][{video_id}] skipping -- judge.json exists")
            continue

        inst_path = instruction_dir / f"{video_id}.json"
        if not inst_path.exists():
            print(f"[vlm_judge][{video_id}] skipping -- no instruction file")
            continue

        editing_prompt = (
            "Ignore text quality, wording, and style. "
            "Judge only whether the original non-text image content remains preserved "
            "after the overlay was added."
        )

        fallback_source = vid_dir / "text_removed" / "best_1.jpg"
        judgments = {} if reset_cache else _load_existing_judgments(video_dir, "add_text")
        score_judgments = {} if reset_cache else _load_existing_score_judgments(video_dir, "add_text")

        for intensity in ("low", "medium", "high", "extra_high"):
            candidates = sorted(video_dir.glob(f"cover_{intensity}_*.jpg"))
            if not candidates:
                continue

            source_candidate = vid_dir / "image_edit" / f"best_{intensity}.jpg"
            if not source_candidate.exists():
                source_candidate = fallback_source
            if not source_candidate.exists():
                continue

            detail_group, score_group = _judge_group_incrementally(
                client, source_candidate, candidates, "add_text", editing_prompt,
                judgments.get(intensity), score_judgments.get(intensity), model=model,
            )
            if detail_group is None or score_group is None:
                continue
            judgments[intensity] = detail_group
            score_judgments[intensity] = score_group
            _symlink_best(video_dir, intensity, score_group["best_path"])
            print(
                f"[vlm_judge][{video_id}] {intensity}: "
                f"best={score_group['best_path']} ({score_group['best_rating']})"
            )

        ori_candidates = sorted(video_dir.glob("cover_ori_*.jpg"))
        if ori_candidates:
            ori_source = vid_dir / "ori" / "1.jpg"
            if ori_source.exists():
                detail_group, score_group = _judge_group_incrementally(
                    client, ori_source, ori_candidates, "add_text", editing_prompt,
                    judgments.get("ori"), score_judgments.get("ori"), model=model,
                )
                if detail_group is not None and score_group is not None:
                    judgments["ori"] = detail_group
                    score_judgments["ori"] = score_group
                    _symlink_best(video_dir, "ori", score_group["best_path"])
                    print(
                        f"[vlm_judge][{video_id}] ori: "
                        f"best={score_group['best_path']} ({score_group['best_rating']})"
                    )

        if score_judgments:
            _save_score_judgment(video_dir, video_id, "add_text", score_judgments)
            _save_judgment(video_dir, video_id, "add_text", judgments)
            worst_rating = _worst_rating_from_judgments(score_judgments)
            if worst_rating is not None:
                results[video_id] = worst_rating

    return results


def get_retry_list(results: dict[str, str], threshold: str = QUALITY_THRESHOLD) -> list[str]:
    """Return video_ids where best candidate scored below threshold."""
    threshold_score = RATING_ORDER[threshold]
    return [
        vid for vid, rating in results.items()
        if RATING_ORDER.get(rating, 0) < threshold_score
    ]


def get_image_edit_retry_targets(
    exp_root: Path,
    threshold: str = QUALITY_THRESHOLD,
    video_ids: list[str] | None = None,
) -> dict[str, list[str]]:
    """Return per-video failed intensities from image_edit/judge_score.json."""
    threshold_score = RATING_ORDER[threshold]
    pending: dict[str, list[str]] = {}

    for vid_dir in sorted(exp_root.iterdir()):
        if not vid_dir.is_dir():
            continue
        video_id = vid_dir.name
        if video_ids is not None and video_id not in video_ids:
            continue

        judgments = _load_existing_score_judgments(vid_dir / "image_edit", "image_edit")
        failed = []
        for intensity in ("low", "medium", "high", "extra_high"):
            result = judgments.get(intensity)
            if not isinstance(result, dict):
                continue
            rating = str(result.get("best_rating", "")).strip()
            if RATING_ORDER.get(rating, 0) < threshold_score:
                failed.append(intensity)

        if failed:
            pending[video_id] = failed

    return pending
