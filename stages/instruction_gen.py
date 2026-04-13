"""Stage: VLM instruction generation for editing."""

import json
from pathlib import Path

from openai import OpenAI

from modules.data import get_topic, load_cleaned_frames, load_json_dict, save_json
from modules.vlm import encode_image_b64, parse_json_response


def _load_prompts(prompts_dir: Path) -> tuple[str, str]:
    system_prompt = (prompts_dir / "system_prompt.md").read_text()
    user_prompt = (prompts_dir / "user_prompt.md").read_text()
    return system_prompt, user_prompt


def _build_frame_inputs_block(num_frames: int) -> str:
    return "\n".join(f"- top{idx} frame: <image>" for idx in range(1, num_frames + 1))


def _build_key_frame_special_rules(num_frames: int) -> str:
    if num_frames != 1:
        return ""
    return (
        "- only top1 is provided, so set \"fusion_decision.mode\" to \"none\"\n"
        "- use \"top1\" as \"base_frame\"\n"
        "- return [] for \"reference_frames\" and [] for \"excluded_frames\""
    )


def _instruction_meta_path(instruction_dir: Path, video_id: str) -> Path:
    return instruction_dir / f"{video_id}.meta.json"


def _instruction_meta_matches(instruction_dir: Path, video_id: str, key_frame_count: int) -> bool:
    payload = load_json_dict(_instruction_meta_path(instruction_dir, video_id))
    if payload:
        return payload.get("key_frame_count") == key_frame_count
    # Legacy instruction outputs did not write per-video meta files.
    return key_frame_count == 3 and (instruction_dir / f"{video_id}.json").exists()


def _detect_platform(frame_path: Path) -> str:
    from PIL import Image
    with Image.open(frame_path) as img:
        width, height = img.size
    return "TikTok" if height > width else "YouTube"


def _build_multimodal_content(
    user_template: str,
    frame_paths: list[Path],
    topic: str,
    platform: str,
) -> list[dict]:
    filled = (
        user_template
        .replace("<FRAME_INPUTS_BLOCK>", _build_frame_inputs_block(len(frame_paths)))
        .replace("<KEY_FRAME_SPECIAL_RULES>", _build_key_frame_special_rules(len(frame_paths)))
        .replace("<TOPIC_TAG>", topic)
        .replace("<PLATFORM>", platform)
    )
    segments = filled.split("<image>")
    assert len(segments) == len(frame_paths) + 1, (
        f"Expected {len(frame_paths)} <image> markers, got {len(segments) - 1}"
    )

    content: list[dict] = []
    for i, segment in enumerate(segments):
        text = segment.strip()
        if text:
            content.append({"type": "text", "text": text})
        if i < len(frame_paths):
            b64 = encode_image_b64(frame_paths[i])
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            })
    return content


def _generate_instruction(
    client: OpenAI,
    system_prompt: str,
    user_content: list[dict],
    temperature: float,
    max_tokens: int,
    model: str = "Qwen/Qwen3.5-27B",
) -> dict:
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return parse_json_response(resp.choices[0].message.content)


def run(
    client: OpenAI,
    captions: dict[str, tuple[str | None, str | None]],
    instruction_dir: Path,
    exp_root: Path,
    prompts_dir: Path = Path("prompts"),
    force: bool = False,
    temperature: float = 0.6,
    max_tokens: int = 2048,
    model: str = "Qwen/Qwen3.5-27B",
    key_frame_count: int = 3,
) -> None:
    """Generate editing instructions -> instruction_dir/{video_id}.json"""
    system_prompt, user_template = _load_prompts(prompts_dir)
    video_frames = load_cleaned_frames(exp_root, key_frame_count)

    instruction_dir.mkdir(parents=True, exist_ok=True)

    print(f"[instruction_gen] Videos: {len(video_frames)}  |  Temperature: {temperature}")

    for video_id, frame_paths in video_frames.items():
        out_path = instruction_dir / f"{video_id}.json"
        meta_path = _instruction_meta_path(instruction_dir, video_id)

        if out_path.exists() and not force and _instruction_meta_matches(
            instruction_dir, video_id, key_frame_count
        ):
            print(f"[instruction_gen][{video_id}] skipping -- exists (use --force to overwrite)")
            continue

        chinese, english = get_topic(captions.get(video_id))
        topic = chinese or english
        if topic is None:
            print(f"[instruction_gen][{video_id}] skipping -- no topic tag")
            continue

        platform = _detect_platform(frame_paths[0])
        user_content = _build_multimodal_content(user_template, frame_paths, topic, platform)

        try:
            result = _generate_instruction(
                client, system_prompt, user_content, temperature, max_tokens, model=model,
            )
        except Exception as e:
            print(f"[instruction_gen][{video_id}] error -- {e}")
            continue

        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        save_json(meta_path, {"key_frame_count": key_frame_count})
        print(f"[instruction_gen][{video_id}] saved {out_path}")
