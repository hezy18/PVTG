# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Research-level tool for generating YouTube/TikTok video thumbnails from key frames using Qwen-Image-Edit. The pipeline removes text/watermarks, generates VLM-driven editing instructions, applies image edits, adds title text, and scores candidates via a VLM judge with automatic retry for low-quality outputs.

## Usage
```bash
python pipeline.py imgs                      # Full pipeline on all datasets under imgs/
python pipeline.py imgs --stage 2             # Run only stage 2 (image_edit)
python pipeline.py imgs --num-candidates 3   # 3 candidates per step (default)
python pipeline.py imgs --max-retries 3      # Retry low-scoring outputs up to 3 times
python pipeline.py imgs --vlm-base-url http://localhost:8000/v1  # Use external vLLM server
python pipeline.py imgs --skip-metrics       # Skip final metric computation
```

Stages: 0=remove_text, 1=instruction_gen, 2=image_edit, 3=add_text, 4=metrics

## Project Structure
```
pipeline.py                  # End-to-end orchestrator (single entry point)
modules/
  diffusion.py               # Qwen-Image-Edit pipeline: load, run, helpers
  vlm.py                     # vLLM server lifecycle + OpenAI client helpers
  data.py                    # Data loading: dataset discovery, frames, captions, JSON I/O
  metrics.py                 # LPIPS, CLIP-Score, CLIP-IQA
stages/
  remove_text.py             # Stage 1: watermark/text removal
  instruction_gen.py         # Stage 2: VLM instruction generation
  image_edit.py              # Stage 3: execute editing instructions
  vlm_judge.py               # Scoring and candidate selection (used after each stage)
  add_text.py                # Stage 4: add title text overlay
prompts/
  system_prompt.md           # VLM system prompt for instruction generation
  user_prompt.md             # VLM user prompt template
```

## Output
```
output/{exp_name}/{dataset}/<video_id>/text_removed/{idx}_{seed}.jpg  # Stage 0
output/{exp_name}/{dataset}/instruction/{video_id}.json               # Stage 1
output/{exp_name}/{dataset}/<video_id>/image_edit/cover_*.jpg         # Stage 2
output/{exp_name}/{dataset}/<video_id>/text_added/cover_*.jpg         # Stage 3
output/{exp_name}/{dataset}/pipeline_summary.json                     # Stage 4
```

## Data Layout
```
imgs/
  Youtube/                                      # Per-platform dataset directories
    sampled_vids.json                           # {video_id: [frame_paths...]}
    video_captions.json                         # {video_id: "caption string"}
    vids/<video_id>/shot_*.jpg                  # Source frames
  Tiktok/
    sampled_vids.json                           # {video_id: [frame_paths...]}
    video_captions.json                         # {video_id: ["chinese", "english"]}
    vids/<video_id>/shot_*.jpg                  # Source frames
```

Frame paths in `sampled_vids.json` are normalized at load time: only the filename is extracted and resolved as `{dataset_dir}/vids/{video_id}/{filename}`.

## Code Style
- Research-level code: keep it concise, flat, and readable
- Prefer plain functions over classes
- Shared code lives in `modules/`, stage-specific logic in `stages/`
- Each stage exposes a `run()` function; no stage loads its own models
- The project uses `uv` for dependency management (Python 3.13+)
- Use fixed seeds for reproducibility; retry loop increments seeds automatically
