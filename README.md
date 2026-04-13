# Thumbnail Generation Pipeline

This repository is organized around one core execution path:

`run_pipeline.sh` -> `scripts/pipeline-python.sh` -> `pipeline.py` -> `stages/*` -> `modules/*`

Everything else should be treated as support tooling, evaluation code, or experiment utilities.

## Core Layout

```text
.
├── pipeline.py                 # End-to-end orchestration
├── run_pipeline.sh             # Generic repo-level entrypoint
├── modules/
│   ├── data.py                 # Dataset discovery, manifest loading, stage metadata
│   ├── diffusion.py            # Qwen-Image-Edit loading and GPU execution
│   ├── vlm.py                  # vLLM lifecycle and OpenAI-compatible client setup
│   ├── intensity_predictor.py  # CLIP-based user intensity profiling
│   └── metrics.py              # Runtime image quality metrics
├── stages/
│   ├── remove_text.py          # Stage 0
│   ├── instruction_gen.py      # Stage 1
│   ├── image_edit.py           # Stage 2
│   ├── add_text.py             # Stage 3
│   └── vlm_judge.py            # Candidate scoring / retry selection
├── scripts/
│   ├── pipeline-python.sh      # Runtime selection: venv / uv / system / apptainer
│   ├── vllm-launch.sh          # Dedicated vLLM server launcher
│   ├── vllm-healthcheck.sh     # vLLM readiness check
│   └── intensity_predictor.py  # Standalone intensity calibration / prediction CLI
├── prompts/                    # Instruction-generation prompts
├── config/vllm/profiles/       # vLLM launch profiles
├── requirements/               # Runtime dependency overlays
└── tests/                      # Core regression coverage
```

## Pipeline Stages

1. `remove_text`: clean the selected key frames.
2. `instruction_gen`: generate edit instructions from cleaned frames plus caption/topic.
3. `image_edit`: generate thumbnail edits across intensity levels.
4. `add_text`: optionally overlay title text.
5. `metrics`: compute runtime quality metrics for outputs.

`pipeline.py --stage -1` runs the full pipeline. Individual stages can be run with `--stage 0..4`.

## Run

Use the generic wrapper:

```bash
./run_pipeline.sh imgs/original_dataset/Tiktok --exp-name thumbnail_demo
```

Useful flags:

```bash
./run_pipeline.sh imgs/UserStudy \
  --exp-name userstudy_run \
  --auto-intensity \
  --diffusion-devices 0,1 \
  --vlm-model-variant fp8
```

`pipeline.py` now resolves intensity assets with deploy-safe defaults:

- artifacts: `artifacts/intensity_predictor`
- reference thumbnails: `imgs/thumbnail_ref`
- user history: sibling dataset root named `*_hisclick`

Examples:

- `imgs/original_dataset` -> `imgs/original_dataset_hisclick`
- `imgs/UserStudy` -> `imgs/UserStudy_hisclick`
- `imgs/original_dataset/Tiktok` -> `imgs/original_dataset_hisclick`

## Deployment Notes

- `scripts/pipeline-python.sh` chooses the runtime automatically. Override with `PIPELINE_RUNTIME=venv|uv|system|apptainer`.
- `start_vllm.sh` launches a dedicated vLLM server when you want to serve the VLM outside the pipeline-managed lifecycle.
- `eval/`, `figs/`, and user-study helper scripts are not part of the core runtime path.
