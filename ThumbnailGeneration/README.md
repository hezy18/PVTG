# Thumbnail Generation Pipeline

This directory contains both stages of PVTG:

- Personalized highlight retrieval runs from `PHD/main.py` and produces per-shot scores for each user and video.
- Personalized thumbnail generation runs through the editing pipeline below using selected frame paths.

The generation execution path is:

`run_pipeline.sh` -> `scripts/pipeline-python.sh` -> `pipeline.py` -> `stages/*` -> `modules/*`

`eval/`, figures, and user-study helper scripts provide evaluation and experiment utilities.

## Highlight Retrieval

Set `dataset.root` in `PHD/configs/ims.yaml` to the prepared feature and interaction-index directory. Each sample must include `video_text_embedding` (512 dimensions by default), alongside user/video IDs, highlight labels, and preference history. Then run:

```bash
cd PHD
python main.py --dataset ims --device cuda --seed 42 --is_save_preds 1
```

The output is a score list for each `(user_id, video_id)` pair. To run generation, map ranked shot indices to representative frame paths and prepare a dataset directory containing:

```text
<dataset>/
├── sampled_vids.json
├── video_captions.json
└── vids/<video_id>/<frame_filename>.jpg
```

For user-specific inputs, `sampled_vids.json` has the form `{user_id: {video_id: [ranked_frame_paths]}}`. The raw retrieval score JSON is not a frame-path manifest. Data preprocessing, ID mapping, and score-to-frame conversion are supplied separately.

## Core Layout

```text
.
├── PHD/                        # Paper Stage 1: personalized highlight retrieval
├── pipeline.py                 # End-to-end orchestration
├── run_pipeline.sh             # Generic repo-level entrypoint
├── modules/
│   ├── data.py                 # Dataset discovery, manifest loading, stage metadata
│   ├── diffusion.py            # Qwen-Image-Edit loading and GPU execution
│   ├── vlm.py                  # vLLM lifecycle and OpenAI-compatible client setup
│   ├── intensity_predictor.py  # CLIP-based user intensity profiling
│   └── metrics.py              # Runtime image quality metrics
├── stages/
│   ├── remove_text.py
│   ├── instruction_gen.py      # Step 1
│   ├── image_edit.py           # Step 2
│   ├── add_text.py             # Step 3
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

The stage numbers below are internal steps of the paper's thumbnail generation stage. They are separate from the paper's Stage 1 highlight retriever in `PHD/`.

1. `remove_text`: clean the selected key frames.
2. `instruction_gen`: generate edit instructions from cleaned frames plus caption/topic.
3. `image_edit`: generate thumbnail edits across intensity levels.
4. `add_text`: optionally overlay title text.
5. `metrics`: compute runtime quality metrics for outputs.

`pipeline.py --stage -1` runs the full pipeline. Individual stages can be run with `--stage 0..4`.

## Run

Run the generation commands from `ThumbnailGeneration` using the generic wrapper:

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

## Deployment Notes

- `scripts/pipeline-python.sh` chooses the runtime automatically. Override with `PIPELINE_RUNTIME=venv|uv|system|apptainer`.
- `start_vllm.sh` launches a dedicated vLLM server when you want to serve the VLM outside the pipeline-managed lifecycle.
- `eval/`, `figs/`, and user-study helper scripts are not part of the core runtime path.
