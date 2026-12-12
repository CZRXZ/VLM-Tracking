# VLM-Tracking

**Real-time tracking of open-vocabulary objects from natural-language instructions.**

**“Track the red mug with the white pattern.”** If it moves to the other side of the desk, the target is still the same mug, not whatever is now closest to its starting position.

![A simulated desk with six numbered candidates, including the red patterned mug (1) and the teal mug (2)](docs/assets/tabletop-candidates.png)

*Historical MuJoCo illustration: the request refers to candidate 1. This is an example of how to specify a target, not a live camera image or an alpha.2 model prediction. [Scene credits](THIRD_PARTY_NOTICES.md#illustration-credits).*

VLM-Tracking uses a cloud vision-language model to identify one object in an RGB-D view, then tracks that specific instance locally using frozen DINOv2 features. It keeps a bounded appearance memory, checks the candidate against visual evidence from the first observation, and reports loss rather than emitting an unconfirmed position. Two consistent local observations can reacquire a lost track under its original ID.

The cloud sees the initial RGB candidate sheet only, not the continuous tracking stream. No robot, ROS, simulator, or trained project-specific model is required.

[中文说明](README_CN.md) · [Input and output](docs/data-format.md) · [Verification and release gates](docs/release-checklist.md) · [Live acceptance](docs/live-acceptance.md)

> **Experimental alpha.** Real-time performance is the design goal, not a measured claim for this build. The [validation report](docs/validation-results.md) covers synthetic sequences with official DINOv2 weights and a scripted HTTPS endpoint. Real cloud-provider behavior and physical RGB-D camera/GPU performance are not yet verified.

## How it works

![Three-step diagram: RGB-D region proposals, one cloud VLM selection, and local DINOv2 tracking](docs/assets/pipeline.svg)

![Numbered synthetic RGB-D overview above cutouts of two candidate regions](docs/assets/grounding-sheet.png)

The candidate sheet is rendered by the grounding code from the included synthetic RGB-D sample. It shows the exact format sent to the VLM, but this image was **not uploaded** and no cloud model was called to make it.

| Frame 0: initialize | Frame 2: target absent | Frame 5: same ID recovered |
|:--:|:--:|:--:|
| ![Tracked red target at initialization](docs/assets/track-initialized.png) | ![Only the blue distractor is visible, no target box or coordinate](docs/assets/track-lost.png) | ![The red target is reacquired in a new position](docs/assets/track-recovered.png) |

These are outputs of the official DINOv2 checkpoint on the shipped synthetic sequence. This replay starts from a supplied mask; it does not demonstrate cloud grounding or a physical camera. On frame 4 the target first reappears, but remains unconfirmed until the next corroborating frame.

## Run locally

Use Python 3.10+. This candidate was checked on Linux with Python 3.12, PyTorch 2.6.0 and torchvision 0.21.0. For CUDA, install the matching torch and torchvision builds using the [PyTorch installation instructions](https://pytorch.org/get-started/locally/) before installing the package.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[test]"
vlm-tracking smoke
python -m pytest
```

The smoke is **synthetic**: it exercises candidate segmentation, candidate-sheet creation, the VLM adapter with an injected response, the local tracker, loss, and recovery. It uses fixture features, not DINOv2, and does not download anything or call a VLM. The integration tests also make actual HTTPS requests to a loopback fixture using ephemeral test certificates and dummy credentials; they never call Qwen.

For **actual DINOv2**, provide the official ViT-S/14 [backbone checkpoint](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth). The CLI verifies SHA-256 and does not automatically download weights. The generated example is a short synthetic sequence, not measured camera data:

```bash
vlm-tracking make-example synthetic-example
vlm-tracking replay synthetic-example/observations.npz \
  --initial-mask synthetic-example/initial_mask.npz \
  --weights /path/to/dinov2_vits14_pretrain.pth --device cpu
```

This replay starts with a **supplied mask**, not language grounding. Add `--pace 1` to replay at the captured cadence through the live queue and measure host frame age/drops. It remains a replay, not a camera test. Add `--output run.jsonl` or `--overlays overlays` with new paths; otherwise JSON lines go to stdout and no images are saved.

## Use a language query

Configure a vision-capable **OpenAI-compatible Chat Completions** endpoint. The initial RGB view, numbered candidate crops, and your query will be sent to this endpoint on opt-in. Use a non-sensitive recording and an API key you control. The [Alibaba Cloud Qwen vision documentation](https://help.aliyun.com/zh/model-studio/qwen-vl-compatible-with-openai) lists region-specific endpoints and compatible models; choose the base URL ending in `/v1` and model available to your account.

```bash
export VLM_TRACKING_BASE_URL='https://YOUR-PROVIDER/compatible-mode/v1'
export VLM_TRACKING_MODEL='YOUR-VISION-MODEL'
read -rsp 'VLM API key: ' VLM_TRACKING_API_KEY; echo
export VLM_TRACKING_API_KEY

vlm-tracking replay synthetic-example/observations.npz \
  --query 'Track the red object' --allow-cloud-frame \
  --weights /path/to/dinov2_vits14_pretrain.pth
unset VLM_TRACKING_API_KEY
```

A request returns `selected`, `clarify`, or `not_found`. Only a unique, validated selection initializes a track on that same observation. For clarification, rerun with `--clarification 'the one near the left edge'`. The command does not retry automatically, upload depth, or make any additional VLM calls while tracking.

The experimental RealSense path uses aligned RGB and depth; it has not been physically validated in this alpha:

```bash
python -m pip install -e ".[realsense]"
vlm-tracking live --query 'Track the red mug' --allow-cloud-frame \
  --weights /path/to/dinov2_vits14_pretrain.pth --device cuda --max-frames 300
```

Configure the provider again if the key was unset. Keep the target visible until initialization completes. Current scope is **one** target, a visible tabletop support plane and aligned depth. Lost targets have no confirmed box or 3D output. The 3D point when tracked is a visible surface estimate in camera coordinates, not a pose. This tracker can abstain on appearance changes and cannot reliably distinguish visually identical instances after loss. No robot control or downstream safety guarantee is provided.

## Rights and reuse

The project code is licensed under the [Apache License 2.0](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for separately obtained dependencies and the pretrained checkpoint.
