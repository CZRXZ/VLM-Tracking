# VLM-Tracking · Real-time open-vocabulary object tracking

**Describe it once. Track the same object as it moves.**

[中文说明](README_CN.md) · [Replay the mug without an API key](#replay-rgb-d-locally) · [Use your own RGB-D recording](docs/quickstart.md#use-your-own-recording) · [Results](docs/experiments/results.md)

## The same mug after occlusion

> Find the mug on the table.

| Frame 0 · Center | Frame 12 · Fully hidden | Frame 26 · Upper left |
| :---: | :---: | :---: |
| ![The teal mug in the center is marked as track 1](docs/assets/opvp-000.png) | ![The mug is completely hidden and the tracker withholds its box](docs/assets/opvp-012.png) | ![The mug has moved to the upper left and is marked as track 1 again](docs/assets/opvp-026.png) |

*Original OPVP experiment in MuJoCo. We moved the mug while it was out of sight. The tracker stopped reporting a box during the occlusion. By frame 26 it had located the mug again under the same track ID.*

VLM-Tracking is the standalone perception module from OPVP. Describe one tabletop object in your own words, without choosing a label from a fixed list. A cloud vision-language model (VLM) identifies the target once. DINOv2 then tracks that instance locally, keeping depth data and subsequent video frames on your device.

## Why region 3 and track 1?

This is the candidate sheet from the same experiment. The overview preserves the layout of the scene, while the five close-ups show what each candidate looks like. The VLM selected **region 3**, the teal mug.

<p align="center">
  <img src="docs/assets/opvp-candidates.jpg" width="480" alt="Numbered MuJoCo scene above five candidate crops from the same experiment. Region 3 is the teal mug.">
</p>

**A region number belongs to one frame. A track ID follows the object across frames.** The local tracker uses the first-frame mask for region 3 to initialize track 1. It can then follow the mug to a new location without asking the VLM to find it again.

### From a description to a position

![Conceptual schematic: the cloud VLM selects region 3. The local tracker uses DINOv2 features to follow the mug as track ID 1.](docs/assets/opvp-pipeline.svg)

1. **Find candidates locally.** The system estimates the tabletop from aligned color and depth, separates the objects above it, and combines a numbered overview and individual crops into one RGB image.
2. **Ask the VLM once.** With cloud selection enabled, the provider receives the image and your query. The model can select a region, ask for clarification, or report no match. Only a single validated selection starts a track.
3. **Check identity locally.** The tracker compares DINOv2 features with saved views and checks color, shape, and available texture against the first observation. Unconfirmed matches neither update memory nor produce coordinates.

## Replay RGB-D locally

Replay the **same 36 RGB-D observations** shown above. The supplied mask selects the mug in frame 0. You need a CPU, the recording and the DINOv2 weights. No API key, camera or simulator is required.

Use Python 3.10 or later. The commands below are for Bash. [Windows PowerShell instructions](docs/quickstart.md#windows-powershell) are also available.

```bash
git clone https://github.com/CZRXZ/VLM-Tracking.git
cd VLM-Tracking
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Save the official [DINOv2 ViT-S/14 checkpoint](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) in the repository root under its original filename. Extract the [36-frame mug sequence](https://github.com/CZRXZ/VLM-Tracking/releases/download/v0.1.0-alpha.2/opvp-mug-rgbd-36.zip) (48.5 MiB) into a new `mug/` directory in the repository root. The [release notes](https://github.com/CZRXZ/VLM-Tracking/releases/tag/v0.1.0-alpha.2) include the ZIP checksum.

```bash
vlm-tracking replay mug/observations.npz \
  --initial-mask mug/initial_mask.npz \
  --weights ./dinov2_vits14_pretrain.pth --device cpu \
  --output mug-tracks.jsonl --overlays mug-overlays
```

### What happens when the mug comes back?

Open `mug-overlays/000012.png` and `mug-overlays/000026.png`. In our alpha.2 CPU replay, the mug was hidden in frames 12–23. It reappeared in frame 24. The tracker waited for two consecutive identity checks to agree, then highlighted the mug in green in frame 26. The images above use the original OPVP renderer.

Selected fields from `mug-tracks.jsonl`, with 3D coordinates rounded to the nearest millimeter:

```jsonl
{"frame_id":12,"target":{"track_id":1,"state":"lost","roi_xyxy":null,"point_camera_m":null}}
{"frame_id":26,"target":{"track_id":1,"state":"tracked","event":"reacquired","roi_xyxy":[218,64,395,210],"point_camera_m":[-0.101,-0.098,0.589]}}
```

- **Can I use this position?** Check `state` first. A `lost` track retains its ID but has no confirmed box or 3D point. The `reacquired` event marks the transition back to tracking.
- **What do the coordinates mean?** `roi_xyxy` is a box in pixels. With valid depth, `point_camera_m` estimates a point on the visible surface in camera coordinates, in meters. It is not an object center or a full pose.

## Select the target by description

The [provider guide](docs/quickstart.md#connect-a-vision-model) includes complete commands with a secure key prompt. Here is the replay step alone, using the same mug recording. Replace `--initial-mask` with `--query` and `--allow-cloud-frame`:

```bash
vlm-tracking replay mug/observations.npz \
  --query 'Find the mug on the table.' --allow-cloud-frame \
  --weights ./dinov2_vits14_pretrain.pth --device cpu
```

This sends the initial RGB candidate sheet and your query to your chosen provider, which may charge for the request. Tracking makes no further VLM calls. For [your own recording](docs/quickstart.md#use-your-own-recording), start with a visible target, a clear tabletop, and aligned RGB and depth.

## What helps after occlusion?

In our archived OPVP v2 wrist-view study, the full tracker recovered the target in **26 of 27** reappearance events. Freezing memory writes brought that count to **23 of 27**. The paired comparison on the left used a separate set of scenes and methods with different sensor inputs.

| [Paired comparison · 18 sequences](docs/experiments/results.md#paired-comparison) | [Component ablation · 36 sequences](docs/experiments/results.md#component-ablation) |
| :---: | :---: |
| [![OPVP and SAM 2.1 across three simulated scene changes](docs/experiments/figures/comparison.png)](docs/experiments/results.md#paired-comparison) | [![Six OPVP configurations and a 2D reference compared on visibility, false locks and recovery](docs/experiments/figures/ablation.png)](docs/experiments/results.md#component-ablation) |

[MuJoCo results, scoring rules and MATLAB plots](docs/experiments/results.md)

[Quick start](docs/quickstart.md) · [Eight-frame check](docs/quickstart.md#eight-frame-check) · [Input and output](docs/data-format.md) · [Identity checks](docs/identity-policy.md) · [Apache-2.0](LICENSE) · [Scene credits](THIRD_PARTY_NOTICES.md#simulation-images)
