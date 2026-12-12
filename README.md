# VLM-Tracking · Real-time open-vocabulary object tracking

**Describe it once. Track the same object as it moves.**

[中文说明](README_CN.md) · [Run the local example without an API key](#replay-rgb-d-locally) · [Use your own RGB-D recording](docs/quickstart.md#use-your-own-recording)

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

The CLI generates an **eight-frame synthetic sequence** with a red target. This is a separate example from the MuJoCo mug experiment above. It starts from a supplied mask and runs on a CPU without a camera or an API key.

Use Python 3.10 or later. The commands below are for Bash. [Windows PowerShell instructions](docs/quickstart.md#windows-powershell) are also available.

```bash
git clone https://github.com/CZRXZ/VLM-Tracking.git
cd VLM-Tracking
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Save the official [DINOv2 ViT-S/14 checkpoint](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) in the repository root under its original filename. Use fresh paths for the example directory and outputs.

```bash
vlm-tracking make-example example
vlm-tracking replay example/observations.npz \
  --initial-mask example/initial_mask.npz \
  --weights ./dinov2_vits14_pretrain.pth --device cpu \
  --output tracks.jsonl --overlays overlays
python scripts/check_synthetic_identity.py tracks.jsonl
```

### Compare frames 4 and 5

Open `overlays/000004.png` and `overlays/000005.png`. The red object is back in frame 4, so why is there no green mask yet? After losing a target, the tracker waits for two consecutive observations that agree before it reports a position again.

Here are selected fields from this example’s `tracks.jsonl`, with 3D coordinates rounded to the nearest millimeter.

```jsonl
{"frame_id":4,"target":{"track_id":1,"state":"lost","reason":"identity_recovery_pending","roi_xyxy":null,"point_camera_m":null}}
{"frame_id":5,"target":{"track_id":1,"state":"tracked","event":"reacquired","roi_xyxy":[80,58,144,114],"point_camera_m":[-0.046,-0.029,0.630]}}
```

- **Can I use this position?** Check `state` first. A `lost` track retains its ID but has no confirmed box or 3D point. The `reacquired` event marks the transition back to tracking.
- **What do the coordinates mean?** `roi_xyxy` is a box in pixels. With valid depth, `point_camera_m` estimates a point on the visible surface in camera coordinates, in meters. It is not an object center or a full pose.

## Select the target by description

The [provider guide](docs/quickstart.md#connect-a-vision-model) includes complete commands with a secure key prompt. Here is the replay step alone, using the same example. Replace `--initial-mask` with `--query` and `--allow-cloud-frame`:

```bash
vlm-tracking replay example/observations.npz \
  --query 'Track the red object' --allow-cloud-frame \
  --weights ./dinov2_vits14_pretrain.pth --device cpu
```

This sends the initial RGB candidate sheet and your query to your chosen provider, which may charge for the request. Tracking makes no further VLM calls. For [your own recording](docs/quickstart.md#use-your-own-recording), start with a visible target, a clear tabletop, and aligned RGB and depth.

[Quick start](docs/quickstart.md) · [Input and output](docs/data-format.md) · [Identity checks](docs/identity-policy.md) · [Apache-2.0](LICENSE) · [Scene credits](THIRD_PARTY_NOTICES.md#simulation-images)
