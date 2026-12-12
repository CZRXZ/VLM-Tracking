# VLM-Tracking

**OPVP · Real-time open-vocabulary object tracking in RGB-D sequences**

[中文说明](README_CN.md) · [Quick start](#replay-rgb-d-locally) · [Input and output](docs/data-format.md)

> Find the mug on the table.

VLM-Tracking is the **perception module of OPVP**. We use a vision-language model to select the target once. DINOv2 then tracks that instance locally across RGB-D frames without streaming video to the cloud.

## The same mug after occlusion

| Frame 0 · ID 1 | Frame 12 · Occluded | Frame 26 · ID 1 |
| :---: | :---: | :---: |
| ![OPVP tracks the teal mug in the center of the MuJoCo scene](docs/assets/opvp-000.png) | ![An occluder hides the mug and OPVP withholds the box](docs/assets/opvp-012.png) | ![OPVP reacquires the mug on the left with track ID 1](docs/assets/opvp-026.png) |

In MuJoCo, we moved the mug while it was completely hidden. OPVP stopped reporting a box during the occlusion. By frame 26 it had found the mug again in the upper left, still under **track ID 1**.

## How the target is selected

For the same experiment, we sent the vision-language model the numbered scene and five candidate crops below. It selected **region 3**, the teal mug. The region number identifies the initial mask. The tracker assigns a separate ID to the object.

<p align="center">
  <img src="docs/assets/opvp-candidates.jpg" width="480" alt="OPVP MuJoCo candidate sheet with the teal mug labeled as region 3 among five regions">
</p>

Each confirmed observation includes a track ID, a 2D box and, when depth is valid, a 3D surface point in camera coordinates.

![Conceptual schematic: the cloud VLM selects region 3. The local tracker uses DINOv2 features to follow the mug under track ID 1.](docs/assets/opvp-pipeline.svg)

*Conceptual schematic. Only the initial RGB collage and query go to the cloud. Depth and subsequent frames stay local.*

## Replay RGB-D locally

Use **Python 3.10+** and the official [DINOv2 ViT-S/14 checkpoint](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth). Save the checkpoint in the cloned repository directory before running `replay`. The example uses a first-frame mask and runs on CPU without an API key.

```bash
git clone https://github.com/CZRXZ/VLM-Tracking.git
cd VLM-Tracking
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
vlm-tracking make-example example
vlm-tracking replay example/observations.npz \
  --initial-mask example/initial_mask.npz \
  --weights ./dinov2_vits14_pretrain.pth --device cpu \
  --output tracks.jsonl --overlays overlays
```

`make-example` generates a short sequence separate from the OPVP simulation above. After replay, open `tracks.jsonl` for per-frame states and coordinates, or view the annotated frames in `overlays/`.

To use your own [RGB-D recording](docs/data-format.md#offline-rgb-d), supply its initial mask or [select the target by description](docs/quickstart.md#connect-a-vision-model). With `--allow-cloud-frame`, only the initial RGB candidate sheet and your query go to the configured provider.

[Replay guide](docs/quickstart.md) · [Identity checks](docs/identity-policy.md) · [Apache-2.0](LICENSE) · [Scene credits](THIRD_PARTY_NOTICES.md#simulation-images)
