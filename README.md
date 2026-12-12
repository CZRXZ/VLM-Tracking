# VLM-Tracking

**Real-time open-vocabulary object tracking for RGB-D scenes.**

[中文说明](README_CN.md) · [Quick start](#run-locally) · [Live camera](#use-a-language-query) · [Output format](docs/data-format.md)

> Track the mug to the left of the keyboard.

Move the mug to the other side of the desk. The target is still the mug you picked, not the next object that enters its old spot.

VLM-Tracking turns a natural-language description into a persistent track. A cloud vision-language model selects the target once. DINOv2 then follows that instance locally, without streaming video to the cloud.

## From a sentence to a 3D point

| Stage | What happens |
| --- | --- |
| **Select** | RGB-D segmentation separates the objects on the table. The VLM sees one numbered overview with close-ups and selects the region matching your request. |
| **Follow** | Local visual features and appearance memory keep the track tied to the selected instance across views. After an occlusion, the tracker checks identity before restoring the original ID. |
| **Locate** | Each confirmed observation gives you a track ID, a 2D bounding box and, with valid depth, a 3D surface point in the camera frame. Read the results as JSON Lines or save overlays. |

## Run locally

Try the built-in offline demo with **Python 3.10+**. It runs on CPU without a camera, API key or model download.

```bash
git clone https://github.com/CZRXZ/VLM-Tracking.git
cd VLM-Tracking
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
vlm-tracking smoke
```

The demo uses a synthetic scene and fixture responses. For a full local replay with the official DINOv2 checkpoint, follow the [replay guide](docs/quickstart.md#replay-with-dinov2).

## Use a language query

Connect an aligned RGB-D camera, configure [your vision endpoint and DINOv2 weights](docs/quickstart.md#connect-a-vision-model), and run:

```bash
python -m pip install -e ".[realsense]"
vlm-tracking live --query 'Track the mug to the left of the keyboard' \
  --allow-cloud-frame --weights /path/to/dinov2_vits14_pretrain.pth \
  --device cuda --max-frames 300
```

`--allow-cloud-frame` sends the initial RGB candidate sheet and your instruction to the configured provider. Depth and subsequent tracking frames stay local.

<img src="docs/assets/wrist-camera-rgb.png" width="440" alt="RealSense wrist camera view with a checkerboard between the two gripper fingers">

*Camera view from the project’s RealSense wrist camera during hand–eye calibration.*

[Setup and replay](docs/quickstart.md) · [RGB-D and JSONL formats](docs/data-format.md) · [Apache-2.0](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
