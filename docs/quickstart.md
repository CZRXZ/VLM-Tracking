# Replay an RGB-D sequence

Start with [the local example](../README.md#replay-rgb-d-locally) in a Python 3.10+ virtual environment. The examples use Bash. In Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. For CUDA, install a compatible PyTorch and torchvision pair using the [PyTorch installation instructions](https://pytorch.org/get-started/locally/) and replace `--device cpu` with `--device cuda`.

## Replay with DINOv2

Use the official [DINOv2 ViT-S/14 checkpoint](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth). The CLI checks its SHA-256 digest. The examples below assume you saved it in the repository root.

To replay a recording from a simulator, export an [aligned RGB-D sequence](data-format.md#offline-rgb-d) and a binary mask for one object in its first frame. The command below expects these files in `recording/`. Mask initialization keeps the entire run local.

```bash
vlm-tracking replay recording/observations.npz \
  --initial-mask recording/initial_mask.npz \
  --weights ./dinov2_vits14_pretrain.pth --device cpu
```

By default the CLI writes JSON Lines to stdout. Add `--output run.jsonl` to save the results or `--overlays overlays` to export annotated images. Use new output paths. Add `--pace 1` to dispatch observations at the recorded cadence.

## Connect a vision model

To select the object by name instead of supplying a mask, configure a vision model that supports the Chat Completions API. The [Qwen vision documentation](https://help.aliyun.com/zh/model-studio/qwen-vl-compatible-with-openai) lists endpoint and model options. Use your provider's HTTPS base URL ending in `/v1` and a model available in that region.

```bash
export VLM_TRACKING_BASE_URL='https://YOUR-PROVIDER/compatible-mode/v1'
export VLM_TRACKING_MODEL='YOUR-VISION-MODEL'
read -rsp 'VLM API key: ' VLM_TRACKING_API_KEY; echo
export VLM_TRACKING_API_KEY
```

Use a non-sensitive recording and an authorized provider. With `--allow-cloud-frame`, the initial RGB overview, candidate crops and query go to the chosen endpoint. The provider can charge for the request. Keep credentials and private recordings out of the repository.

For a recording containing a mug, run:

```bash
vlm-tracking replay recording/observations.npz \
  --query 'Find the mug on the table.' --allow-cloud-frame \
  --weights ./dinov2_vits14_pretrain.pth --device cpu
```

Tracking makes no further VLM requests. When finished, run `unset VLM_TRACKING_API_KEY`.

## Interpret results

The initial request returns `selected`, `clarify` or `not_found`. A validated selection starts one track. To clarify the request, run again with `--clarification 'the one near the left edge'`. A lost or provisional target has no confirmed box or 3D point. A valid 3D point describes the visible surface, not a full object pose.

See [JSONL fields](data-format.md#jsonl-records), [identity checks](identity-policy.md) and [offline replay measurements](validation-results.md).
