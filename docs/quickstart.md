# Setup and replay

Follow the [quick start](../README.md#run-locally) from a Bash shell in a fresh Python virtual environment. On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. For CUDA, install a compatible PyTorch and torchvision pair using the [PyTorch installation instructions](https://pytorch.org/get-started/locally/).

## Replay with DINOv2

Provide the official ViT-S/14 [backbone checkpoint](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth). The CLI verifies its SHA-256 digest. Replace the example path below with the local checkpoint path. The provided sequence uses a synthetic scene and an initial mask, so the local replay needs no API key.

```bash
vlm-tracking make-example synthetic-example
vlm-tracking replay synthetic-example/observations.npz \
  --initial-mask synthetic-example/initial_mask.npz \
  --weights /path/to/dinov2_vits14_pretrain.pth --device cpu
```

Add `--pace 1` to play the sequence at its recorded cadence through the live queue, `--output run.jsonl` to write results, or `--overlays overlays` to save images. Choose new output paths. By default, JSON Lines go to stdout.

## Connect a vision model

Choose a vision-capable endpoint compatible with the Chat Completions API. The [Qwen vision documentation](https://help.aliyun.com/zh/model-studio/qwen-vl-compatible-with-openai) lists endpoint and model options. Set the provider's HTTPS base URL ending in `/v1`, then choose a model available in that region. These commands use Bash:

```bash
export VLM_TRACKING_BASE_URL='https://YOUR-PROVIDER/compatible-mode/v1'
export VLM_TRACKING_MODEL='YOUR-VISION-MODEL'
read -rsp 'VLM API key: ' VLM_TRACKING_API_KEY; echo
export VLM_TRACKING_API_KEY
```

Use only a non-sensitive scene and an authorized provider. With `--allow-cloud-frame`, the initial RGB overview, candidate crops and query go to your chosen endpoint. The provider can charge for this request. Do not commit credentials or private recordings.

For language grounding on the recording created above, run:

```bash
vlm-tracking replay synthetic-example/observations.npz \
  --query 'Track the red object' --allow-cloud-frame \
  --weights /path/to/dinov2_vits14_pretrain.pth --device cpu
```

To use the camera instead, follow the [live command](../README.md#use-a-language-query) in the same shell. Use aligned depth and color with a visible support plane. Keep the target visible during initialization. When finished, run `unset VLM_TRACKING_API_KEY`.

## Interpret results

The initial request returns `selected`, `clarify` or `not_found`. A validated single selection starts one track. To clarify the request, run again with `--clarification 'the one near the left edge'`. Tracking makes no further VLM requests. A lost or provisional target has no confirmed box or 3D point. A valid 3D point describes the visible surface, not a full object pose.

See [JSONL fields](data-format.md), [identity checks](identity-policy.md), [offline replay measurements](validation-results.md) and [camera measurements](live-acceptance.md).
