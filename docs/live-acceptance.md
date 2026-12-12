# Live acceptance: actual cloud grounding, identity and latency

This is a **maintainer procedure**, not a promise that these steps have
already passed. No sample is uploaded by the hardware check, offline
replay, or local HTTPS tests. A language query with `--allow-cloud-frame`
sends a full initial RGB view with candidate crops and the query to the
chosen vision provider and may incur a charge. Use an approved provider,
authorized billing and a non-sensitive scene. Do not record or distribute
someone else's image or assets without permission.

## Preconditions

1. Install a matching PyTorch/torchvision CUDA pair for the target machine and
   the `realsense` extra. Connect a supported RealSense camera and run
   `python scripts/check_hardware.py`. The check lists availability, not
   serial numbers, and does not start the camera. CUDA available and a
   detected camera do not by themselves prove throughput.
2. Install the exact reviewed build and the verified ViT-S/14 checkpoint.
   Use a clear tabletop in the operating range with aligned color and depth.
3. Choose a vision model and HTTPS Chat Completions endpoint documented for
   your account. Set `VLM_TRACKING_BASE_URL`, `VLM_TRACKING_MODEL` and
   `VLM_TRACKING_API_KEY` locally as shown in the README. Do not put the key
   into commands, logs, screenshots, the ZIP or the repository.
4. Prespecify the demonstration's operating envelope and success criteria
   *before* recording. For example: a RealSense 640×480 color stream at
   15 FPS, at least 10 processed frames/s and post-init P95 host frame age
   at most 200 ms, fewer than 20% displaced host frames for a steady
   tabletop run. This is a proposed envelope to test, not an observed
   result or a universal real-time threshold.

## Observe the initial grounder

Run a clear-selection try, an ambiguous try with two matching items, and
a no-match try on a reserved non-sensitive scene. Save only authorized
evidence. The CLI reports the cloud result, initial frame ID and elapsed
time. Verify the selected region visually in the first overlay and
compare it with the stated description. No-match/clarify attempts must
make no track; malformed or failed replies must abort. The Python
loopback TLS tests are not a replacement for these semantic checks.

For a clear language query with a real camera and GPU, for example:

```bash
vlm-tracking live --query 'Track the diagonally striped cup near the left edge' \
  --allow-cloud-frame --weights /path/to/dinov2_vits14_pretrain.pth \
  --device cuda --width 640 --height 480 --fps 15 --max-frames 900 \
  --output live-clear.jsonl --overlays live-clear-overlays
```

Use a new output path. The overlays contain camera RGB and add file I/O;
omit them for a separate timed run. Keep the target and view stable until
the terminal emits the grounding and initialization records. A delayed
cloud reply belongs to the old snapshot, never to the newest numbered
region. There is no automatic repeat submission.

## Verify tracking and timing separately

- In the clear-selection trial move the target while visible, fully hide it
  or move it out of view with a remaining distractor, then return the same
  instance at a different position. Repeat on more than one object and use
  a visually similar distractor in at least one trial. If exact twins
  substitute for each other, RGB-D may not determine identity; record
  this as a limitation, not as proof of correct tracking.
- Independently label visible/absent intervals and the actual object's
  bounds from the authorized recording, not from the track ID. Review
  misidentification, visible abstention, loss and delayed same-ID recovery.
  Lost/provisional recovery frames should have no confirmed box/3D point.
- For timing record at least 60 seconds *after* cloud initialization in a
  fresh output without overlays. Record camera/stream, frame rate,
  processor/GPU, model, software and driver versions, local processing time
  and host frame age (P50/P95), delivered FPS, host queue drops, and color
  sequence gaps. Initial cloud time is separate. Host age is not sensor
  exposure-to-display latency. Report actual values, even if the preset
  envelope is missed.
- Repeat the same CLI downstream of an installed wheel from a fresh
  environment. The wheel and package install are checked independently of
  whether the hardware/provider gate passes.

## Reporting

When publishing new measurements, identify the tested build and exact
setup, and include outcomes for all real cases, including failures.
Do not use these instructions as evidence that the tests already passed.
