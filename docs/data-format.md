# Input and output

## Offline RGB-D

`vlm-tracking replay` reads one short `.npz` with NumPy pickle loading disabled.

| Key | Shape | Meaning |
|---|---|---|
| `rgb` | `[T,H,W,3]`, uint8 | RGB channel order, not BGR |
| `depth` | `[T,H,W]`, floating point | Optical Z depth in metres, aligned pixel-for-pixel to color; zero or nonfinite values mean no valid depth |
| `time` | `[T]` | Strictly increasing observation timestamps in seconds |
| `intrinsics` | `[3,3]` | RGB pinhole optical intrinsics `[[fx,0,cx],[0,fy,cy],[0,0,1]]` for these image dimensions |
| `far` | scalar | Depth values at or above this sensor far limit are not valid 3D output |

Keep recordings short; replay loads arrays into memory. Use `--pace 1`
to dispatch timestamps on a host clock through the bounded live queue;
a lower multiplier slows the sampled stream. Paced replay is still
offline and may drop observations if processing is slower than dispatch. Rectify RGB and
depth together if distortion is significant. The camera must see a
dominant tabletop plane; the current segmenter considers approximately
0.08–1.4 m optical depth and foreground 5–300 mm above the estimated plane.
No robot/world coordinate transform or truth annotations are read.

The optional `--initial-mask` is a binary integer/bool `[H,W]` `.npy` or an
`.npz` with a `mask` array. It labels one visible object on the first frame.
It must cover enough DINO patches to initialize the local tracker. It is
mutually exclusive with a language query.

## JSONL records

- `run` names the source, encoder, identity policy and initialization mode.
  A supplied mask, mocked transport and loopback provider have distinct
  labels; a configured HTTPS endpoint is not by itself proof of real VLM
  behavior. The production encoder records its compute device, PyTorch/CUDA
  runtime and verified checkpoint hash. Record the GPU driver separately.
- `grounding`, if used, reports the first frame ID, result, request count
  and elapsed time. The only returned provider text written is a question
  when a clarification is needed. No API key or RGB is logged.
- `frame` contains one `target`: numerical local track ID, `tracked` or `lost`,
  state transition (`initialized`, `lost`, `reacquired`), and when confirmed,
  `roi_xyxy` (right/bottom exclusive) and `point_camera_m` when valid depth is
  available. The pixel box is not a pose. The point is the componentwise
  median projected from masked depth samples; +X right, +Y down, +Z
  forward in the color optical frame. It is not a measured object center.
  A coarse, ambiguous or provisional recovery match is not exposed as an
  aligned coordinate. The conservative policy requires two successive
  corroborated observations to mark a lost track as reacquired. It does
  not guarantee the physical identity of indistinguishable objects.
- `summary` includes steady local processing and frame-age p50/p95, not a
  camera benchmark. The first cold/init frame is excluded. With live and paced
  inputs, this report includes post-init elapsed time, delivered/dispatch FPS
  and post-init dropped frames. `host_queue_drop_ratio` is arrivals that
  displaced a pending frame divided by host arrivals in the measurement
  interval; it is null if no frame arrived in that interval and does not
  count losses before the host queue. Whole-run counts also include the initial
  phase. In live mode host frame age starts when the camera SDK hands off a frame, covers depth
  alignment, queueing and processing, and ends before output/overlay
  serialization. It is not sensor-to-display latency. `queue_dropped`
  counts observations displaced in the host’s single-slot queue;
  `sensor_sequence_gaps` indicates gaps in observed color frame numbers.
  `processing_only_fps` is the reciprocal mean processing time, not
  delivered camera FPS. Offline frame age starts at replay dispatch, not
  the original capture time. `identity_ms` is additional visual
  corroboration cost per frame, and is already included in processing time.

Track IDs are scoped to a run. Matching score is not a probability.
PNG overlays contain local RGB pixels and are written only on request.
