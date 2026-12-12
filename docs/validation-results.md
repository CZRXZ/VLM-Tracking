# Candidate validation

These data establish local engineering behavior, not a live deployment claim.

## Fresh install

Built `0.1.0a2` as a wheel and installed it into a new Python 3.12 virtual
environment with PyTorch 2.6.0 CPU and torchvision 0.21.0 CPU. All **52 tests**
passed with the official local checkpoint enabled, including both scripted
HTTPS/real-weights CLI runs. The command was run from outside the source
directory. `pip check` reported no broken requirements.

## Original failure and regression

In the original policy, DINOv2 replay assigned track 1 to the blue
distractor on both frames when the red target was absent. A memory-write
veto was not enough: the wrong observation was still exposed as tracked.
The conservative policy applies a first-observation appearance veto
before publishing a confirmation or updating memory. Reacquisition
requires two successive corroborating observations.

Replay through the installed command uses the SHA-256-verified official
ViT-S/14 checkpoint. Its sample oracle checks the box against the actual
red object, not just the track ID. Frames 2–3 contain only the distractor
and emit neither a box nor a 3D point. Frame 4 is provisional and also
has no coordinate. Frame 5 restores the red instance under the same ID.
A separate test leaves the distractor in the image without returning the
red object and expects no recovery regardless of its continued presence.

```bash
vlm-tracking make-example example
vlm-tracking replay example/observations.npz \
  --initial-mask example/initial_mask.npz --device cpu \
  --weights /path/to/dinov2_vits14_pretrain.pth --output dino.jsonl
python scripts/check_synthetic_identity.py dino.jsonl
VLM_TRACKING_WEIGHTS=/path/to/dinov2_vits14_pretrain.pth python -m pytest -q
```

The keyless fixture uses deterministic fixture features and an injected
VLM response. The optional weights integration test uses the production
CLI, actual loopback HTTPS, a scripted provider reply and real DINOv2. It
validates requests and local tracking, not the semantic behavior of a
real cloud VLM.

## Frozen procedural holdout v2

The challenge is different from the eight-frame demo: new silhouettes,
patterns, scenes, seeds, reentry trajectories, partially occluded
objects and lighting/scale variations. There are 22 synthetic sequences
(two deterministic replicates per scenario) and 198 scored frames.
Initialization is excluded. Both policies start with the same supplied
mask and use the same frozen DINO features. The evaluator alone uses
later masks. A correct confirmation requires the initial ID and target
mask IoU at least 0.50. A clean recovery is a correct reacquisition after
no confirmations throughout the target's absence.

| Scenario group | Policy | Wrong confirmations while absent | Correct visible frames | Wrong visible confirmations | Clean same-ID recoveries |
|---|---|---:|---:|---:|---:|
| Visually distinguishable stress cases | Pinned | 36/48 | 94/96 | 2/96 | 4/16 |
| Visually distinguishable stress cases | Conservative | 0/48 | 69/96 | 0/96 | 16/16 |
| No-distractor controls | Pinned | 0/6 | 12/12 | 0/12 | 2/2 |
| No-distractor controls | Conservative | 0/6 | 10/12 | 0/12 | 2/2 |
| Known and unseen visually identical twins | Pinned | 12/12 | 23/24 | 1/24 | 0/4 |
| Known and unseen visually identical twins | Conservative | 6/12 | 4/24 | 1/24 | 0/4 |

The conservative policy abstained on **27/96** visible distinguishable
stress observations. Its clean recovery followed reentry by 1–3 sampled
frames; several difficult sequences took longer than the two-frame
confirmation minimum. The no-distractor controls both recovered after one
sampled frame. There were zero output-contract violations. Against an
unseen visually identical twin, it incorrectly confirmed **all six**
absent frames. It rejected all six such frames when the identical twin
had been visible at initialization, but neither twin condition produced a
clean recovery. Do not use the zero errors on distinguishable synthetic
cases as a no-switch guarantee.

```bash
python scripts/identity_holdout_v2.py --device cpu --replicates 2 \
  --weights /path/to/dinov2_vits14_pretrain.pth --output identity-v2.json
```

The earlier procedural v1 scenarios were used in development; they are not
reported as independent confirmation of the final policy. This synthetic
study is not evidence of performance on live scenes or competitor
benchmarks.

## Not yet verified

- Responses from a configured external VLM for clear, ambiguous, and
  missing targets in a reserved scene.
- A connected D435i and GPU end to end, including resolved identity after
  real occlusion and camera throughput/host frame age. Paced replay checks
  the local queue and timing telemetry, not sensor or GPU performance.
