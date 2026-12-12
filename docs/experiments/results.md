# OPVP v2 · Tracking through occlusion

[中文](results_CN.md) · [Project](../../README.md) · [Paired comparison](#paired-comparison) · [Component ablation](#component-ablation) · [Plot the figures](#plot-the-figures)

When a second object looks like the target, a tracker can keep drawing a plausible mask on the wrong object. We measured two outcomes separately: **how often the tracker found the right object when it was visible**, and **how often it followed a lookalike during a scene change**.

These are two archived OPVP v2 studies in MuJoCo, each with its own inputs and scoring rules. They measure tracking after initialization, not VLM accuracy. For the standalone package, [replay the mug sequence](../../README.md#replay-rgb-d-locally).

## Paired comparison

![Four trackers on 18 paired recordings. In the pan-and-occlusion condition every method had 144 correct visible frames out of 146; unfiltered SAM 2.1 followed the distractor in all 66 event frames.](figures/comparison.png)

[Full-size PNG](figures/comparison.png) · [Vector figure](figures/comparison.svg) · [All 12 rows of counts](comparison.csv)

**The same visible-frame score can hide different behavior.** When the camera panned and the target was occluded, all four methods were correct on 144 of 146 eligible frames. Within the event window, SAM 2.1 Small followed the distractor on 66 of 66 frames. The SAM post-filter and both OPVP configurations recorded 0 of 66.

| Scene change | What changed in the result |
| --- | --- |
| Target left the field of view | Extending the OPVP gate to this case reduced distractor locks from 33/72 to 0/72. Correct visible frames stayed at 119/128, compared with 128/128 for both SAM configurations. |
| Lookalike replaced the target in place | SAM 2.1 Small had 95/96 correct visible frames and 75/144 distractor locks. OPVP v2 had 66/96 and 0/144. The SAM post-filter brought the counts to 72/96 and 24/144. |

### How to read the comparison

- **Recordings.** Six 36-frame sequences per condition, 18 total. All four methods received the same RGB frames and first-frame ground-truth mask for each sequence. No cloud calls were made.
- **Inputs.** [SAM 2.1 Hiera Small](https://github.com/facebookresearch/sam2) used RGB. OPVP and the geometric variants also used depth and camera poses. OPVP v2 already had a 3D gate; the field-of-view variant extended it to targets leaving the image. The SAM variant applied geometry and color checks **after** segmentation. It did not use OPVP's internal gate.
- **Correct when visible.** The target had at least 350 visible pixels. A correct mask had intersection-over-union (IoU) of at least 0.50 with the target, and more than half its pixels belonged to the target. We included the initialization frame when eligible. For the first two conditions we evaluated visibility outside the event window. For the swap we used all eligible frames.
- **Distractor locks.** In an event frame, more than half the predicted mask fell on the designated lookalike. The denominator is all frames in that event window. Some target pixels remained during the pan; the swap did not consistently end with the original target in view.

## Component ablation

![Seven configurations on 36 sequences. The full model had 907 correct visible frames out of 962, no false confirmations in 324 occluded frames and 26 recoveries out of 27.](figures/ablation.png)

[Full-size PNG](figures/ablation.png) · [Vector figure](figures/ablation.svg) · [All seven rows of counts](ablation.csv)

**The occupancy gate and memory affected different outcomes.** Without the 3D occupancy gate, the tracker reported a target in 90 of 324 occluded frames, versus 0 with the full configuration. Freezing memory writes kept this count at 0, but recoveries fell from 26/27 to 23/27. Setting the chroma and size scoring terms to zero left the three plotted counts unchanged.

We replayed four conditions in each of nine wrist-view scenes: normal motion, occlusion, occlusion with a lookalike, and movement while hidden. The seven configurations shared the same 36 sequences, recorded initialization masks, RGB-D proposals and cached features. They used camera poses where required. The initial selection was correct on 35 of 36 sequences. We kept all 36 and made no new language-model requests.

| Measure | Counting rule |
| --- | --- |
| Correct when visible | 962 eligible frames with at least 350 target pixels, including eligible initialization frames. A confirmed mask needed IoU ≥ 0.50 and the target as its predominant non-background instance. |
| False locks | Any confirmation in the designated hidden interval, across 324 frames. Unlike the comparison above, this counts **all** false confirmations, not just locks on the lookalike. |
| Recovery | Correct initialization followed by two consecutive correct frames after reappearance. The denominator is 27 reappearance events. |

The frozen variant disabled memory writes, including spatial-anchor updates. The “No LCC or memory bank” row disables both components together. The 2D DINO nearest-neighbor row is a separate reference using the shared RGB-D proposals. The CSV also reports wrong-lookalike frames, which can overlap false locks.

## Plot the figures

The figures pool frame or event counts within each condition. Adjacent frames belong to the same sequence; they are not independent trials. The [MATLAB script](plot_opvp.m) redraws the plots from the two aggregate CSVs, without rerunning the trackers.

From the repository root in MATLAB R2024b:

```matlab
cd docs/experiments
plot_opvp('local-figures')
```

The script writes English and Chinese PNG, SVG and PDF files. Install a supported Latin and Chinese font, such as DejaVu Sans and Noto Sans CJK SC. No extra toolbox is required.
