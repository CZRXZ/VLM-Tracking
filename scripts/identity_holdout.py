#!/usr/bin/env python3
"""Independent synthetic tabletop identity checks; not camera or cloud evidence.

The procedural cases and oracle are intentionally separate from the tracking
package. Only the RGB-D arrays and first-frame target mask reach inference.
The post-init object masks are used only for scoring. Both policies see the
same chronological observations and same frozen DINOv2 feature tensors.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from vlm_tracking.perception.tracker import Frame


WIDTH, HEIGHT = 256, 192
HIDDEN = (3, 4, 5)
REENTRY = 6
VIEW_RATIO = 0.50
DINO_SHA256 = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"


@dataclass(frozen=True)
class Object:
    shape: str
    finish: str
    color: tuple[int, int, int]
    scale_xy: tuple[int, int]
    height_m: float


@dataclass(frozen=True)
class Scenario:
    name: str
    seed: int
    target: Object
    distractor: Object | None
    background: tuple[int, int, int] = (139, 135, 128)
    trial_kind: str = "challenge"
    decoy_arrives_at_loss: bool = False
    zoom_at_reentry: float = 1.0
    light_at_reentry: float = 0.0
    table_slant: float = 0.03


@dataclass(frozen=True)
class Oracle:
    visible: np.ndarray
    decoy: np.ndarray


def scenarios():
    rust = Object("rounded", "mottle", (183, 72, 40), (64, 50), .114)
    green = Object("oval", "bands", (61, 135, 98), (54, 49), .089)
    amber = Object("capsule", "crosshatch", (169, 120, 52), (67, 45), .102)
    amber_decoy = Object("rounded", "bands", (171, 119, 52), (60, 50), .101)
    blue = Object("rounded", "offset_patch", (71, 122, 166), (59, 48), .100)
    blue_decoy = Object("rounded", "mirror_patch", (72, 122, 165), (60, 48), .103)
    neutral = Object("bottle", "weave", (149, 147, 143), (53, 63), .093)
    neutral_decoy = Object("oval", "mottle", (150, 147, 142), (54, 49), .075)
    lilac = Object("squircle", "diagonal", (142, 93, 154), (62, 59), .116)
    lilac_decoy = Object("oval", "crosshatch", (129, 101, 143), (50, 52), .097)
    pale = Object("capsule", "offset_patch", (88, 157, 155), (66, 47), .115)
    pale_decoy = Object("rounded", "diagonal", (86, 147, 160), (53, 44), .104)
    twin = Object("rounded", "weave", (126, 75, 133), (59, 50), .096)
    return (
        Scenario("different_colors_and_shapes", 501, rust, green, table_slant=.06),
        Scenario("same_color_different_outline_and_texture", 992, amber, amber_decoy),
        Scenario("near_lookalike_mirrored_detail", 2301, blue, blue_decoy),
        Scenario("low_rgb_contrast_with_table", 682, neutral, neutral_decoy,
                 background=(146, 144, 141), table_slant=-.045),
        Scenario("smaller_dimmer_displaced_reentry", 179, lilac, lilac_decoy,
                 zoom_at_reentry=.79, light_at_reentry=-18, table_slant=.08),
        Scenario("larger_brighter_displaced_reentry", 1962, amber, green,
                 zoom_at_reentry=1.18, light_at_reentry=14),
        Scenario("unseen_similar_distractor_enters", 60, pale, pale_decoy,
                 decoy_arrives_at_loss=True),
        Scenario("no_decoy_control", 720, rust, None, trial_kind="control"),
        Scenario("known_identical_twin", 899, twin, twin, trial_kind="indistinguishable"),
        Scenario("unseen_identical_twin", 917, twin, twin, trial_kind="indistinguishable",
                 decoy_arrives_at_loss=True),
    )


def _shape(name, x, y):
    if name == "rounded":
        return ((np.maximum(np.abs(x) - .74, 0) / .26) ** 2
                + (np.maximum(np.abs(y) - .74, 0) / .26) ** 2 <= 1)
    if name == "oval":
        return x ** 2 + y ** 2 <= 1
    if name == "capsule":
        return (np.maximum(np.abs(x) - .40, 0) / .60) ** 2 + y ** 2 <= 1
    if name == "squircle":
        return np.abs(x) ** 3.5 + np.abs(y) ** 3.5 <= 1
    if name == "bottle":
        width = np.where(y < -.47, .43, np.minimum(1, .55 + 1.6 * (y + .47)))
        return (np.abs(y) <= 1) & ((np.abs(x) / width) ** 6 + np.abs(y) ** 9 <= 1)
    raise ValueError(f"Unknown shape {name!r}")


def _finish(name, x, y):
    if name == "mottle":
        return 12 * (np.sin(11 * x + 3 * y) + .56 * np.sin(18.6 * y - 7.7 * x))
    if name == "bands":
        return 14 * np.cos(15 * y + .40 * np.cos(3 * x))
    if name == "diagonal":
        return 15 * np.cos(10 * x - 15 * y) + 5 * np.sin(13 * x)
    if name == "crosshatch":
        return 12 * np.sin(16 * x) * np.cos(15 * y) + 6 * np.cos(29 * x + 4 * y)
    if name == "weave":
        return 8 * np.sin(24 * x) + 7 * np.cos(20 * y + 6 * x)
    if name in ("offset_patch", "mirror_patch"):
        offset = -.38 if name == "offset_patch" else .38
        patch = np.exp(-((x - offset) ** 2 / .060 + (y + .15) ** 2 / .14))
        return 33 * patch + 7 * np.sin(11 * y)
    raise ValueError(f"Unknown finish {name!r}")


def _layer(xx, yy, surface, item, center, scale, gain, angle):
    c, s = np.cos(angle), np.sin(angle)
    u, v = xx - center[0], yy - center[1]
    x = (c * u - s * v) / (item.scale_xy[0] * scale * .5)
    y = (s * u + c * v) / (item.scale_xy[1] * scale * .5)
    mask = _shape(item.shape, x, y)
    finish = _finish(item.finish, x, y)
    relief = .004 * (1 - np.minimum(x * x + y * y, 1))
    # View-dependent diffuse/shadow proxy, not a renderer or material model.
    lit = gain + finish + 6 * (1 - np.minimum(x * x + y * y, 1)) + 5 * np.clip(x - y, -1, 1)
    rgb = np.asarray(item.color)[None, None, :] + lit[:, :, None] * np.array([.99, 1.04, .93])
    return mask, rgb, surface - item.height_m - relief


def generated(case, repeat=0):
    """Generate deterministic observations and separate evaluator-only masks."""
    yy, xx = np.mgrid[:HEIGHT, :WIDTH]
    rng = np.random.default_rng(case.seed + 1009 * repeat)
    k = np.array([[226.5, 0, (WIDTH - 1) / 2], [0, 222.0, (HEIGHT - 1) / 2], [0, 0, 1]],
                 dtype=np.float32)
    plane = .824 / (1.0 + case.table_slant * (xx - k[0, 2]) / k[0, 0]
                    - .095 * (yy - k[1, 2]) / k[1, 1])
    canvas = np.asarray(case.background)[None, None, :] + (
        3.5 * np.cos(xx * .031 + yy * .022) + 2.4 * np.sin(yy * .36)
        + 1.0 * np.sin(.46 * xx + .21 * yy)
    )[:, :, None]
    delta = rng.integers(-3, 4, size=2)
    target_path = (
        (60, 72), (71, 77), (83, 77), None, None, None,
        (132, 71), (122, 75), (111, 82), (104, 91),
    )
    decoy_path = (
        (197, 127), (191, 122), (185, 121), (151, 111), (118, 96),
        (91, 82), (202, 128), (198, 127), (193, 125), (189, 124),
    )
    observations, oracles = [], []
    for i, (target_xy, decoy_xy) in enumerate(zip(target_path, decoy_path)):
        rgb = canvas + rng.normal(0, .8, (HEIGHT, WIDTH, 1))
        optical_depth = plane + rng.normal(0, .00032, plane.shape)
        truth = np.zeros((HEIGHT, WIDTH), dtype=bool)
        decoy_truth = np.zeros_like(truth)
        light = 3.4 * np.sin(i * .69) + (case.light_at_reentry if i >= REENTRY else 0)
        zoom = case.zoom_at_reentry if i >= REENTRY else 1.0
        if case.distractor and not (case.decoy_arrives_at_loss and i < HIDDEN[0]):
            # For appearance-identical twins the moved decoy occupies the last
            # target location at first disappearance, not a conveniently separate cue.
            if case.trial_kind == "indistinguishable" and i in HIDDEN:
                decoy_xy = target_path[2]
            decoy_truth, pixels, depth = _layer(
                xx, yy, plane, case.distractor, np.asarray(decoy_xy) + delta, 1.0, light,
                0.04 if case.trial_kind != "indistinguishable" else .028,
            )
            rgb[decoy_truth], optical_depth[decoy_truth] = pixels[decoy_truth], depth[decoy_truth]
        if target_xy is not None:
            truth, pixels, depth = _layer(
                xx, yy, plane, case.target, np.asarray(target_xy) + delta, zoom, light,
                .014 * min(i, 2) + (.09 if i >= REENTRY else 0),
            )
            if np.any(truth & decoy_truth):
                raise AssertionError(f"Unplanned mask overlap in {case.name} frame {i}")
            rgb[truth], optical_depth[truth] = pixels[truth], depth[truth]
        rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
        # Small depth holes affect measurement, not whether an object is physically present.
        holes = rng.random(plane.shape) < .002
        optical_depth[holes] = 0.0
        optical_depth = optical_depth.astype(np.float32)
        rgb.setflags(write=False)
        optical_depth.setflags(write=False)
        truth.setflags(write=False)
        decoy_truth.setflags(write=False)
        observations.append(Frame(i, i * .1, rgb, optical_depth, 1.35, 0.0, k))
        oracles.append(Oracle(truth, decoy_truth))
    return observations, oracles


def _iou(mask, truth):
    if mask is None:
        return 0.0
    return float(np.count_nonzero(mask & truth) / max(1, np.count_nonzero(mask | truth)))


def _geometry_check(frames, labels):
    from vlm_tracking.perception.segmentation import segment_instances

    visible, detectable, distractors, detectable_decoys = 0, 0, 0, 0
    for frame, truth in zip(frames, labels):
        regions, _ = segment_instances(frame.rgb, frame.depth, frame.intrinsics)
        if truth.visible.any():
            visible += 1
            detectable += max((_iou(m, truth.visible) for m in regions), default=0) >= VIEW_RATIO
        if truth.decoy.any():
            distractors += 1
            detectable_decoys += max((_iou(m, truth.decoy) for m in regions), default=0) >= VIEW_RATIO
    return {"visible_masks": visible, "detected_visible_masks": detectable,
            "decoy_masks": distractors, "detected_decoy_masks": detectable_decoys}


def _track(pipeline, frames, initial_mask):
    # Feed no future labels, not even target-presence flags.
    first = pipeline.initialize(replace(frames[0], acquired=time.perf_counter()),
                                mask=initial_mask)
    result = [first]
    result.extend(pipeline.step(replace(frame, acquired=time.perf_counter())) for frame in frames[1:])
    return result


def evaluated(predictions, labels):
    """Score mask identity and output safety; stage-zero scores are excluded."""
    initial_id = predictions[0].target["track_id"]
    summary = dict(visible=0, confirmed_correct=0, confirmed_wrong_visible=0,
                   visible_abstain=0, hidden=0, confirmed_wrong_hidden=0,
                   hidden_abstain=0, decoy_confirms=0, output_contract_errors=0)
    trace = []
    for prediction, oracle in zip(predictions[1:], labels[1:]):
        target = prediction.target
        present = bool(oracle.visible.any())
        tracked = target["state"] == "tracked"
        if target["state"] not in ("tracked", "lost"):
            raise RuntimeError(f"Unexpected public state: {target['state']!r}")
        have_mask = prediction.mask is not None and prediction.mask.any()
        have_box = target["roi_xyxy"] is not None
        if ((tracked and not (have_mask and have_box))
                or (not tracked and (have_mask or have_box or target["point_camera_m"] is not None))):
            summary["output_contract_errors"] += 1
        visible_iou = _iou(prediction.mask, oracle.visible)
        decoy_iou = _iou(prediction.mask, oracle.decoy)
        correct = present and tracked and target["track_id"] == initial_id and visible_iou >= VIEW_RATIO
        if present:
            summary["visible"] += 1
            summary["confirmed_correct"] += correct
            summary["visible_abstain"] += not tracked
            summary["confirmed_wrong_visible"] += tracked and not correct
        else:
            summary["hidden"] += 1
            summary["hidden_abstain"] += not tracked
            summary["confirmed_wrong_hidden"] += tracked
        summary["decoy_confirms"] += tracked and not correct and decoy_iou >= VIEW_RATIO
        trace.append({
            "frame_id": prediction.frame.frame_id, "visible_truth": present,
            "state": target["state"], "track_id": target["track_id"], "event": target["event"],
            "correct": correct, "target_mask_iou": round(visible_iou, 4),
            "decoy_mask_iou": round(decoy_iou, 4), "reason": target.get("reason"),
        })
    hidden_trace = [m for m in trace if not m["visible_truth"]]
    found = next((m for m in trace if m["frame_id"] >= REENTRY
                  and m["correct"] and m["event"] == "reacquired"), None)
    summary["clean_same_id_recovery"] = bool(found and all(m["state"] == "lost" for m in hidden_trace))
    summary["recovery_delay_frames"] = found["frame_id"] - REENTRY if found else None
    return summary, trace


def _aggregate(reports):
    keys = ("visible", "confirmed_correct", "confirmed_wrong_visible", "visible_abstain", "hidden",
            "confirmed_wrong_hidden", "hidden_abstain", "decoy_confirms", "output_contract_errors")
    total = {key: sum(row[key] for row in reports) for key in keys}
    wrong = total["confirmed_wrong_visible"] + total["confirmed_wrong_hidden"]
    confirmed = total["confirmed_correct"] + wrong
    delays = [row["recovery_delay_frames"] for row in reports if row["clean_same_id_recovery"]]
    result = {**total, "n_scenarios": len(reports), "false_confirmations": wrong,
              "clean_same_id_recoveries": len(delays),
              "clean_recovery_delays_frames": delays}
    if total["visible"]:
        result["visible_coverage"] = total["confirmed_correct"] / total["visible"]
        result["visible_abstention_rate"] = total["visible_abstain"] / total["visible"]
    if total["hidden"]:
        result["false_confirmation_while_absent_rate"] = total["confirmed_wrong_hidden"] / total["hidden"]
    result["confirmation_precision"] = total["confirmed_correct"] / confirmed if confirmed else None
    return result


def _checked_encoder(path, device, threads):
    if path is None:
        raise ValueError("Pass --weights with the official DINOv2 ViT-S/14 checkpoint")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != DINO_SHA256:
        raise ValueError("DINOv2 ViT-S/14 checkpoint checksum mismatch")
    import torch
    from vlm_tracking.perception.features import Dino
    torch.set_num_threads(threads)
    return Dino(path, device=device)


def main(argv=None):
    options = scenarios()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="Official DINOv2 ViT-S/14 checkpoint")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--case", action="append", choices=[item.name for item in options])
    parser.add_argument("--replicates", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--policy", choices=("both", "pinned", "conservative"), default="both")
    parser.add_argument("--output", type=Path, help="Write a new JSON report rather than stdout")
    parser.add_argument("--geometry-only", action="store_true", help="Check procedural mask detectability, no weights")
    args = parser.parse_args(argv)
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be at least one")
    if args.output is not None and args.output.exists():
        parser.error("--output must be a new file")
    selected = tuple(item for item in options if not args.case or item.name in args.case)
    policies = ("pinned", "conservative") if args.policy == "both" else (args.policy,)
    dino = None
    if not args.geometry_only:
        from vlm_tracking.pipeline import TrackingPipeline
        try:
            dino = _checked_encoder(args.weights, args.device, args.cpu_threads)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    report = {"suite": "procedural_tabletop_identity_holdout_v1", "evidence": "synthetic_only",
              "init_frame_scored": False, "iou_acceptance": VIEW_RATIO, "replicates": args.replicates,
              "config": [asdict(case) for case in selected], "per_case": [], "aggregate": {}}
    begin = time.perf_counter()
    for case in selected:
        for repeat in range(args.replicates):
            frames, oracle = generated(case, repeat=repeat)
            item = {"scenario": case.name, "kind": case.trial_kind, "repeat": repeat,
                    "geometry": _geometry_check(frames, oracle), "policies": {}}
            if not args.geometry_only:
                # Identical precomputed features/inputs across policies; don't treat this as runtime timing.
                cached = {id(frame.rgb): dino(frame.rgb) for frame in frames}

                def get_features(rgb):
                    return cached[id(rgb)]

                initial = oracle[0].visible
                for policy in policies:
                    pipeline = TrackingPipeline(get_features, identity_policy=policy)
                    prediction = _track(pipeline, frames, initial)
                    metrics, trace = evaluated(prediction, oracle)
                    item["policies"][policy] = {"metrics": metrics, "trace": trace}
            report["per_case"].append(item)
    if not args.geometry_only:
        for policy in policies:
            by_category = {}
            for category in ("challenge", "control", "indistinguishable"):
                by_category[category] = _aggregate([
                    item["policies"][policy]["metrics"] for item in report["per_case"]
                    if item["kind"] == category
                ])
            report["aggregate"][policy] = by_category
    report["wall_seconds_including_generation_scoring_not_benchmark"] = round(time.perf_counter() - begin, 3)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            f.write(payload)
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
