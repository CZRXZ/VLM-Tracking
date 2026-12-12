#!/usr/bin/env python3
"""Independent v2 tabletop holdout. Synthetic only, not a live/camera benchmark.

This suite reuses the v1 scorer and applies its unchanged, post-initialization
mask/ID protocol. The 288 x 200 observations, silhouettes, textures, trajectories,
illumination, and seeds are new. The v1 holdout and results are not modified.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from identity_holdout import (
    Frame, HIDDEN, Object, Oracle, REENTRY, Scenario, VIEW_RATIO, _aggregate,
    _checked_encoder, _geometry_check, _track, evaluated,
)


WIDTH, HEIGHT = 288, 200


@dataclass(frozen=True)
class V2Scenario(Scenario):
    path: str = "sweep_left"
    orientation_offset: float = 0.0
    exposure_swing: float = 0.0
    saturation: float = 1.0
    partial_in_front: bool = False


def scenarios():
    moss = Object("trapezium", "grain", (109, 150, 67), (70, 55), .093)
    plum = Object("flask", "creasing", (147, 52, 121), (55, 67), .144)
    denim = Object("shield", "concentric", (55, 100, 151), (73, 53), .117)
    denim_decoy = Object("trapezium", "grain", (54, 100, 152), (70, 56), .105)
    peach = Object("asym_round", "fleck_left", (190, 118, 94), (66, 49), .121)
    peach_decoy = Object("asym_round", "fleck_right", (190, 119, 94), (66, 48), .116)
    clay = Object("flask", "basket", (125, 119, 116), (55, 64), .136)
    clay_decoy = Object("pebble", "grain", (129, 124, 120), (67, 58), .086)
    turquoise = Object("shield", "fleck_left", (52, 146, 169), (72, 57), .117)
    teal_decoy = Object("asym_round", "creasing", (54, 133, 153), (64, 49), .103)
    brass = Object("hexagon", "concentric", (174, 141, 63), (69, 62), .107)
    gold_decoy = Object("pebble", "basket", (163, 140, 71), (60, 50), .096)
    ivory = Object("trapezium", "creasing", (164, 164, 145), (71, 54), .074)
    ivory_occluder = Object("shield", "grain", (142, 148, 131), (56, 52), .172)
    twin = Object("hexagon", "fleck_right", (76, 143, 112), (65, 58), .099)
    return (
        V2Scenario("v2_distinct_hues_new_silhouettes", 10421, moss, plum,
                   background=(121, 128, 138), table_slant=-.083, orientation_offset=.15),
        V2Scenario("v2_same_color_geometric_outline", 12059, denim, denim_decoy,
                   path="zigzag_right", table_slant=.038, exposure_swing=7),
        V2Scenario("v2_near_lookalike_asymmetric_detail", 13399, peach, peach_decoy,
                   background=(109, 115, 114), orientation_offset=-.17, exposure_swing=4),
        V2Scenario("v2_low_contrast_clay_against_table", 15073, clay, clay_decoy,
                   background=(122, 119, 117), path="zigzag_right", saturation=.82,
                   table_slant=.075, orientation_offset=.10),
        V2Scenario("v2_reentry_reduced_scale_brighter", 16069, turquoise, plum,
                   background=(151, 144, 133), path="zigzag_right", zoom_at_reentry=.76,
                   light_at_reentry=12, exposure_swing=5, orientation_offset=-.105),
        V2Scenario("v2_reentry_larger_underexposed", 17107, brass, teal_decoy,
                   background=(122, 119, 125), zoom_at_reentry=1.22, light_at_reentry=-14,
                   exposure_swing=6, table_slant=-.037, orientation_offset=.10),
        V2Scenario("v2_unseen_neighboring_hue_intrusion", 19157, brass, gold_decoy,
                   background=(130, 132, 122), decoy_arrives_at_loss=True,
                   path="zigzag_right", table_slant=-.05, exposure_swing=3),
        V2Scenario("v2_partial_then_full_loss", 20359, ivory, ivory_occluder,
                   background=(118, 122, 128), partial_in_front=True, table_slant=.06),
        V2Scenario("v2_no_decoy_control", 21323, plum, None, trial_kind="control",
                   background=(124, 132, 127), orientation_offset=.16, exposure_swing=8),
        V2Scenario("v2_known_identical_twin", 22343, twin, twin, trial_kind="indistinguishable",
                   path="zigzag_right", table_slant=-.031),
        V2Scenario("v2_unseen_identical_twin", 23929, twin, twin, trial_kind="indistinguishable",
                   background=(126, 124, 121), decoy_arrives_at_loss=True, exposure_swing=5),
    )


def _silhouette(name, x, y):
    a, b = np.abs(x), np.abs(y)
    if name == "trapezium":
        return (b < 1) & (a <= .81 + .17 * y - .07 * b ** 8)
    if name == "hexagon":
        return (a < 1) & (b < .99) & (a + .56 * b < 1.16)
    if name == "shield":
        widths = .94 - .36 * np.clip(y, 0, 1) ** 1.5
        return (a / widths) ** 3.4 + b ** 6.2 < 1
    if name == "flask":
        shoulders = .34 + .60 * np.clip((y + .64) / .49, 0, 1)
        return (a / shoulders) ** 5 + b ** 10 < 1
    if name == "pebble":
        return (x + .08 * np.sin(2.7 * y)) ** 2 + (.94 * y + .09 * x) ** 2 < 1
    if name == "asym_round":
        return (x + .11 * y) ** 2 + b ** 3.2 + .10 * x * y ** 2 < .99
    raise ValueError(f"Unknown v2 silhouette {name!r}")


def _surface_pattern(name, x, y):
    if name == "grain":
        return 8 * np.sin(26 * x + 3 * y ** 2) + 4 * np.sin(13.1 * y + 9 * x)
    if name == "basket":
        return 11 * np.sin(15 * x + 4.2 * y) * np.sin(19 * y - 2 * x)
    if name == "creasing":
        return 14 * np.exp(-((y - .24 * x + .30) / .12) ** 2) - 6 * np.cos(5 * y + 7 * x)
    if name == "concentric":
        return 10 * np.cos(18 * np.sqrt((x - .19) ** 2 + (.74 * y + .17) ** 2)) + 3 * np.sin(18 * y)
    if name in ("fleck_left", "fleck_right"):
        f = -1 if name == "fleck_left" else 1
        bright = np.exp(-((x - f * .40) ** 2 / .036 + (y + .31) ** 2 / .079))
        dark = np.exp(-((x - f * .18) ** 2 / .11 + (y - .36) ** 2 / .051))
        return 35 * bright - 13 * dark + 3 * np.sin(28 * x - 11 * y)
    raise ValueError(f"Unknown v2 surface pattern {name!r}")


def _object_layer(xx, yy, table, item, at, size, angle, ambient):
    c, s = np.cos(angle), np.sin(angle)
    u, v = xx - at[0], yy - at[1]
    x = (c * u + s * v) / (item.scale_xy[0] * size * .5)
    y = (-s * u + c * v) / (item.scale_xy[1] * size * .5)
    mask = _silhouette(item.shape, x, y)
    shape = np.clip(x ** 2 + .7 * y ** 2, 0, 1)
    depth = table - item.height_m - .0042 * (1 - shape) + .0015 * np.clip(y - .37 * x, -1, 1)
    sheen = 8 * np.exp(-((x - .32) ** 2 + (y + .40) ** 2) / .5)
    texture = _surface_pattern(item.finish, x, y)
    rgb = np.asarray(item.color)[None, None, :] + (ambient + sheen + texture)[:, :, None] * (
        np.array([.92, 1.0, 1.08])[None, None, :]
    )
    return mask, rgb, depth


def generated(case, repeat=0):
    rng = np.random.default_rng(case.seed + 3571 * repeat)
    yy, xx = np.mgrid[:HEIGHT, :WIDTH]
    k = np.array([[254.0, 0, 142.2], [0, 247.3, 96.9], [0, 0, 1]], dtype=np.float32)
    table = .907 / (1.0 + case.table_slant * (xx - k[0, 2]) / k[0, 0]
                    + .057 * (yy - k[1, 2]) / k[1, 1])
    # Low contrast woodlike/paper texture on the supporting plane.
    grain = 3.1 * np.sin(.126 * yy + .012 * xx) + 1.6 * np.cos(.64 * yy + .024 * xx)
    gradient = 4.1 * np.sin(.013 * xx - .031 * yy) + .027 * (xx - WIDTH / 2)
    background = np.asarray(case.background)[None, None, :] + (grain + gradient)[:, :, None]
    jitter = rng.integers(-4, 5, size=2)
    if case.path == "zigzag_right":
        path = [(68, 113), (83, 123), (96, 132), None, None, None,
                (140, 115), (156, 124), (168, 130), (176, 127)]
    else:
        path = [(86, 63), (73, 70), (58, 81), None, None, None,
                (129, 150), (117, 144), (100, 140), (83, 131)]
    decoy_path = [(213, 58), (211, 62), (201, 61), (164, 72), (127, 83), (106, 97),
                  (204, 58), (216, 51), (223, 50), (230, 49)]
    angles = np.asarray((.0, -.08, .075, .075, .075, .075, .20, .13, -.028, -.095))
    frames, truth_frames = [], []
    for i, (target_at, decoy_at) in enumerate(zip(path, decoy_path)):
        ambient = 2.0 * np.cos(.67 * i) + (case.light_at_reentry if i >= REENTRY else 0)
        ambient += case.exposure_swing * (np.sin(i * .57) - .5 * np.sin(i * 1.19))
        rgb = background + ambient * .58 + rng.normal(0, .58, (*table.shape, 1))
        optical_depth = table + rng.normal(0., .00039, table.shape)
        target_visible = np.zeros(table.shape, dtype=bool)
        decoy_visible = np.zeros(table.shape, dtype=bool)
        angle = float(case.orientation_offset + angles[i])
        if target_at is not None:
            size = case.zoom_at_reentry if i >= REENTRY else 1.0 + .034 * np.sin(i * .7)
            target_visible, pixels, depth = _object_layer(
                xx, yy, table, case.target, np.asarray(target_at) + jitter, size, angle, ambient,
            )
            rgb[target_visible], optical_depth[target_visible] = pixels[target_visible], depth[target_visible]
        if case.distractor and not (case.decoy_arrives_at_loss and i < HIDDEN[0]):
            scale = 1.0 - .043 * np.sin(i * .91)
            decoy_angle = -.16 + .036 * i
            if case.trial_kind == "indistinguishable":
                scale = 1.0 + .034 * np.sin(min(i, 2) * .7)
                decoy_angle = angle
                if i in HIDDEN:
                    decoy_at = path[2]
            if case.partial_in_front and i == 2:
                decoy_at = (target_at[0] + 47, target_at[1] + 5)
            decoy_mask, pixels, depth = _object_layer(
                xx, yy, table, case.distractor, np.asarray(decoy_at) + jitter, scale,
                decoy_angle, ambient,
            )
            decoy_visible = decoy_mask & (depth < optical_depth)
            if np.any(target_visible & decoy_mask) and not (case.partial_in_front and i == 2):
                raise AssertionError(f"Unplanned overlap in {case.name} frame {i}")
            rgb[decoy_visible], optical_depth[decoy_visible] = pixels[decoy_visible], depth[decoy_visible]
            target_visible &= ~decoy_visible
        if case.saturation < 1.0:
            mono = (rgb @ np.array([.22, .70, .08]))[:, :, None]
            rgb = case.saturation * rgb + (1.0 - case.saturation) * mono
        optical_depth[rng.random(table.shape) < .0025] = 0.0
        rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
        optical_depth = optical_depth.astype(np.float32)
        for array in (rgb, optical_depth, target_visible, decoy_visible):
            array.setflags(write=False)
        frames.append(Frame(i, .082 * i + .002 * (i % 2), rgb, optical_depth, 1.35, 0., k))
        truth_frames.append(Oracle(target_visible, decoy_visible))
    return frames, truth_frames


def main(argv=None):
    defined = scenarios()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="Official DINOv2 ViT-S/14 checkpoint")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--case", action="append", choices=[case.name for case in defined])
    parser.add_argument("--replicates", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--policy", choices=("both", "pinned", "conservative"), default="both")
    parser.add_argument("--output", type=Path, help="Write a new JSON report rather than stdout")
    parser.add_argument("--geometry-only", action="store_true",
                        help="Check procedural mask detectability without running DINO")
    args = parser.parse_args(argv)
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be at least one")
    if args.output is not None and args.output.exists():
        parser.error("--output must be a new file")
    selected = tuple(case for case in defined if not args.case or case.name in args.case)
    policies = ("pinned", "conservative") if args.policy == "both" else (args.policy,)
    if not args.geometry_only:
        from vlm_tracking.pipeline import TrackingPipeline
        try:
            dino = _checked_encoder(args.weights, args.device, args.cpu_threads)
        except (ValueError, OSError) as error:
            parser.error(str(error))
    report = {
        "suite": "procedural_tabletop_identity_holdout_v2",
        "oracle_scoring": "unchanged_v1",
        "evidence": "synthetic_only",
        "init_frame_scored": False,
        "iou_acceptance": VIEW_RATIO,
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "replicates": args.replicates,
        "config": [asdict(case) for case in selected],
        "per_case": [],
        "aggregate": {},
    }
    begin = time.perf_counter()
    for case in selected:
        for repeat in range(args.replicates):
            frames, masks = generated(case, repeat=repeat)
            item = {"scenario": case.name, "kind": case.trial_kind, "repeat": repeat,
                    "geometry": _geometry_check(frames, masks), "policies": {}}
            if not args.geometry_only:
                cache = {id(frame.rgb): dino(frame.rgb) for frame in frames}

                def encode(rgb):
                    return cache[id(rgb)]

                # Only first mask initializes inference. All other masks stay evaluator-only.
                for policy in policies:
                    pipeline = TrackingPipeline(encode, identity_policy=policy)
                    prediction = _track(pipeline, frames, masks[0].visible)
                    metrics, trace = evaluated(prediction, masks)
                    item["policies"][policy] = {"metrics": metrics, "trace": trace}
            report["per_case"].append(item)
    if not args.geometry_only:
        report["aggregate"] = {
            policy: {category: _aggregate([
                item["policies"][policy]["metrics"] for item in report["per_case"]
                if item["kind"] == category
            ]) for category in ("challenge", "control", "indistinguishable")}
            for policy in policies
        }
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
