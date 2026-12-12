"""Ground one instance, then track and reacquire locally without a VLM."""
from dataclasses import dataclass
from importlib import resources
import json
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion
import torch

from .grounding import Decision
from .perception.identity import IdentityGate
from .perception.segmentation import segment_instances
from .perception.tracker import Config, Tracker


def guarded_config():
    path = resources.files("vlm_tracking").joinpath("data", "guarded.json")
    return Config(**json.loads(path.read_text(encoding="utf-8"))["tracker"])


def visible_surface_point(depth, mask, intrinsics, far_m):
    """Coordinate-wise median of valid masked rays, in the color optical frame."""
    ys, xs = np.nonzero(mask)
    zs = depth[ys, xs]
    valid = np.isfinite(zs) & (zs > 0) & (zs < far_m * (1 - 1e-5))
    if not valid.any():
        return None
    ys, xs, zs = ys[valid], xs[valid], zs[valid]
    x = (xs - intrinsics[0, 2]) / intrinsics[0, 0] * zs
    y = (ys - intrinsics[1, 2]) / intrinsics[1, 1] * zs
    return [float(np.median(axis)) for axis in (x, y, zs)]


@dataclass(frozen=True)
class Result:
    frame: object
    target: dict
    mask: np.ndarray | None
    processing_ms: float
    frame_age_ms: float
    feature_ms: float
    segmentation_ms: float
    identity_ms: float

    def row(self):
        return {
            "type": "frame",
            "frame_id": self.frame.frame_id,
            "source_timestamp_s": self.frame.timestamp,
            "target": self.target,
            "processing_ms": self.processing_ms,
            "frame_age_ms": self.frame_age_ms,
            "feature_ms": self.feature_ms,
            "segmentation_ms": self.segmentation_ms,
            "identity_ms": self.identity_ms,
        }


class TrackingPipeline:
    def __init__(self, encoder, *, identity_policy="conservative"):
        if identity_policy not in ("conservative", "pinned"):
            raise ValueError("Unknown identity policy")
        self.encoder = encoder
        self.tracker = Tracker(guarded_config())
        # "pinned" is for local regression comparisons, not a CLI default.
        self.policy = identity_policy
        self._identity = None
        self._state = None

    def initialize(self, frame, *, mask=None, decision: Decision | None = None):
        if self._state is not None:
            raise RuntimeError("Create a new TrackingPipeline to change the target")
        if (mask is None) == (decision is None):
            raise ValueError("Provide one initial mask or one cloud grounding decision")
        if decision is not None:
            if decision.status != "selected" or decision.snapshot.frame is not frame:
                raise ValueError("Grounding mask must belong to the exact initialized frame")
            mask = decision.mask
        if mask is None or mask.shape != frame.rgb.shape[:2] or not mask.any():
            raise ValueError("Initialization requires one visible aligned instance mask")
        mask = mask.astype(bool, copy=False)
        if self.policy == "conservative":
            initial_regions = (decision.snapshot.masks if decision is not None else
                               segment_instances(frame.rgb, frame.depth, frame.intrinsics)[0])
            self._identity = IdentityGate(frame.rgb, mask, initial_regions)
        return self._process(frame, mask=mask)

    def step(self, frame):
        if self._state is None:
            raise RuntimeError("Initialize the pipeline before tracking")
        return self._process(frame)

    def _process(self, frame, mask=None):
        start = time.perf_counter()
        features = self.encoder(frame.rgb)
        if features.tokens.is_cuda:
            torch.cuda.synchronize(features.tokens.device)
        after_features = time.perf_counter()
        segmentation_ms = 0.0
        identity_ms = 0.0
        evidence = None
        if mask is not None:
            objects = self.tracker.initialize(frame, features, mask.astype(np.uint32), {1: "target"})
            pixel_masks = {1: mask}
        else:
            regions, _ = segment_instances(frame.rgb, frame.depth, frame.intrinsics)
            segmentation_ms = (time.perf_counter() - after_features) * 1000
            if self._identity is not None:
                before_identity = time.perf_counter()
                evidence = self._identity.assess(frame.rgb, regions)
                identity_ms = (time.perf_counter() - before_identity) * 1000
            objects, _, _, pixel_masks = self.tracker.step(
                frame, features, instance_masks=regions,
                update_memory=self._identity is None or self._state != "lost",
                confirmation_masks=evidence.allowed if evidence is not None else None,
            )
        item, = objects
        tracked = item["state"] == "tracked"
        reason = item.get("reason")
        write_decision = item["write_decision"]
        current_mask = pixel_masks.get(item["instance_id"]) if tracked else None
        if evidence is not None:
            if not tracked:
                self._identity.observe_recovery(None)
                reason = evidence.reason or reason
            elif self._state == "lost":
                signature = evidence.signatures.get(id(current_mask))
                if not self._identity.observe_recovery(signature):
                    tracked, current_mask = False, None
                    reason, write_decision = "identity_recovery_pending", "frozen_recovery"
        state = "tracked" if tracked else "lost"
        coords = (visible_surface_point(frame.depth, current_mask, frame.intrinsics, frame.far_m)
                  if current_mask is not None else None)
        event = None
        if self._state is None:
            event = "initialized"
        elif self._state != state:
            event = "reacquired" if tracked else "lost"
        self._state = state
        record = {
            "track_id": item["instance_id"],
            "state": state,
            "event": event,
            "roi_xyxy": item["roi"] if tracked else None,
            "point_camera_m": coords,
            "score": item["score"],
            "reason": reason,
            "write_decision": write_decision,
        }
        if features.tokens.is_cuda:
            torch.cuda.synchronize(features.tokens.device)
        complete = time.perf_counter()
        return Result(
            frame, record, current_mask, (complete - start) * 1000,
            (complete - frame.acquired) * 1000, (after_features - start) * 1000,
            segmentation_ms, identity_ms,
        )


def render(result):
    pixels = result.frame.rgb.copy()
    if result.mask is not None:
        color = np.asarray([52, 238, 158])
        pixels[result.mask] = 0.75 * pixels[result.mask] + 0.25 * color
        pixels[result.mask & ~binary_erosion(result.mask)] = color
    image = Image.fromarray(pixels)
    draw = ImageDraw.Draw(image)
    item = result.target
    text = f"VLM-Tracking | #{result.frame.frame_id} | {item['state']}"
    if item["event"] is not None:
        text += f" | {item['event']}"
    draw.rectangle((0, 0, image.width, 17), fill="#151919")
    draw.text((4, 2), text, fill="white")
    return image
