"""Programmatically generated synthetic RGB-D sequence; not experimental data."""
import time

import numpy as np
from PIL import Image
import torch

from .perception.features import Features, Grid
from .perception.tracker import Frame
from .provider import OpenAICompatibleVLM


def observations():
    h, w = 192, 256
    rng = np.random.default_rng(412)
    rgb = np.full((8, h, w, 3), [142, 139, 133], dtype=np.uint8)
    depth = np.full((8, h, w), 0.78, dtype=np.float32)
    times = np.arange(len(rgb), dtype=np.float64) / 10
    intrinsics = np.array([[220, 0, 127.5], [0, 220, 95.5], [0, 0, 1]], dtype=np.float32)
    far = np.float32(1.4)
    # A larger red object remains the first depth candidate. Hide it for two
    # frames; reintroduce the same textured instance at a different location.
    red_base = rng.integers(0, 48, size=(7, 8, 3), dtype=np.uint8)
    red = np.repeat(np.repeat(red_base, 8, axis=0), 8, axis=1) + [194, 18, 16]
    blue_base = rng.integers(0, 38, size=(5, 6, 3), dtype=np.uint8)
    blue = np.repeat(np.repeat(blue_base, 8, axis=0), 8, axis=1) + [23, 44, 201]
    mask = np.zeros((h, w), dtype=bool)
    for i, left in enumerate([32, 38, None, None, 74, 80, 86, 92]):
        rgb[i, 105:145, 171:219] = blue
        depth[i, 105:145, 171:219] = 0.68
        if left is not None:
            top, right = 58, left + red.shape[1]
            bottom = top + red.shape[0]
            rgb[i, top:bottom, left:right] = red
            depth[i, top:bottom, left:right] = 0.63
            if i == 0:
                mask[top:bottom, left:right] = True
    return dict(rgb=rgb, depth=depth, time=times, intrinsics=intrinsics, far=far), mask


class SyntheticFrames:
    mode = "synthetic_smoke"

    def __init__(self):
        self.data, self.mask = observations()

    def __iter__(self):
        d = self.data
        for i, stamp in enumerate(d["time"]):
            yield Frame(i, float(stamp), d["rgb"][i], d["depth"][i],
                        float(d["far"]), time.perf_counter(), d["intrinsics"])

    def stats(self):
        return {"source_frames": len(self.data["time"]), "queue_dropped": 0,
                "sensor_sequence_gaps": None}


class FixtureEncoder:
    """Cheap deterministic color/texture features. Not a DINO substitute in production."""

    def __call__(self, rgb):
        h, w = rgb.shape[:2]
        rows, cols = 24, 32
        color = np.asarray(Image.fromarray(rgb).resize((cols, rows), Image.Resampling.BOX))
        color = color.reshape(-1, 3).astype(np.float32) / 255
        d = color - np.array([142, 139, 133], dtype=np.float32) / 255
        vectors = np.concatenate([d * 2, d ** 2, np.full_like(d[:, :1], 0.15)], axis=1)
        return Features(Grid(h, w, rows, cols), torch.nn.functional.normalize(torch.from_numpy(vectors)))


def fixture_provider():
    def offline_transport(_url, *, key, payload, timeout):
        # The provider still serializes the actual candidate sheet and parses the
        # wire-format response. Only the network boundary is substituted.
        assert payload["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
        return {
            "choices": [{"message": {"content": (
                '{"status":"selected","region":1,"candidate_ids":[1],'
                '"evidence":"fixture","conflicts":[]}'
            )}}],
        }
    return OpenAICompatibleVLM(
        base_url="https://fixture.invalid/v1", model="offline-fixture",
        key="offline-only", transport=offline_transport,
    )
