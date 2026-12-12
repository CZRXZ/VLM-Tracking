"""Frozen DINOv2 patch encoder and image/grid coordinate mapping."""

from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image


def unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-8)


@dataclass(frozen=True)
class Grid:
    height: int
    width: int
    rows: int
    cols: int

    def mask(self, patch_mask):
        return np.asarray(
            Image.fromarray(patch_mask.astype(np.uint8)).resize(
                (self.width, self.height), Image.Resampling.NEAREST
            ),
            dtype=bool,
        )

    def roi(self, patch_mask):
        rows, cols = np.nonzero(patch_mask)
        min_row, max_row = int(rows.min()), int(rows.max())
        min_col, max_col = int(cols.min()), int(cols.max())
        image_rows = ((2 * np.arange(self.height) + 1) * self.rows) // (2 * self.height)
        image_cols = ((2 * np.arange(self.width) + 1) * self.cols) // (2 * self.width)
        left, right = np.searchsorted(image_cols, (min_col, max_col + 1))
        top, bottom = np.searchsorted(image_rows, (min_row, max_row + 1))
        return [int(left), int(top), int(right), int(bottom)]

    def occupancy(self, mask):
        return np.asarray(
            Image.fromarray(mask.astype(np.float32)).resize(
                (self.cols, self.rows), Image.Resampling.BOX
            )
        )

    def patches(self, mask):
        area = self.occupancy(mask)
        selected = area >= 0.4
        if not selected.any() and area.max() > 0:
            selected = area >= area.max()
        return selected


@dataclass(frozen=True)
class Features:
    grid: Grid
    tokens: torch.Tensor


class Dino:
    def __init__(self, weights, device="cuda"):
        import timm

        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; use --device cpu explicitly for a CPU run")
        self.model = timm.create_model(
            "vit_small_patch14_dinov2", pretrained=False, num_classes=0, img_size=518
        )
        state = torch.load(weights, map_location="cpu", weights_only=True)
        state.pop("mask_token", None)
        self.model.load_state_dict(state, strict=True)
        self.model.eval().requires_grad_(False).to(self.device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device)[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device)[None, :, None, None]
        self.calls = 0

    @torch.inference_mode()
    def __call__(self, rgb):
        resized = Image.fromarray(rgb).resize((518, 518), Image.Resampling.BICUBIC)
        tensor = torch.from_numpy(np.asarray(resized).copy()).to(self.device)
        tensor = (tensor.permute(2, 0, 1).unsqueeze(0).float() / 255 - self.mean) / self.std
        autocast = (
            torch.autocast("cuda", dtype=torch.float16)
            if self.device.type == "cuda"
            else nullcontext()
        )
        with autocast:
            tokens = self.model.forward_features(tensor)[0, self.model.num_prefix_tokens :]
        self.calls += 1
        return Features(Grid(*rgb.shape[:2], 37, 37), torch.nn.functional.normalize(tokens.float()))
