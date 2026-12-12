"""Conservative appearance corroboration for a language-selected instance.

DINO similarity and same-frame contrast are not sufficient identity proofs.
This independent check can only veto, never promote, a tracker match. It
uses the immutable first-frame target and initial visible non-targets, not
labels for later frames, a second VLM call, or the mutable feature memory.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np


# Broad appearance plausibility budgets, in Lab units and normalized costs.
# These are release policy constants, not learned probabilities.
_MAX_CHROMA_DELTA = 34.0
_MAX_LIGHTNESS_DELTA = 29.0
_MAX_VISUAL_COST = 0.33
# A small normalized noise floor plus a relative margin preserves separable
# near-neighbors while refusing cases indistinguishable at crop precision.
_NOISE_FLOOR = 0.0075
_RELATIVE_MARGIN = 0.35
_RECOVERY_COST = 0.24
_TEXTURE_CORRELATION = 0.48
# At least ~1.8 Lab L units of structured contrast and 3x measured local
# noise. The second test keeps the gate from mistaking sensor noise for
# distinctive markings, without discarding genuinely faint patterns.
_TEXTURE_MIN_CONTRAST = 0.055
_TEXTURE_REFERENCE_SNR = 3.0
_CROP_SIDE = 24
_MIN_PIXELS = 48


@dataclass(frozen=True)
class Signature:
    quantiles: np.ndarray
    outline: np.ndarray
    pattern: np.ndarray
    texture_strength: float
    texture_noise: float
    log_aspect: float
    roi: tuple[int, int, int, int]


def describe(rgb, mask):
    ys, xs = np.nonzero(mask)
    if xs.size < _MIN_PIXELS:
        return None
    left, top = int(xs.min()), int(ys.min())
    right, bottom = int(xs.max() + 1), int(ys.max() + 1)
    patch = mask[top:bottom, left:right].astype(np.float32)
    color = cv2.cvtColor(
        rgb[top:bottom, left:right].astype(np.float32) / 255.0,
        cv2.COLOR_RGB2Lab,
    )
    quantiles = np.quantile(color[patch > 0.5], (0.15, 0.5, 0.85), axis=0)
    size = (_CROP_SIDE, _CROP_SIDE)
    outline = cv2.resize(patch, size, interpolation=cv2.INTER_AREA)
    # Illumination-shift-resistant low-frequency pattern. Support masks keep
    # tabletop/background pixels from becoming evidence for identity.
    centered = (color - quantiles[1].astype(np.float32)) / np.array([32., 36., 36.], np.float32)
    foreground = cv2.resize(centered * patch[:, :, None], size, interpolation=cv2.INTER_AREA)
    # A lightly smoothed foreground luminance pattern compares structure
    # rather than the mean hue or a few aliased edge pixels.
    smooth_outline = cv2.GaussianBlur(outline, (5, 5), 0.7)
    pattern = (cv2.GaussianBlur(foreground[:, :, 0], (5, 5), 0.7)
               / np.maximum(smooth_outline, 1e-4))
    supported = outline > 0.65
    strength = float(pattern[supported].std()) if supported.any() else 0.0
    inside = cv2.erode(patch, np.ones((3, 3), dtype=np.uint8)) > 0.5
    raw_lightness = color[:, :, 0] / 32.0
    residual = (raw_lightness - cv2.GaussianBlur(raw_lightness, (3, 3), 0.55))[inside]
    noise = float(1.4826 * np.median(np.abs(residual - np.median(residual)))) if residual.size else 1.0
    for array in (quantiles, outline, pattern):
        array.flags.writeable = False
    return Signature(quantiles, outline, pattern, strength, noise,
                     math.log((right - left) / (bottom - top)), (left, top, right, bottom))


def _correlation(a, b):
    first, second = a - a.mean(), b - b.mean()
    mass = float(np.linalg.norm(first) * np.linalg.norm(second))
    return float(np.clip((first @ second) / mass, -1, 1)) if mass > 1e-6 else None


def _has_texture(signature):
    return signature.texture_strength >= max(
        _TEXTURE_MIN_CONTRAST, _TEXTURE_REFERENCE_SNR * signature.texture_noise,
    )


def _comparison(reference, candidate):
    delta = reference.quantiles - candidate.quantiles
    lightness = float(np.abs(delta[:, 0]).mean())
    chroma = float(np.sqrt(np.sum(delta[:, 1:] ** 2, axis=1).mean()))
    # Compare rotation-equivalent normalized crops. This does not assume a
    # fixed box size or position and therefore allows scale changes/reentry.
    best = 1.0
    chosen_correlation = None
    textured = _has_texture(reference)
    for turns in range(4):
        outline = np.rot90(candidate.outline, turns)
        overlap = float(np.minimum(reference.outline, outline).sum())
        union = float(np.maximum(reference.outline, outline).sum())
        shape = 1.0 - overlap / max(union, 1e-8)
        aspect = (-1 if turns % 2 else 1) * candidate.log_aspect
        shape = 0.65 * shape + 0.35 * min(
            1.0, abs(reference.log_aspect - aspect) / math.log(2.0),
        )
        supported = (reference.outline > 0.65) & (outline > 0.65)
        correlation = None
        if (supported.sum() >= 48 and textured
                and candidate.texture_strength >= max(
                    _TEXTURE_MIN_CONTRAST / 2, 2 * candidate.texture_noise,
                )):
            normalized = np.rot90(candidate.pattern, turns)
            correlation = _correlation(reference.pattern[supported], normalized[supported])
        detail = (0.5 * (1 - correlation) if correlation is not None
                  else 0.5 if textured else 0.0)
        cost = 0.19 * shape + 0.30 * detail
        if cost < best:
            best, chosen_correlation = cost, correlation
    total = best + 0.36 * min(1.0, chroma / 45.0) + 0.15 * min(1.0, lightness / 35.0)
    return total, chroma, lightness, chosen_correlation


def costs(reference, candidate):
    return _comparison(reference, candidate)[:3]


def _separated(best, alternative):
    return best + max(_NOISE_FLOOR, _RELATIVE_MARGIN * best) < alternative


@dataclass(frozen=True)
class Evidence:
    allowed: frozenset[int]
    signatures: dict
    reason: str | None


class IdentityGate:
    def __init__(self, rgb, initial_mask, initial_regions):
        self._target = describe(rgb, initial_mask)
        if self._target is None:
            raise ValueError("Initial object mask is too small to corroborate identity")
        negative = []
        for region in initial_regions:
            # An initial segment overlapping the language-selected mask is not a
            # reliable negative. Unseen objects are never assumed to be negatives.
            if not np.any(initial_mask & region) and (item := describe(rgb, region)) is not None:
                negative.append(item)
        self._negative = tuple(negative)
        self._pending = None

    def assess(self, rgb, regions):
        choices = {}
        blocked_by_negative = False
        blocked_by_detail = False
        for region in regions:
            item = describe(rgb, region)
            if item is None:
                continue
            positive, chroma, lightness, correlation = _comparison(self._target, item)
            if positive > _MAX_VISUAL_COST or chroma > _MAX_CHROMA_DELTA or lightness > _MAX_LIGHTNESS_DELTA:
                continue
            if _has_texture(self._target) and (
                correlation is None or correlation < _TEXTURE_CORRELATION
            ):
                blocked_by_detail = True
                continue
            negative = min((costs(other, item)[0] for other in self._negative), default=math.inf)
            if not _separated(positive, negative):
                blocked_by_negative = True
                continue
            choices[id(region)] = (positive, item)
        if not choices:
            reason = ("identity_known_distractor" if blocked_by_negative
                      else "identity_detail_mismatch" if blocked_by_detail
                      else "identity_appearance_mismatch" if len(regions) else "identity_no_region")
            return Evidence(frozenset(), {}, reason)
        ordered = sorted(choices, key=lambda key: choices[key][0])
        if len(ordered) > 1 and not _separated(choices[ordered[0]][0], choices[ordered[1]][0]):
            return Evidence(frozenset(), {}, "identity_ambiguous")
        first = ordered[0]
        return Evidence(frozenset((first,)), {first: choices[first][1]}, None)

    def observe_recovery(self, signature):
        """Require two successive corroborated matches with local continuity."""
        if signature is None:
            self._pending = None
            return False
        older, self._pending = self._pending, signature
        if older is None:
            return False
        a, b = older.roi, signature.roi
        displacement = math.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2)
        extent = max(math.hypot(a[2] - a[0], a[3] - a[1]), math.hypot(b[2] - b[0], b[3] - b[1]))
        if displacement > extent or costs(older, signature)[0] > _RECOVERY_COST:
            return False
        self._pending = None
        return True
