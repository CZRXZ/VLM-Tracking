"""RGB feature association and bounded, per-instance appearance memory."""

from dataclasses import dataclass, field

import numpy as np
import torch
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from .features import unit
from .gate import load as load_gate, probability


@dataclass(frozen=True)
class Config:
    floor: float = 0.50
    margin: float = 0.025
    proposal_floor: float = 0.46
    local_floor: float = 0.55
    use_local: bool = True
    recent: bool = True
    anchor_budget: int = 4
    patch_budget: int = 16
    write_floor: float = 0.75
    write_margin: float = 0.05
    diversity: float = 0.92
    discount_per_second: float = 0.0
    area_penalty: float = 0.055
    cfar: bool = False
    cfar_k: float = 4.0
    cfar_floor: float = 0.55
    cfar_ring: int = 2
    cfar_null: int = 24
    cfar_samples: int = 64
    cfar_spread_floor: float = 0.01
    cfar_union: bool = True
    lcc: bool = False
    lcc_alpha: float = 0.01
    lcc_fdr_q: float = 0.05
    lcc_ring: int = 3
    lcc_samples: int = 128
    lcc_global_samples: int = 256
    lcc_min_samples: int = 32
    lcc_write_alpha: float = 0.005
    lcc_global: bool = True
    lcc_margin: bool = False
    lcc_identity_guard: bool = False
    rgbd_color_gap: float | None = None
    memory_bank: bool = False
    bank_budget: int = 4
    bank_diversity: float = 0.92
    gate_model: str = ""
    gate_threshold: float = 0.9
    gate_track: str = "mouse"
    # B3 reliability variants.  All default off so A0 is byte-for-byte policy
    # compatible with the frozen B2 Guard.
    memory_reliability: bool = False
    patch_reliability: bool = False
    pollution_guard: bool = False
    patch_min_matches: int = 2
    patch_quality_floor: float = 0.30
    anchor_quality_floor: float = 0.50
    slot_init_base: float = 1.00
    slot_anchor_base: float = 0.90
    slot_bank_base: float = 0.80
    slot_recent_base: float = 0.65


@dataclass(frozen=True)
class Frame:
    frame_id: int
    timestamp: float
    rgb: np.ndarray
    depth: np.ndarray | None
    far_m: float
    acquired: float
    intrinsics: np.ndarray | None = None


@dataclass
class View:
    frame_id: int
    timestamp: float
    pooled: np.ndarray
    patches: np.ndarray
    positions: np.ndarray
    mask: np.ndarray
    reliability: float = 1.0
    patch_quality: float = 1.0
    reliable_patches: int = 0


@dataclass
class Track:
    instance_id: int
    name: str
    anchors: list[View]
    recent: View | None = None
    strong_streak: int = 0
    pending: View | None = None
    semantic: str = "known"
    bank: list[View] = field(default_factory=list)
    bank_pending: View | None = None
    bank_streak: int = 0
    anchor_depth: float | None = None
    recent_reliability: float = 1.0
    lost_streak: int = 0

    def views(self, config):
        views = [*self.anchors, *self.bank]
        if config.recent and self.recent and all(
            self.recent.frame_id != view.frame_id for view in views
        ):
            return [*views, self.recent] if config.anchor_budget else [self.recent, *self.bank]
        return views


@dataclass
class Candidate:
    mask: np.ndarray
    appearance: View
    sources: set[int] = field(default_factory=set)
    pixel_mask: np.ndarray | None = None
    patch_cache: dict[int, tuple[np.ndarray, float, int, np.ndarray | None]] = field(default_factory=dict)


def bbox(mask):
    rows, cols = np.nonzero(mask)
    return [int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1]


def overlap(first, second):
    intersect = np.count_nonzero(first & second)
    return intersect / max(1, np.count_nonzero(first | second))


def box_overlap(first, second):
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    area = (first[2] - first[0]) * (first[3] - first[1])
    area += (second[2] - second[0]) * (second[3] - second[1])
    return intersection / max(1, area - intersection)


def sample_indices(positions, budget):
    if len(positions) <= budget:
        return np.arange(len(positions))
    selected = [len(positions) // 2]
    distances = np.full(len(positions), np.inf)
    for _ in range(1, budget):
        distances = np.minimum(distances, ((positions - positions[selected[-1]]) ** 2).sum(axis=1))
        selected.append(int(np.argmax(distances)))
    return np.asarray(selected)


def describe(mask, tokens, frame_id, timestamp, budget):
    positions = np.argwhere(mask)
    values = tokens[mask]
    selected = sample_indices(positions, budget)
    return View(frame_id, timestamp, unit(values.mean(axis=0)), values[selected],
                positions[selected], mask.copy())


def exclusive_patches(grid, regions):
    if not regions:
        return []
    occupancy = np.stack([grid.occupancy(mask) for mask in regions])
    winner = occupancy.argmax(axis=0)
    return [(winner == index) & (area >= 0.60) for index, area in enumerate(occupancy)]


def local_evidence(first, second, floor, weights=None):
    source = first.patches[sample_indices(first.positions, min(len(first.patches), len(second.patches)))]
    target = second.patches[sample_indices(second.positions, min(len(first.patches), len(second.patches)))]
    if weights is not None and len(weights) == len(second.patches):
        selected = sample_indices(second.positions, len(target))
        keep = np.asarray(weights, dtype=np.float32)[selected] >= 0.25
        source, target = source[keep], target[keep]
    budget = min(len(source), len(target))
    if budget == 0:
        return None, 0, 0
    similarity = source @ target.T
    nearest = similarity.argmax(axis=1)
    rows = np.arange(budget)
    valid = (similarity.argmax(axis=0)[nearest] == rows) & (similarity[rows, nearest] >= floor)
    scores = similarity[rows, nearest][valid]
    count = len(scores)
    return (float(np.median(scores)) if count else None, count, budget)


def depth_median(depth, mask, far_m):
    if depth is None:
        return None
    values = depth[mask]
    valid = np.isfinite(values) & (values > 0) & (values < far_m * (1 - 1e-5))
    return float(np.median(values[valid])) if valid.any() else None


def assign(scores, allowed, floor):
    if not scores.size:
        return {}
    rows, cols = scores.shape
    utilities = np.zeros((rows, cols + rows))
    utilities[:, :cols] = np.where(allowed, scores - floor + 1e-6, -1e6)
    indices, choices = linear_sum_assignment(utilities, maximize=True)
    return {int(row): int(col) for row, col in zip(indices, choices)
            if col < cols and allowed[row, col]}


class Tracker:
    def __init__(self, config=Config()):
        self.config = config
        self.tracks = {}
        self.last_frame = -1
        self.last_timestamp = -np.inf
        self.next_id = 1
        self.background = None
        self.trace_enabled = False
        self.response_maps = {}
        self.sampled_patches = {}
        self.diagnostics = False
        self.last_candidates = []
        self.last_features = None
        self.last_candidate_info = []
        self.gate = load_gate(config.gate_model) if config.gate_model else None
        self.last_gate = {}

    def enroll(self, name, appearance, instance_id=None, semantic="known"):
        instance_id = self.next_id if instance_id is None else instance_id
        if instance_id in self.tracks:
            raise ValueError(f"Duplicate instance ID {instance_id}")
        self.next_id = max(self.next_id, instance_id + 1)
        track = Track(instance_id, name, [appearance], semantic=semantic)
        self.tracks[instance_id] = track
        return track

    def check_order(self, frame):
        if frame.frame_id <= self.last_frame or frame.timestamp < self.last_timestamp:
            raise ValueError("Frames must arrive once and in order")
        self.last_frame, self.last_timestamp = frame.frame_id, frame.timestamp

    def record(self, frame, grid, track, mask, score, matched, write, state, pixel_mask=None, **details):
        image_mask = pixel_mask if pixel_mask is not None else (grid.mask(mask) if mask is not None else None)
        return {
            "instance_id": track.instance_id, "name": track.name, "semantic": track.semantic,
            "roi": bbox(image_mask) if image_mask is not None else None, "score": score,
            "state": state, "matched_view": matched, "write_decision": write,
            "depth_m": depth_median(frame.depth, image_mask, frame.far_m)
            if image_mask is not None else None,
            "bank_size": len(track.bank), "lost_streak": track.lost_streak, **details,
        }

    def initialize(self, frame, features, ids, names):
        self.check_order(frame)
        if ids.shape != frame.rgb.shape[:2]:
            raise ValueError("Initial mask must align with RGB")
        tokens = features.tokens.cpu().numpy().reshape(features.grid.rows, features.grid.cols, -1)
        records = []
        foreground = np.zeros(tokens.shape[:2], dtype=bool)
        initial = sorted(names.items())
        regions = [ids == instance_id for instance_id, _ in initial]
        for (instance_id, name), pixel_mask, mask in zip(initial, regions, exclusive_patches(features.grid, regions)):
            if not mask.any():
                continue
            foreground |= mask
            view = describe(mask, tokens, frame.frame_id, frame.timestamp, self.config.patch_budget)
            track = self.enroll(name, view, instance_id)
            track.anchor_depth = depth_median(frame.depth, pixel_mask, frame.far_m)
            if self.trace_enabled:
                self.sampled_patches[instance_id] = view.positions
            records.append(self.record(frame, features.grid, track, mask, None, None, "initial", "tracked",
                                       pixel_mask=pixel_mask))
        if not records:
            raise ValueError("At least one visible initial instance is required")
        background = ~ndimage.binary_dilation(foreground)
        positions = np.argwhere(background)
        if len(positions):
            selection = sample_indices(positions, 160)
            self.background = torch.from_numpy(tokens[background][selection]).to(features.tokens.device)
        return records

    def proposals(self, features, tracks):
        groups = [np.concatenate([view.patches for view in track.views(self.config)]) for track in tracks]
        bank = torch.from_numpy(np.concatenate(groups)).to(features.tokens.device)
        similarity = features.tokens @ bank.T
        maps = torch.stack([part.amax(dim=1) for part in similarity.split([len(group) for group in groups], dim=1)])
        maps = maps.cpu().numpy().reshape(-1, features.grid.rows, features.grid.cols)
        if self.trace_enabled:
            self.response_maps = {track.instance_id: response for track, response in zip(tracks, maps)}
        background = None if self.background is None else (
            features.tokens @ self.background.T
        ).amax(dim=1).cpu().numpy().reshape(maps.shape[1:])
        masks = []
        for row, (track, response) in enumerate(zip(tracks, maps)):
            smooth = ndimage.gaussian_filter(response, 0.55)
            rivals = np.delete(maps, row, axis=0).max(axis=0, initial=-1)
            if background is not None:
                rivals = np.maximum(rivals, background)
            contrast = ndimage.gaussian_filter(response - rivals, 0.5)
            picked = []
            foregrounds = [(smooth >= max(self.config.proposal_floor, float(smooth.max()) - gap))
                           for gap in (0.15, 0.075)]
            foregrounds.extend((smooth >= self.config.proposal_floor) & (contrast > level)
                               for level in (-0.025, 0.02))
            for foreground in foregrounds:
                labels, count = ndimage.label(foreground, np.ones((3, 3)))
                if not count:
                    continue
                peaks = ndimage.maximum(smooth, labels, index=np.arange(1, count + 1))
                for label in np.argsort(-peaks)[:3] + 1:
                    mask = labels == label
                    if np.count_nonzero(mask) < 2 or any(overlap(mask, old) > 0.78 for old in picked):
                        continue
                    picked.append(mask)
                    masks.append((mask, track.instance_id))
        return masks

    def slot_weight(self, track, view):
        """Base weight times independently estimated slot reliability."""
        if not self.config.memory_reliability:
            return 1.0
        if view is track.anchors[0]:
            base, reliability = self.config.slot_init_base, 1.0
        elif any(view is anchor for anchor in track.anchors[1:]):
            base, reliability = self.config.slot_anchor_base, view.reliability
        elif any(view is item for item in track.bank):
            base, reliability = self.config.slot_bank_base, view.reliability
        elif track.recent is not None and view is track.recent:
            base, reliability = self.config.slot_recent_base, track.recent_reliability
        else:
            base, reliability = self.config.slot_bank_base, view.reliability
        return float(base * min(1.0, max(0.0, reliability)))

    def candidate_patch_evidence(self, track, candidate_obj, view):
        """Per-patch reliability against trusted anchors only.

        A patch is reliable only when it has a mutual nearest neighbour in at
        least one trusted anchor above the existing local floor.  The recent
        slot is deliberately excluded, so a wrong recent cannot bootstrap
        itself.  Returns (weighted pooled feature, quality, count, weights).
        """
        if not self.config.patch_reliability or candidate_obj is None:
            return view.pooled, 1.0, len(view.patches), None
        cached = candidate_obj.patch_cache.get(track.instance_id)
        if cached is not None:
            return cached
        count = len(view.patches)
        if not count:
            result = (view.pooled, 0.0, 0, np.zeros(0, dtype=np.float32))
            candidate_obj.patch_cache[track.instance_id] = result
            return result
        best = np.zeros(count, dtype=np.float32)
        for anchor in track.anchors:
            if not len(anchor.patches):
                continue
            similarity = view.patches @ anchor.patches.T
            nearest = similarity.argmax(axis=1)
            score = similarity[np.arange(count), nearest]
            reverse = similarity.argmax(axis=0)
            mutual = reverse[nearest] == np.arange(count)
            best = np.maximum(best, np.where(mutual, score, 0.0))
        floor = self.config.local_floor
        weights = np.clip((best - floor) / max(1e-6, 1.0 - floor), 0.0, 1.0)
        reliable = int(np.count_nonzero(weights >= 0.25))
        mass = float(weights.sum())
        if mass <= 0.5 or reliable < min(self.config.patch_min_matches, count):
            result = (view.pooled, 0.0, reliable, weights)
            candidate_obj.patch_cache[track.instance_id] = result
            return result
        pooled = unit((weights[:, None] * view.patches).sum(axis=0) / (mass + 1e-8))
        quality = float(weights.mean())
        result = (pooled, quality, reliable, weights)
        candidate_obj.patch_cache[track.instance_id] = result
        return result

    def observation_reliability(self, track, candidate, score, support, budget, quality):
        """Independent reliability for a new recent/anchor observation.

        It is estimated against the read-only/multi-view anchors, never
        against the candidate itself or the previous recent slot.
        """
        if not self.config.memory_reliability:
            return 1.0
        anchor_similarity = max((float(candidate.pooled @ anchor.pooled)
                                 for anchor in track.anchors), default=0.0)
        local = [local_evidence(anchor, candidate, self.config.local_floor)[0]
                 for anchor in track.anchors]
        local_strength = max((value for value in local if value is not None), default=0.0)
        coverage = float(support) / max(1, budget)
        value = (0.45 * np.clip(anchor_similarity, 0.0, 1.0)
                 + 0.25 * np.clip(local_strength, 0.0, 1.0)
                 + 0.20 * np.clip(coverage, 0.0, 1.0)
                 + 0.10 * np.clip(score, 0.0, 1.0))
        if self.config.patch_reliability:
            value *= 0.40 + 0.60 * np.clip(quality, 0.0, 1.0)
        return float(np.clip(value, 0.0, 1.0))

    def appearance_score(self, track, candidate, timestamp, local=None, candidate_obj=None):
        best = None
        candidate_area = np.count_nonzero(candidate.mask)
        use_local = self.config.use_local if local is None else local
        pooled, quality, reliable, patch_weights = self.candidate_patch_evidence(
            track, candidate_obj, candidate)
        if self.config.patch_reliability and quality <= 0.0:
            return None
        views = track.views(self.config)
        slot_max = max((self.slot_weight(track, view) for view in views), default=1.0)
        for view in views:
            raw = float(view.pooled @ pooled)
            area_ratio = candidate_area / np.count_nonzero(view.mask)
            penalty = self.config.area_penalty * abs(np.log(area_ratio))
            score = (raw - self.config.discount_per_second * (timestamp - view.timestamp) - penalty)
            if self.config.memory_reliability and slot_max > 0:
                score *= self.slot_weight(track, view) / slot_max
            components = {"raw": raw, "area_ratio": area_ratio, "area_penalty": penalty,
                          "patch_quality": float(quality),
                          "reliable_patches": int(reliable),
                          "slot_weight": float(self.slot_weight(track, view) / max(1e-8, slot_max))
                          if self.config.memory_reliability else 1.0}
            if best is not None and score <= best[0]:
                continue
            if use_local:
                strength, count, budget = local_evidence(
                    view, candidate, self.config.local_floor, patch_weights)
                if budget <= 0 or count < min(2, budget):
                    continue
                best = (score, view.frame_id, strength, count, budget, components)
            else:
                best = (score, view.frame_id, view, components)
        if best is None:
            return None
        if not use_local:
            score, view_id, view, components = best
            strength, count, budget = local_evidence(
                view, candidate, self.config.local_floor, patch_weights)
            return score, view_id, strength, count, budget, components
        return best

    def cfar_stat(self, track, candidate, grid_flat):
        pooled = np.stack([view.pooled for view in track.views(self.config)])
        ring = ndimage.binary_dilation(candidate.mask, iterations=self.config.cfar_ring) & ~candidate.mask
        index = np.flatnonzero(ring.ravel())
        if len(index) < 8:
            return None
        region = np.flatnonzero(np.asarray(candidate.mask).ravel())
        if not len(region):
            return None
        score = float((pooled @ unit(grid_flat[region].mean(axis=0))).max())
        count = int(min(self.config.cfar_samples, len(region)))
        offsets = np.arange(count)[None, :] + np.arange(self.config.cfar_null)[:, None] * count
        picks = index[offsets % len(index)]
        null = (unit(grid_flat[picks].mean(axis=1)) @ pooled.T).max(axis=1)
        median = float(np.median(null))
        spread = max(float(np.median(np.abs(null - median)) * 1.4826), self.config.cfar_spread_floor)
        return (score - median) / spread, median, spread

    def lcc_stat(self, track, candidate, grid_flat, exclude_local, exclude_global):
        """Local conformal contrast: rank the candidate against its neighbourhood."""
        pooled = np.stack([view.pooled for view in track.views(self.config)])
        region = np.flatnonzero(candidate.mask.ravel())
        if not len(region):
            return None
        score = float((pooled @ unit(grid_flat[region].mean(axis=0))).max())
        ring = ndimage.binary_dilation(candidate.mask, iterations=self.config.lcc_ring) & ~candidate.mask
        ring &= ~exclude_local
        index = np.flatnonzero(ring.ravel())
        if len(index) < self.config.lcc_min_samples:
            ring = (ndimage.binary_dilation(candidate.mask, iterations=2 * self.config.lcc_ring)
                    & ~candidate.mask & ~exclude_local)
            index = np.flatnonzero(ring.ravel())
        if len(index) < self.config.lcc_min_samples:
            return None
        count = int(min(len(region), self.config.patch_budget))
        picks = index[(np.arange(self.config.lcc_samples * count) * 7) % len(index)]
        local = (unit(grid_flat[picks.reshape(-1, count)].mean(axis=1)) @ pooled.T).max(axis=1)
        background = np.flatnonzero((~exclude_global).ravel())
        if len(background) < self.config.lcc_min_samples:
            return None
        global_picks = background[(np.arange(self.config.lcc_global_samples * count) * 11)
                                  % len(background)]
        overall = (unit(grid_flat[global_picks.reshape(-1, count)].mean(axis=1)) @ pooled.T).max(axis=1)
        p_local = (1 + int(np.count_nonzero(local >= score))) / (len(local) + 1)
        if not self.config.lcc_global:
            median = float(np.median(local))
            return float(p_local), p_local, p_local, median, median
        p_global = (1 + int(np.count_nonzero(overall >= score))) / (len(overall) + 1)
        return float(max(p_local, p_global)), p_local, p_global, float(np.median(local)), float(np.median(overall))

    def candidate_ious(self, truth):
        if self.last_features is None or truth is None:
            return []
        grid = self.last_features.grid
        return [overlap(grid.mask(item.mask), truth) for item in self.last_candidates]

    def diagnose(self, truth):
        features = self.last_features
        if features is None or truth is None:
            return None
        grid = features.grid
        tokens = features.tokens.cpu().numpy().reshape(grid.rows, grid.cols, -1)
        inside = grid.occupancy(truth) >= 0.5
        if not inside.any():
            return {"visible_grid": False}
        pooled = unit(tokens[inside].mean(axis=0))
        tracks = []
        for track in self.tracks.values():
            views = track.views(self.config)
            similarity = [float(view.pooled @ pooled) for view in views]
            tracks.append({"id": track.instance_id, "best": max(similarity),
                           "views": len(similarity),
                           "frame_ids": [view.frame_id for view in views]})
        candidates = []
        for index, item in enumerate(self.last_candidates):
            pixel = grid.mask(item.mask)
            info = self.last_candidate_info[index] if index < len(self.last_candidate_info) else None
            candidates.append({"iou": overlap(pixel, truth),
                               "area_ratio": float(np.count_nonzero(pixel)
                                                   / max(1, np.count_nonzero(truth))),
                               "grid_iou": overlap(item.mask, inside),
                               "tracks": info["tracks"] if info else []})
        return {"visible_grid": True, "area": float(inside.mean()),
                "tracks": tracks, "candidates": candidates}

    def update(self, track, candidate, score, margin, support, budget, *,
               quality=1.0, pooled=None):
        config = self.config
        if config.pollution_guard:
            if quality < config.patch_quality_floor:
                track.strong_streak = 0
                track.pending = None
                return "frozen_patch_quality"
            if support < min(config.patch_min_matches, budget):
                track.strong_streak = 0
                track.pending = None
                return "frozen_patch_support"
        if score < config.write_floor or margin < config.write_margin or support < min(3, budget):
            track.strong_streak = 0
            track.pending = None
            return "frozen_quality"
        effective = candidate.pooled if pooled is None else pooled
        if float(effective @ track.anchors[0].pooled) < config.floor:
            track.strong_streak = 0
            track.pending = None
            return "frozen_anchor_disagrees"
        area = np.count_nonzero(candidate.mask)
        if not 0.60 <= area / np.count_nonzero(track.anchors[0].mask) <= 1.55:
            track.strong_streak = 0
            track.pending = None
            return "frozen_extent"
        if track.pending is not None and float(track.pending.pooled @ candidate.pooled) >= config.diversity:
            track.strong_streak += 1
        else:
            track.strong_streak = 1
        track.pending = candidate
        reliability = self.observation_reliability(
            track, candidate, score, support, budget, quality)
        if config.recent:
            candidate.reliability = reliability
            track.recent_reliability = (reliability if track.recent is None else
                                        0.70 * track.recent_reliability + 0.30 * reliability)
            track.recent = candidate
        if track.strong_streak < 2:
            return "recent" if config.recent else "frozen_policy"
        if config.pollution_guard and quality < config.anchor_quality_floor:
            return "frozen_anchor_quality"
        similarities = np.asarray([effective @ anchor.pooled for anchor in track.anchors])
        if similarities.max() >= config.diversity:
            return "recent" if config.recent else "frozen_policy"
        if len(track.anchors) < config.anchor_budget:
            candidate.reliability = reliability
            track.anchors.append(candidate)
            return "anchor_added"
        if config.anchor_budget > 1:
            bank = np.stack([anchor.pooled for anchor in track.anchors])
            redundancy = bank @ bank.T
            np.fill_diagonal(redundancy, -np.inf)
            worst = 1 + int(redundancy.max(axis=1)[1:].argmax())
            if redundancy.max(axis=1)[worst] > similarities.max():
                candidate.reliability = reliability
                track.anchors[worst] = candidate
                return "anchor_replaced"
        return "recent" if config.recent else "frozen_policy"

    def write_bank(self, track, candidate, pixel_mask, depth, p):
        """Store confirmed appearance patches under a stricter gate than anchors."""
        config = self.config
        if not (config.memory_bank and config.lcc):
            return "disabled"
        if p is None or not np.isfinite(p) or p > config.lcc_write_alpha:
            track.bank_streak = 0
            track.bank_pending = None
            return "frozen_bank_p"
        area = np.count_nonzero(candidate.mask)
        reference = np.count_nonzero(track.anchors[0].mask)
        if depth is not None and track.anchor_depth:
            reference *= (track.anchor_depth / depth) ** 2
        if not 0.45 <= area / max(1.0, reference):
            track.bank_streak = 0
            track.bank_pending = None
            return "frozen_bank_extent"
        if track.bank_pending is not None and float(
                track.bank_pending.pooled @ candidate.pooled) >= config.bank_diversity:
            track.bank_streak += 1
        else:
            track.bank_streak = 1
        track.bank_pending = candidate
        if track.bank_streak < 2:
            return "bank_pending"
        views = [*track.anchors, *track.bank]
        if any(float(view.pooled @ candidate.pooled) >= config.bank_diversity for view in views):
            return "bank_redundant"
        if len(track.bank) < config.bank_budget:
            track.bank.append(candidate)
            return "bank_added"
        bank = np.stack([view.pooled for view in track.bank])
        redundancy = bank @ bank.T
        np.fill_diagonal(redundancy, -np.inf)
        worst = int(redundancy.max(axis=1).argmax())
        track.bank[worst] = candidate
        return "bank_replaced"

    def step(self, frame, features, *, diagnostic_masks=None, instance_masks=None,
             update_memory=True, confirmation_masks=None):
        self.check_order(frame)
        self.response_maps.clear()
        self.sampled_patches.clear()
        grid = features.grid
        tracks = list(self.tracks.values())
        tokens = features.tokens.cpu().numpy().reshape(grid.rows, grid.cols, -1)
        grid_flat = tokens.reshape(-1, tokens.shape[-1])
        candidates = []
        global_regions = self.proposals(features, tracks) if diagnostic_masks is None else []
        regions = diagnostic_masks if diagnostic_masks is not None else instance_masks
        if regions is not None:
            proposals = [(mask, 0, region) for mask, region in zip(exclusive_patches(grid, regions), regions)]
        else:
            proposals = [(mask, source, None) for mask, source in global_regions]
        for mask, source, pixel_mask in proposals:
            if not mask.any():
                continue
            duplicate = next((item for item in candidates if overlap(mask, item.mask) > 0.78), None)
            if duplicate is not None:
                duplicate.sources.add(source)
                continue
            candidates.append(Candidate(mask, describe(mask, tokens, frame.frame_id,
                                        frame.timestamp, self.config.patch_budget), {source}, pixel_mask))
        scores = np.full((len(tracks), len(candidates)), -np.inf)
        evidence = {}
        cfar_values = np.full_like(scores, np.nan)
        cfar_medians = np.full_like(scores, np.nan)
        cfar_spreads = np.full_like(scores, np.nan)
        for row, track in enumerate(tracks):
            for col, candidate in enumerate(candidates):
                if candidate.sources != {0} and track.instance_id not in candidate.sources:
                    continue
                match = self.appearance_score(track, candidate.appearance, frame.timestamp,
                                               candidate_obj=candidate)
                if match is not None:
                    scores[row, col] = match[0]
                    evidence[row, col] = match[1:]
                if self.config.cfar:
                    stat = self.cfar_stat(track, candidate, grid_flat)
                    if stat is not None:
                        cfar_values[row, col], cfar_medians[row, col], cfar_spreads[row, col] = stat
        lcc_p = np.full_like(scores, np.nan)
        lcc_local = np.full_like(scores, np.nan)
        lcc_global = np.full_like(scores, np.nan)
        lcc_median_local = np.full_like(scores, np.nan)
        lcc_median_global = np.full_like(scores, np.nan)
        if self.config.lcc and candidates:
            masks = [candidate.mask for candidate in candidates]
            exclude_global = np.zeros_like(masks[0], dtype=bool)
            for mask in masks:
                exclude_global |= mask
            for row in range(len(tracks)):
                for col, candidate in enumerate(candidates):
                    if not np.isfinite(scores[row, col]):
                        continue
                    exclude_local = np.zeros_like(exclude_global, dtype=bool)
                    for other, mask in enumerate(masks):
                        if other != col:
                            exclude_local |= mask
                    stat = self.lcc_stat(tracks[row], candidate, grid_flat,
                                         exclude_local, exclude_global)
                    if stat is None:
                        continue
                    (lcc_p[row, col], lcc_local[row, col], lcc_global[row, col],
                     lcc_median_local[row, col], lcc_median_global[row, col]) = stat

        def lcc_fields(row, col):
            if not self.config.lcc or col is None:
                return {}
            values = (lcc_p, lcc_local, lcc_global, lcc_median_local, lcc_median_global)
            names = ("p_lcc", "p_local", "p_global", "lcc_local_median", "lcc_global_median")
            return {name: (float(array[row, col]) if np.isfinite(array[row, col]) else None)
                    for name, array in zip(names, values)}

        gate_matrix = None
        gate_row = None
        gate_scores = None
        if self.gate is not None:
            gate_row = next((index for index, track in enumerate(tracks)
                             if track.name == self.config.gate_track), None)
        if gate_row is not None:
            gate_matrix = np.zeros_like(scores, dtype=bool)
            gate_scores = np.full_like(scores, np.nan)
            for col, candidate in enumerate(candidates):
                item = evidence.get((gate_row, col))
                if item is None:
                    continue
                view_id, strength, local_count, budget, components = item
                rivals = [scores[other, col] for other in range(len(tracks))
                          if other != gate_row and np.isfinite(scores[other, col])]
                rival = max(rivals) if rivals else None
                area_ratio = components.get("area_ratio")
                age = 0.0 if view_id is None or view_id < 0 else float(max(0.0, frame.frame_id - view_id))
                vector = [
                    float(scores[gate_row, col]),
                    0.0 if rival is None else float(rival),
                    0.0 if rival is None else float(scores[gate_row, col] - rival),
                    0.0 if local_count is None else float(local_count) / 16.0,
                    0.0 if strength is None else float(strength),
                    0.0 if not area_ratio else float(np.log(max(area_ratio, 1e-3))),
                    float(np.log1p(np.count_nonzero(candidate.mask))) / 10.0,
                    len(candidates) / 10.0,
                    1.0,
                    1.0 if view_id == -1 else 0.0,
                    min(age, 200.0) / 200.0,
                ]
                value = probability(self.gate, vector)
                gate_scores[gate_row, col] = value
                gate_matrix[gate_row, col] = value >= self.config.gate_threshold
            self.last_gate = {track.instance_id: gate_scores[index]
                              for index, track in enumerate(tracks)}
        if instance_masks is not None and diagnostic_masks is None and candidates:
            indices = {track.instance_id: row for row, track in enumerate(tracks)}
            proposed = np.zeros_like(scores, dtype=bool)
            regions_flat = np.stack([candidate.mask.ravel() for candidate in candidates]).astype(np.float32)
            region_area = regions_flat.sum(axis=1)
            for mask, source in global_regions:
                intersection = regions_flat @ mask.ravel().astype(np.float32)
                proposed[indices[source]] |= intersection >= np.maximum(1, 0.20 * region_area)
            association_scores = np.where(proposed, scores, -np.inf)
        else:
            association_scores = scores
        candidate_boxes = [bbox(item.pixel_mask) if item.pixel_mask is not None else grid.roi(item.mask)
                           for item in candidates]
        distinct = np.ones((len(candidates), len(candidates)), dtype=bool)
        flat = np.asarray([item.mask.ravel() for item in candidates], dtype=np.float32)
        if flat.size:
            inter = flat @ flat.T
            area = flat.sum(axis=1)
            distinct = inter / np.maximum(1, area[:, None] + area - inter) < 0.30
        margins = np.full_like(scores, -np.inf)
        if self.config.lcc:
            allowed = np.zeros_like(scores, dtype=bool)
            best = {}
            for row in range(len(tracks)):
                eligible = np.isfinite(lcc_p[row])
                if self.config.lcc_identity_guard:
                    eligible &= (np.isfinite(association_scores[row])
                                 & (scores[row] >= self.config.floor)
                                 & (lcc_p[row] <= self.config.lcc_alpha))
                cols = np.flatnonzero(eligible)
                if not len(cols):
                    continue
                if self.config.lcc_identity_guard:
                    # Contrast indicates significance; appearance ranks plausible identities.
                    order = np.lexsort((lcc_p[row, cols], -scores[row, cols]))
                else:
                    order = np.lexsort((-scores[row, cols], lcc_p[row, cols]))
                col = int(cols[order[0]])
                best[row] = (col, float(lcc_p[row, col]))
            ranked = sorted(best, key=lambda row: best[row][1])
            cutoff = None
            for rank, row in enumerate(ranked, start=1):
                if best[row][1] <= self.config.lcc_fdr_q * rank / len(ranked):
                    cutoff = best[row][1]
            if cutoff is not None:
                for row in ranked:
                    col, value = best[row]
                    if value <= cutoff:
                        allowed[row, col] = True
        elif self.config.cfar:
            contrast = ((association_scores >= self.config.cfar_floor)
                        & (cfar_values >= self.config.cfar_k))
            if self.config.cfar_union:
                allowed = (association_scores >= self.config.floor) | contrast
            else:
                allowed = contrast
        else:
            allowed = association_scores >= self.config.floor
        if gate_row is not None and gate_matrix is not None:
            allowed[gate_row, :] = (gate_matrix[gate_row, :]
                                    & np.isfinite(association_scores[gate_row, :]))
        if self.config.pollution_guard:
            for row, col in zip(*np.nonzero(allowed)):
                item = evidence.get((row, int(col)))
                if item is not None and item[4].get("patch_quality", 1.0) <= 0.0:
                    allowed[row, col] = False
        if (not self.config.lcc) or self.config.lcc_margin:
            for row, col in zip(*np.nonzero(allowed)):
                rival_id = max((match[0] for index, rival in enumerate(tracks) if index != row
                                if (match := self.appearance_score(rival, candidates[col].appearance,
                                                                   frame.timestamp,
                                                                   candidate_obj=candidates[col])) is not None), default=-np.inf)
                rival_region = association_scores[row, distinct[col]].max(initial=-np.inf)
                margins[row, col] = scores[row, col] - max(rival_id, rival_region)
            allowed &= margins >= self.config.margin
        if confirmation_masks is not None:
            # Corroboration can veto a proposed match before both output and
            # memory writes. Excluded masks still participate in contrast.
            corroborated = np.asarray([id(item.pixel_mask) in confirmation_masks
                                       for item in candidates], dtype=bool)
            allowed &= corroborated[None, :]
        selected = assign(scores, allowed, 0.0 if self.config.lcc else self.config.floor)
        occupied = []
        accepted = {}
        for row, col in sorted(selected.items(), key=lambda item: -scores[item]):
            if any(not distinct[col, previous] for previous in occupied):
                continue
            occupied.append(col)
            accepted[row] = col
        rough = {}
        if instance_masks is not None and diagnostic_masks is None:
            rough = self.rough_locations(tracks, accepted, global_regions, candidates, tokens, frame)
        records = []
        masks = {}
        pixel_masks = {}
        for row, track in enumerate(tracks):
            ranked = np.flatnonzero(np.isfinite(association_scores[row]))
            ranked = sorted(ranked, key=lambda col: -association_scores[row, col])[:2]
            top = [{"roi": candidate_boxes[col], "score": float(scores[row, col])} for col in ranked]
            if row not in accepted:
                track.lost_streak += 1
                if update_memory:
                    track.strong_streak = 0
                    track.pending = None
                if row in rough:
                    region, score, matched_view = rough[row]
                    records.append(self.record(
                        frame, grid, track, None, score, matched_view, "frozen_no_mask", "coarse",
                        coarse_roi=grid.roi(region), top2=top, reason="unverified_segmentation",
                    ))
                    continue
                column = int(ranked[0]) if ranked else None
                if not top:
                    reason = "no_evidence"
                elif self.config.lcc_identity_guard and self.config.lcc:
                    reason = "identity_guard_or_conflict"
                elif self.config.lcc:
                    value = lcc_p[row, column] if column is not None else np.nan
                    reason = ("no_evidence" if column is None or not np.isfinite(value)
                              else ("not_significant" if value > self.config.lcc_alpha
                                    else "ambiguous_or_conflict"))
                elif self.config.cfar:
                    contrast = cfar_values[row, int(ranked[0])]
                    reason = ("below_contrast" if not np.isfinite(contrast) or contrast < self.config.cfar_k
                              else "ambiguous_or_conflict")
                else:
                    reason = ("below_floor" if top[0]["score"] < self.config.floor
                              else "ambiguous_or_conflict")
                view_id, strength, count, budget, components = (None, None, None, None, {})
                if ranked:
                    evidence_item = evidence.get((row, int(ranked[0])))
                    if evidence_item is not None:
                        view_id, strength, count, budget, components = evidence_item
                gap = top[0]["score"] - top[1]["score"] if len(top) > 1 else None
                gate_value = (float(gate_scores[row, column])
                              if gate_scores is not None and column is not None
                              and np.isfinite(gate_scores[row, column]) else None)
                records.append(self.record(
                    frame, grid, track, None, top[0]["score"] if top else None,
                    view_id, "frozen_lost", "lost", top2=top, reason=reason,
                    local_strength=strength, local_matches=count, local_budget=budget,
                    top2_gap=gap, gate_p=gate_value,
                    cfar_z=(float(cfar_values[row, column])
                            if column is not None and np.isfinite(cfar_values[row, column]) else None),
                    cfar_background=(float(cfar_medians[row, column])
                                     if column is not None and np.isfinite(cfar_medians[row, column]) else None),
                    cfar_spread=(float(cfar_spreads[row, column])
                                 if column is not None and np.isfinite(cfar_spreads[row, column]) else None),
                    **lcc_fields(row, column), **components))
                continue
            col = accepted[row]
            track.lost_streak = 0
            score, margin = float(scores[row, col]), float(margins[row, col])
            gate_value = (float(gate_scores[row, col])
                          if gate_scores is not None and np.isfinite(gate_scores[row, col]) else None)
            view_id, strength, count, budget, components = evidence[row, col]
            candidate = candidates[col]
            effective_pooled, patch_quality, reliable_patches, _ = self.candidate_patch_evidence(
                track, candidate, candidate.appearance)
            if self.config.lcc and not self.config.lcc_margin:
                rival_id = max((match[0] for index, rival in enumerate(tracks) if index != row
                                if (match := self.appearance_score(
                                    rival, candidate.appearance, frame.timestamp,
                                    candidate_obj=candidate)) is not None),
                               default=-np.inf)
                rival_region = association_scores[row, distinct[col]].max(initial=-np.inf)
                margin = score - max(rival_id, rival_region)
            if self.trace_enabled:
                self.sampled_patches[track.instance_id] = candidate.appearance.positions
            write = "frozen_execution"
            if update_memory:
                value = lcc_p[row, col]
                if self.config.lcc and (not np.isfinite(value)
                                        or value > self.config.lcc_write_alpha):
                    write = "frozen_lcc"
                else:
                    write = self.update(track, candidate.appearance, score, margin, count, budget,
                                       quality=patch_quality, pooled=effective_pooled)
                bank_write = self.write_bank(
                    track, candidate.appearance,
                    candidate.pixel_mask if candidate.pixel_mask is not None
                    else grid.mask(candidate.mask),
                    depth_median(frame.depth,
                                 candidate.pixel_mask if candidate.pixel_mask is not None
                                 else grid.mask(candidate.mask), frame.far_m),
                    lcc_p[row, col])
            else:
                bank_write = "frozen_execution"
            masks[track.instance_id] = candidate.mask
            pixel_masks[track.instance_id] = (candidate.pixel_mask if candidate.pixel_mask is not None
                                             else grid.mask(candidate.mask))
            gap = top[0]["score"] - top[1]["score"] if len(top) > 1 else None
            records.append(self.record(frame, grid, track, candidate.mask, score, view_id, write,
                                       "tracked", pixel_mask=candidate.pixel_mask,
                                       bank_write=bank_write,
                                       top2=top, margin=margin if np.isfinite(margin) else None,
                                       top2_gap=gap,
                                       cfar_z=(float(cfar_values[row, col])
                                               if np.isfinite(cfar_values[row, col]) else None),
                                       cfar_background=(float(cfar_medians[row, col])
                                                        if np.isfinite(cfar_medians[row, col]) else None),
                                       cfar_spread=(float(cfar_spreads[row, col])
                                                    if np.isfinite(cfar_spreads[row, col]) else None),
                                       gate_p=gate_value,
                                       local_strength=strength, local_matches=count, local_budget=budget,
                                       region_kind="instance_mask" if candidate.pixel_mask is not None else "dino_response",
                                       **lcc_fields(row, col), **components))
        if self.diagnostics:
            self.last_candidates = candidates
            self.last_features = features
            self.last_candidate_info = []
            for col, candidate in enumerate(candidates):
                entry = {"area": int(np.count_nonzero(candidate.mask)), "tracks": []}
                for row, track in enumerate(tracks):
                    item = evidence.get((row, col))
                    if item is None:
                        entry["tracks"].append({"id": track.instance_id, "score": None})
                        continue
                    view_id, strength, count, budget, components = item
                    entry["tracks"].append({
                        "id": track.instance_id, "score": float(scores[row, col]),
                        "view": view_id, "local_matches": count, "local_strength": strength,
                        "area_ratio": components.get("area_ratio"), "raw": components.get("raw"),
                        "p_lcc": (float(lcc_p[row, col])
                                  if self.config.lcc and np.isfinite(lcc_p[row, col]) else None),
                    })
                self.last_candidate_info.append(entry)
        return records, candidate_boxes, masks, pixel_masks

    def rough_locations(self, tracks, accepted, global_regions, candidates, tokens, frame):
        missing = {track.instance_id: row for row, track in enumerate(tracks) if row not in accepted}
        pool = {row: [] for row in missing.values()}
        for region, instance_id in global_regions:
            row = missing.get(instance_id)
            if row is None or any(overlap(region, candidate.mask) >= 0.20 for candidate in candidates):
                continue
            if any(np.count_nonzero(region & candidates[col].mask) >= 0.25 * region.sum()
                   for col in accepted.values()):
                continue
            view = describe(region, tokens, frame.frame_id, frame.timestamp, self.config.patch_budget)
            match = self.appearance_score(tracks[row], view, frame.timestamp, local=True)
            if match is None or match[0] < self.config.write_floor or match[3] < min(3, match[4]):
                continue
            rivals = [other for index, track in enumerate(tracks) if index != row
                      if (other := self.appearance_score(track, view, frame.timestamp, local=True)) is not None]
            if rivals and match[0] - max(other[0] for other in rivals) < self.config.write_margin:
                continue
            pool[row].append((region, match[0], match[1]))
        sketches = {}
        claimed = []
        rows = sorted(pool, key=lambda row: max((item[1] for item in pool[row]), default=-1), reverse=True)
        for row in rows:
            if not pool[row]:
                continue
            best = max(pool[row], key=lambda item: item[1])
            alternate = max((score for region, score, _ in pool[row] if overlap(region, best[0]) < 0.30), default=-1)
            if best[1] - alternate < self.config.write_margin or any(overlap(best[0], region) >= 0.30 for region in claimed):
                continue
            sketches[row] = best
            claimed.append(best[0])
        return sketches
