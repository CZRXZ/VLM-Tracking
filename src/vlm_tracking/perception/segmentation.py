"""RGB-D tabletop instance masks from local marked watershed."""

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .tabletop import backproject, segment_camera


NEIGHBORS = (
    ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
    ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
    ((slice(None, -1), slice(None, -1)), (slice(1, None), slice(1, None))),
    ((slice(1, None), slice(None, -1)), (slice(None, -1), slice(1, None))),
)
COLOR_GAP = 16.0
DEPTH_GAP_M = .010
MIN_BOUNDARY_SUPPORT = .30
MIN_SEED_PIXELS = 100


def surface_normals(points, depth):
    valid = np.isfinite(depth) & (depth > 0)
    normals = np.zeros_like(points, dtype=np.float32)
    usable = np.zeros_like(valid)
    if min(valid.shape) < 3:
        return normals, usable
    horizontal = points[1:-1, 2:] - points[1:-1, :-2]
    vertical = points[2:, 1:-1] - points[:-2, 1:-1]
    with np.errstate(invalid="ignore"):
        normal = np.cross(horizontal, vertical)
        length = np.linalg.norm(normal, axis=2)
    good = (valid[1:-1, 1:-1] & valid[1:-1, 2:] & valid[1:-1, :-2]
            & valid[2:, 1:-1] & valid[:-2, 1:-1] & np.isfinite(length) & (length > 1e-8))
    normalized = np.zeros_like(normal)
    normalized[good] = normal[good] / length[good, None]
    normals[1:-1, 1:-1] = normalized
    usable[1:-1, 1:-1] = good
    return normals, usable


def edge_cost(lab, depth, normals, normal_valid, left, right):
    color = np.linalg.norm(lab[left] - lab[right], axis=2) / COLOR_GAP
    dz = np.abs(depth[left] - depth[right])
    geometric = dz / DEPTH_GAP_M
    cosine = np.abs(np.einsum("ijk,ijk->ij", normals[left], normals[right]))
    turn = (1 - np.clip(cosine, 0, 1)) / .25
    # A change of surface orientation supports a cut when color or depth concurs.
    normal_supported = normal_valid[left] & normal_valid[right] & ((color > .45) | (geometric > .55))
    boundary = np.maximum(color, geometric)
    return boundary, boundary + .12 * np.where(normal_supported, np.minimum(turn, 2), 0)


def marked_watershed(size, left, right, weights, markers):
    """Propagate reliable markers through the local RGB-D boundary graph."""
    graph = coo_matrix((1. + .5 * weights ** 2, (left, right)), shape=(size, size)).tocsr()
    _, _, origins = dijkstra(graph, directed=False, indices=np.flatnonzero(markers),
                             min_only=True, return_predecessors=True)
    return np.where(origins >= 0, markers[np.maximum(origins, 0)], 0)


def shape_markers(foreground):
    """Find two interior regions separated by a persistent narrow connection."""
    padded = np.pad(foreground.astype(np.uint8), 1)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1].copy()
    minimum_core = max(25, .018 * foreground.sum())
    runs, current = [], []
    for radius in range(2, min(55, int(.85 * distance.max())) + 1):
        count, labels, stats, _ = cv2.connectedComponentsWithStats((distance >= radius).astype(np.uint8))
        components = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= minimum_core]
        if len(components) == 2:
            current.append((radius, labels, components))
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    if not runs:
        return None, None
    persistent = max(runs, key=len)
    if len(persistent) < 2:
        return None, None
    radius, labels, components = persistent[0]
    markers = np.zeros_like(labels)
    peaks = []
    for index, component in enumerate(components, 1):
        interior = labels == component
        peak = float(distance[interior].max())
        markers[interior & (distance >= max(radius, .62 * peak))] = index
        peaks.append(peak)
    return markers, radius / min(peaks)


def split_region(region, lab, depth, normals, normal_valid):
    """Split one coarse component only if multiple well-supported basins exist."""
    area = int(region.sum())
    if area < 2 * MIN_SEED_PIXELS:
        return [region], {"reason": "small"}
    ys, xs = np.nonzero(region)
    crop = (slice(int(ys.min()), int(ys.max()) + 1), slice(int(xs.min()), int(xs.max()) + 1))
    foreground = region[crop]
    z = depth[crop]
    foreground = foreground & np.isfinite(z) & (z > 0)
    seeds, neck_ratio = shape_markers(foreground)
    if seeds is None:
        return [region], {"reason": "insufficient_cores"}
    n_seeds = 2
    pixel_ids = np.full(foreground.shape, -1, np.int32)
    pixel_ids[foreground] = np.arange(foreground.sum())
    all_left, all_right, weights = [], [], []
    edges = []
    for left, right in NEIGHBORS:
        both = foreground[left] & foreground[right]
        with np.errstate(invalid="ignore"):
            cost, weight = edge_cost(lab[crop], z, normals[crop], normal_valid[crop], left, right)
        cost = np.where(both, cost, 0.)
        edges.append((left, right, cost))
        all_left.append(pixel_ids[left][both])
        all_right.append(pixel_ids[right][both])
        weights.append(weight[both])
    size = int(foreground.sum())
    minimum = max(MIN_SEED_PIXELS, area * .10)
    labels = np.zeros(foreground.shape, dtype=np.int32)
    labels[foreground] = marked_watershed(size, np.concatenate(all_left), np.concatenate(all_right),
                                          np.concatenate(weights), seeds[foreground])
    cut_count, supported_cut_count = 0, 0
    for left, right, cost in edges:
        cut = (labels[left] > 0) & (labels[right] > 0) & (labels[left] != labels[right])
        cut_count += np.count_nonzero(cut)
        supported_cut_count += np.count_nonzero(cut & (cost >= 1))
    fraction = supported_cut_count / max(1, cut_count)
    if fraction < MIN_BOUNDARY_SUPPORT and neck_ratio > .62:
        return [region], {"reason": "weak_separation", "cores": n_seeds,
                          "boundary_support": fraction, "neck_ratio": neck_ratio}
    parts = []
    for index in range(1, n_seeds + 1):
        cut = labels == index
        if cut.sum() < minimum:
            return [region], {"reason": "small_split", "cores": n_seeds}
        part = np.zeros_like(region)
        part[crop] = cut
        parts.append(part)
    return parts, {"reason": "split", "cores": n_seeds,
                   "boundary_support": fraction, "neck_ratio": neck_ratio}


def segment_instances(rgb, depth, intrinsics):
    """Return disjoint boolean instance masks and per-component diagnostics."""
    if depth.ndim != 2 or rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected aligned HxWx3 uint8 RGB and HxW depth in metres")
    if (intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all()
            or min(intrinsics[0, 0], intrinsics[1, 1]) <= 0):
        raise ValueError("Expected a valid 3x3 optical camera matrix")
    coarse = segment_camera(depth, intrinsics)
    if not coarse:
        return [], []
    smooth = cv2.bilateralFilter(rgb, 5, 22, 3)
    lab = cv2.cvtColor(smooth.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    normals, normal_valid = surface_normals(backproject(depth, intrinsics), depth)
    masks, diagnostics = [], []
    for region in coarse:
        parts, report = split_region(region, lab, depth, normals, normal_valid)
        masks.extend(parts)
        diagnostics.append({**report, "input_pixels": int(region.sum()),
                            "output_pixels": [int(part.sum()) for part in parts]})
    return masks, diagnostics
