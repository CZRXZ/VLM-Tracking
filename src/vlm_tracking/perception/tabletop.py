"""Camera-frame support plane and connected RGB-D regions."""

import cv2
import numpy as np


def backproject(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    h, w = depth.shape
    yy, xx = np.mgrid[0:h, 0:w]
    z = depth
    return np.stack([(xx - K[0, 2]) / K[0, 0] * z,
                     (yy - K[1, 2]) / K[1, 1] * z, z], axis=-1)


def camera_plane(depth, intrinsics, exclude=None):
    """Estimate the dominant support plane from current optical depths."""
    factor = 8
    points = backproject(depth, intrinsics)[::factor, ::factor].reshape(-1, 3)
    good = np.isfinite(points).all(axis=1) & (points[:, 2] > 0.12) & (points[:, 2] < 1.4)
    if exclude is not None:
        good &= ~exclude[::factor, ::factor].ravel()
    points = points[good].astype(np.float32)
    if len(points) < 80:
        return None
    rng = np.random.default_rng(7)
    triplets = points[rng.integers(len(points), size=(192, 3))]
    normals = np.cross(triplets[:, 1] - triplets[:, 0], triplets[:, 2] - triplets[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    normals = normals / np.maximum(lengths[:, None], 1e-8)
    normals *= np.where(normals[:, 2:3] > 0, -1, 1)
    offset = -np.einsum("ij,ij->i", triplets[:, 0], normals)
    inliers = np.abs(points @ normals.T + offset) < 0.004
    support = inliers.sum(axis=0)
    support[(lengths < 1e-7) | (normals[:, 2] > -0.30)] = 0
    best = int(support.argmax())
    if support[best] < max(70, len(points) * 0.18):
        return None
    return normals[best], float(-np.median(points[inliers[:, best]] @ normals[best]))


def segment_camera(depth, intrinsics, exclude=None, *, depth_gap=0.010, rgb=None, color_gap=None):
    """Tabletop instances from aligned optical depth, with optional RGB boundary evidence."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    support = camera_plane(depth, intrinsics, exclude)
    if support is None:
        return []
    normal, offset = support
    height, width = depth.shape
    unit_x = (np.arange(width, dtype=np.float32) - intrinsics[0, 2]) / intrinsics[0, 0]
    unit_y = (np.arange(height, dtype=np.float32) - intrinsics[1, 2]) / intrinsics[1, 1]
    plane_height = depth * (normal[0] * unit_x[None, :] + normal[1] * unit_y[:, None] + normal[2]) + offset
    valid = np.isfinite(depth) & (depth > 0.08) & (depth < 1.4)
    foreground = valid & (plane_height > 0.005) & (plane_height < 0.30)
    pixel_ids = np.full(depth.shape, -1, dtype=np.int32)
    pixel_ids[foreground] = np.arange(np.count_nonzero(foreground))
    labels = pixel_ids[foreground]
    if not labels.size:
        return []
    colors = None
    if color_gap is not None:
        if rgb is None or rgb.shape != (*depth.shape, 3) or color_gap <= 0:
            raise ValueError("Color boundaries require aligned RGB and a positive Lab threshold")
        # Suppress small texture variations while preserving strong boundaries.
        smoothed = cv2.bilateralFilter(rgb, 5, 22, 3)
        colors = cv2.cvtColor(smoothed.astype(np.float32) / 255., cv2.COLOR_RGB2Lab)
    edges = []
    for source, target in (
        ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
        ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
        ((slice(None, -1), slice(None, -1)), (slice(1, None), slice(1, None))),
        ((slice(1, None), slice(None, -1)), (slice(None, -1), slice(1, None))),
    ):
        left, right = pixel_ids[source], pixel_ids[target]
        linked = (left >= 0) & (right >= 0) & (np.abs(depth[source] - depth[target]) < depth_gap)
        if colors is not None:
            difference = colors[source] - colors[target]
            linked &= np.einsum("ijk,ijk->ij", difference, difference) < color_gap ** 2
        edges.append((left[linked], right[linked]))
    first = np.concatenate([edge[0] for edge in edges])
    second = np.concatenate([edge[1] for edge in edges])
    graph = coo_matrix((np.ones(first.size, dtype=np.uint8), (first, second)),
                       shape=(labels.size, labels.size)).tocsr()
    _, memberships = connected_components(graph, directed=False)
    sizes = np.bincount(memberships)
    label_image = pixel_ids
    label_image[foreground] = memberships
    kernel = np.ones((3, 3), dtype=np.uint8)
    used = np.zeros(depth.shape, dtype=bool)
    masks = []
    for index in np.argsort(-sizes)[:16]:
        if sizes[index] < max(100, depth.size * 0.0005):
            break
        mask = label_image == index
        closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
        closed &= (mask | (label_image < 0)) & ~used
        used |= closed
        masks.append(closed)
    return masks
