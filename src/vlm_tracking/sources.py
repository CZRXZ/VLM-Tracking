"""Observations are RGB, aligned optical depth in metres and color intrinsics."""
from dataclasses import replace
from pathlib import Path
from threading import Condition, Event, Thread
import time

import numpy as np

from .perception.tracker import Frame


def validate_intrinsics(frame_k):
    matrix = np.asarray(frame_k, dtype=np.float32)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or matrix[0, 0] <= 0 or matrix[1, 1] <= 0
            or not np.allclose(matrix[[0, 1], [1, 0]], 0)
            or not np.allclose(matrix[2], [0, 0, 1])):
        raise ValueError("Expected pinhole intrinsics [[fx,0,cx],[0,fy,cy],[0,0,1]]")
    return matrix


class Replay:
    """Small allow-pickle=False NPZ format; there is no truth input."""
    mode = "offline_replay"

    def __init__(self, path):
        loaded = np.load(path, allow_pickle=False)
        if not isinstance(loaded, np.lib.npyio.NpzFile):
            raise ValueError("Replay observations must be an NPZ")
        with loaded as data:
            required = {"rgb", "depth", "time", "intrinsics", "far"}
            if not required.issubset(data.files):
                raise ValueError(f"Replay NPZ is missing: {', '.join(sorted(required - set(data.files)))}")
            self.rgb = data["rgb"]
            self.depth = data["depth"]
            self.times = np.asarray(data["time"], dtype=np.float64)
            self.intrinsics = validate_intrinsics(data["intrinsics"])
            raw_far = data["far"]
            if raw_far.size != 1:
                raise ValueError("far must be one optical depth limit in metres")
            self.far = float(raw_far.item())
        if (self.rgb.ndim != 4 or self.rgb.shape[-1] != 3 or self.rgb.dtype != np.uint8
                or min(self.rgb.shape[:3]) < 1):
            raise ValueError("Expected nonempty [T,H,W,3] uint8 RGB")
        if self.depth.shape != self.rgb.shape[:3] or self.depth.dtype.kind != "f":
            raise ValueError("Expected aligned [T,H,W] floating-point optical depth in metres")
        if (self.times.shape != (len(self.rgb),) or not np.isfinite(self.times).all()
                or (np.diff(self.times) <= 0).any()):
            raise ValueError("Expected finite, strictly increasing [T] timestamps in seconds")
        if not np.isfinite(self.far) or self.far <= 0.08:
            raise ValueError("Expected a finite optical far limit in metres")

    def __iter__(self):
        for i, timestamp in enumerate(self.times):
            yield Frame(i, float(timestamp), self.rgb[i], self.depth[i], self.far,
                        time.perf_counter(), self.intrinsics)

    def stats(self):
        return {"source_frames": len(self.times), "queue_dropped": 0,
                "sensor_sequence_gaps": None}


def read_initial_mask(path, shape):
    loaded = np.load(Path(path), allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        with loaded as data:
            if "mask" not in data.files:
                raise ValueError("Initial NPZ must have a binary 'mask' array")
            mask = data["mask"]
    else:
        mask = loaded
    if (mask.shape != shape or mask.dtype.kind not in "bui"
            or not np.isin(mask, [0, 1]).all() or not np.any(mask)):
        raise ValueError("Initial mask must be nonempty binary data aligned to the first RGB frame")
    return mask.astype(bool)


class LatestFrame:
    """One queued frame. A new frame replaces an unconsumed frame."""

    def __init__(self):
        self._lock = Condition()
        self._pending = None
        self._closed = False
        self._dropped = 0

    @property
    def dropped(self):
        with self._lock:
            return self._dropped

    def put(self, frame):
        with self._lock:
            if self._closed:
                return
            self._dropped += self._pending is not None
            self._pending = frame
            self._lock.notify()

    def get(self):
        with self._lock:
            self._lock.wait_for(lambda: self._closed or self._pending is not None)
            frame, self._pending = self._pending, None
            return frame

    def close(self):
        with self._lock:
            self._closed = True
            self._lock.notify_all()


class PacedReplay:
    """Dispatch replay timestamps on a host clock using the live one-slot queue."""

    mode = "paced_replay"

    def __init__(self, replay, multiplier):
        self._replay = replay
        self._multiplier = multiplier
        self._stop = Event()
        self.queue = LatestFrame()
        self._count = 0
        self._stats_lock = Condition()
        self._thread = None
        self.info = {"pace_multiplier": multiplier}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.queue.close()

    def _dispatch(self, observations, start, first_stamp):
        try:
            for frame in observations:
                deadline = start + (frame.timestamp - first_stamp) / self._multiplier
                if self._stop.wait(max(0.0, deadline - time.perf_counter())):
                    break
                fresh = replace(frame, acquired=time.perf_counter())
                with self._stats_lock:
                    self.queue.put(fresh)
                    self._count += 1
        finally:
            self.queue.close()

    def __iter__(self):
        if self._thread is not None:
            raise RuntimeError("Paced replay has one consumer and can only be run once")
        observations = iter(self._replay)
        first = next(observations)
        start = time.perf_counter()
        self._count = 1
        self._thread = Thread(
            target=self._dispatch, args=(observations, start, first.timestamp),
            name="paced-rgbd-replay", daemon=True,
        )
        self._thread.start()
        # Frame zero bypasses the replaceable slot, so a supplied mask always
        # initializes the observation it belongs to at any playback rate.
        yield replace(first, acquired=start)
        while (frame := self.queue.get()) is not None:
            yield frame

    def stats(self):
        with self._stats_lock:
            return {"source_frames": self._count, "queue_dropped": self.queue.dropped,
                    "sensor_sequence_gaps": None}


class RealSense:
    """Experimental aligned USB RGB-D source; no robot, ROS, or cloud code."""
    mode = "live_realsense"

    def __init__(self, width, height, fps):
        try:
            import pyrealsense2 as rs
        except ImportError:
            raise RuntimeError("Install the 'realsense' extra to use a RealSense camera") from None
        self.rs = rs
        self.pipe = rs.pipeline()
        self.config = rs.config()
        self.config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        self.config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        self.align = rs.align(rs.stream.color)
        self.queue = LatestFrame()
        self._stop = Event()
        self._error = None
        self._count = 0
        self._sensor_gaps = 0
        self._last_sensor_id = None
        self._stats_lock = Condition()
        self.info = {"requested_width": width, "requested_height": height, "requested_fps": fps}

    def __enter__(self):
        profile = self.pipe.start(self.config)
        try:
            device = profile.get_device()
            self._scale = device.first_depth_sensor().get_depth_scale()
            video = profile.get_stream(self.rs.stream.color).as_video_stream_profile()
            self.info.update({"camera_name": device.get_info(self.rs.camera_info.name),
                              "color_width": video.width(), "color_height": video.height(),
                              "color_fps": video.fps()})
            self._thread = Thread(target=self._acquire, name="rgbd-source", daemon=True)
            self._thread.start()
        except BaseException:
            self.pipe.stop()
            raise
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join(timeout=2)
        self.pipe.stop()
        self._thread.join(timeout=1)
        self.queue.close()

    def _acquire(self):
        try:
            while not self._stop.is_set():
                frames = self.pipe.wait_for_frames(1000)
                acquired = time.perf_counter()
                aligned = self.align.process(frames)
                color = aligned.get_color_frame()
                depth = aligned.get_depth_frame()
                if not color or not depth:
                    continue
                optics = color.profile.as_video_stream_profile().get_intrinsics()
                intrinsics = validate_intrinsics(
                    [[optics.fx, 0, optics.ppx], [0, optics.fy, optics.ppy], [0, 0, 1]]
                )
                rgb = np.asarray(color.get_data()).copy()
                depth_m = np.asarray(depth.get_data(), dtype=np.float32) * self._scale
                sensor_id = int(color.get_frame_number())
                previous = self._last_sensor_id
                if previous is not None and sensor_id <= previous:
                    continue
                frame = Frame(self._count, color.get_timestamp() / 1000.0, rgb,
                              depth_m, 1.4, acquired, intrinsics)
                with self._stats_lock:
                    if previous is not None:
                        self._sensor_gaps += sensor_id - previous - 1
                    self._last_sensor_id = sensor_id
                    self._count += 1
                    self.queue.put(frame)
        except Exception as error:
            if not self._stop.is_set():
                self._error = error
        finally:
            self.queue.close()

    def __iter__(self):
        while (frame := self.queue.get()) is not None:
            yield frame
        if self._error is not None:
            raise RuntimeError("RealSense stopped before the stream completed") from self._error

    def stats(self):
        with self._stats_lock:
            return {"source_frames": self._count, "queue_dropped": self.queue.dropped,
                    "sensor_sequence_gaps": self._sensor_gaps}
