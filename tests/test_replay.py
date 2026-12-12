import json
import socket

import numpy as np
import pytest

from vlm_tracking.cli import main
from vlm_tracking.example import observations
from vlm_tracking.pipeline import visible_surface_point
from vlm_tracking.sources import LatestFrame, Replay, read_initial_mask


def test_keyless_smoke_actual_entry_point(monkeypatch, capsys):
    def forbidden(*_args, **_kwargs):
        pytest.fail("Offline smoke attempted network access")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    assert main(["smoke"]) == 0
    rows = [json.loads(row) for row in capsys.readouterr().out.splitlines()]
    assert rows[0] == {
        "type": "run", "source": "synthetic_smoke",
        "encoder": "fixture_encoder", "initialization": "mocked_vlm_transport",
        "identity_policy": "conservative",
    }
    assert rows[1]["status"] == "selected"
    assert rows[1]["requests"] == 1
    targets = [row["target"] for row in rows if row["type"] == "frame"]
    assert [item["state"] for item in targets] == ["tracked"] * 2 + ["lost"] * 3 + ["tracked"] * 3
    assert {item["track_id"] for item in targets} == {1}
    assert targets[0]["roi_xyxy"] == [32, 58, 96, 114]
    assert targets[2]["event"] == "lost"
    for item in targets[2:4]:
        assert item["point_camera_m"] is None and item["roi_xyxy"] is None
        assert item["write_decision"].startswith("frozen")
    assert targets[4]["reason"] == "identity_recovery_pending"
    assert targets[4]["point_camera_m"] is None and targets[4]["roi_xyxy"] is None
    assert targets[4]["write_decision"] == "frozen_recovery"
    assert targets[5]["event"] == "reacquired"
    assert targets[5]["roi_xyxy"] == [80, 58, 144, 114]
    assert abs(targets[5]["point_camera_m"][2] - 0.63) < 1e-5
    assert rows[-1]["frames_processed"] == 8


def test_query_requires_explicit_consent_before_other_work(capsys, monkeypatch):
    monkeypatch.setenv("VLM_TRACKING_API_KEY", "do-not-print-this")
    assert main(["replay", "missing.npz", "--query", "red cup"]) == 2
    result = capsys.readouterr()
    assert "--allow-cloud-frame" in result.err
    assert "do-not-print-this" not in result.err
    assert not result.out


def test_generated_example_and_reader(tmp_path):
    output = tmp_path / "ex"
    assert main(["make-example", str(output)]) == 0
    replay = Replay(output / "observations.npz")
    frames = list(replay)
    assert [frame.frame_id for frame in frames] == list(range(8))
    assert np.isclose(frames[-1].timestamp, 0.7)
    mask = read_initial_mask(output / "initial_mask.npz", frames[0].rgb.shape[:2])
    assert mask.sum() == 64 * 56
    assert Replay.mode == "offline_replay"


@pytest.mark.parametrize("entry,value,match", [
    ("time", np.zeros(8), "increasing"),
    ("depth", np.zeros((8, 192, 256), dtype=np.uint16), "floating-point"),
    ("intrinsics", np.zeros((3, 3)), "pinhole"),
    ("far", np.array([1.4, 1.5]), "far must be one"),
])
def test_invalid_replay_observation_rejected(tmp_path, entry, value, match):
    data, _ = observations()
    data[entry] = value
    target = tmp_path / "bad.npz"
    np.savez_compressed(target, **data)
    with pytest.raises(ValueError, match=match):
        Replay(target)


def test_npy_rejected_as_observations(tmp_path):
    np.save(tmp_path / "not-npz.npy", np.ones(3))
    with pytest.raises(ValueError, match="NPZ"):
        Replay(tmp_path / "not-npz.npy")


def test_mask_rejects_multiple_ids(tmp_path):
    path = tmp_path / "mask.npy"
    np.save(path, np.full((5, 4), 2, dtype=np.uint16))
    with pytest.raises(ValueError, match="binary"):
        read_initial_mask(path, (5, 4))


def test_3d_in_camera_coordinates_and_invalid_depth():
    depth = np.array([[0, 1.0], [1.8, np.nan]], dtype=np.float32)
    mask = np.ones((2, 2), dtype=bool)
    k = np.array([[200, 0, 0], [0, 100, 0], [0, 0, 1]], dtype=np.float32)
    assert visible_surface_point(depth, mask, k, 1.4) == pytest.approx([0.005, 0.0, 1.0])
    assert visible_surface_point(depth, mask, k, 0.9) is None


def test_latest_frame_is_bounded_and_counts_overwrites():
    queue = LatestFrame()
    queue.put(1)
    queue.put(2)
    queue.put(3)
    assert queue.dropped == 2
    assert queue.get() == 3
    queue.close()
    assert queue.get() is None


def test_paced_replay_counts_displaced_frames(tmp_path):
    from vlm_tracking.sources import PacedReplay

    data, _ = observations()
    data["time"] = np.arange(8) / 1000
    path = tmp_path / "frames.npz"
    np.savez_compressed(path, **data)
    with PacedReplay(Replay(path), multiplier=10.0) as source:
        # Slow initialization cannot overwrite the mask's original frame.
        frames = iter(source)
        first = next(frames)
        assert first.frame_id == 0
        source._thread.join(timeout=1)
        frame, = list(frames)
        assert frame.frame_id == 7
        assert source.stats() == {
            "source_frames": 8, "queue_dropped": 6, "sensor_sequence_gaps": None,
        }
        assert source.mode == "paced_replay"
