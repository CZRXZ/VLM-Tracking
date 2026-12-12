"""Score only the generated example JSONL, independently from inference."""
import argparse
import json


def iou(a, b):
    overlap_width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    overlap_height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = overlap_width * overlap_height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / max(union, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay_jsonl", type=argparse.FileType("r", encoding="utf-8"))
    args = parser.parse_args()
    with args.replay_jsonl as f:
        records = [json.loads(line) for line in f if line.strip()]
    observations = [r for r in records if r["type"] == "frame"]
    lefts = (32, 38, None, None, 74, 80, 86, 92)
    if [r["frame_id"] for r in observations] != list(range(len(lefts))):
        print("FAIL: expected all eight generated example frames")
        return 1
    problems = []
    policy = next((r.get("identity_policy") for r in records if r["type"] == "run"), None)
    recovery_frame = 5 if policy == "conservative" else 4
    for row, left in zip(observations, lefts):
        target = row["target"]
        prefix = f"frame {row['frame_id']}"
        if target["track_id"] != observations[0]["target"]["track_id"]:
            problems.append(f"{prefix}: track ID changed")
        if left is None:
            if target["state"] != "lost" or target["roi_xyxy"] or target["point_camera_m"]:
                problems.append(f"{prefix}: false confirmation while target was absent")
        elif row["frame_id"] == 4 and recovery_frame == 5:
            if (target["state"] != "lost" or target["roi_xyxy"] or target["point_camera_m"]
                    or target.get("reason") != "identity_recovery_pending"):
                problems.append(f"{prefix}: expected one coordinate-free provisional recovery observation")
        else:
            expected = [left, 58, left + 64, 114]
            box = target["roi_xyxy"]
            if target["state"] != "tracked" or box is None or iou(box, expected) < 0.8:
                problems.append(f"{prefix}: red instance not confirmed")
    if observations[recovery_frame]["target"]["event"] != "reacquired":
        problems.append(f"frame {recovery_frame}: missing same-track reacquisition transition")
    if problems:
        print("\n".join("FAIL: " + problem for problem in problems))
        return 1
    print("PASS: eight synthetic frames, no false confirmation, same-ID recovery")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
