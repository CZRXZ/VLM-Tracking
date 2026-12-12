"""Command-line entry point for replay, camera perception and keyless smoke."""
import argparse
from contextlib import nullcontext
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

from .example import FixtureEncoder, SyntheticFrames, fixture_provider, observations
from .grounding import ground
from .perception.features import Dino
from .pipeline import TrackingPipeline, render
from .provider import OpenAICompatibleVLM
from .sources import PacedReplay, RealSense, Replay, read_initial_mask


CHECKPOINT_SHA256 = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"


def _write_jsonl(handle, row):
    print(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
          file=handle, flush=True)


def _provider(args):
    if not args.allow_cloud_frame:
        raise ValueError("Language grounding sends the query and initial RGB candidate sheet; "
                         "use --allow-cloud-frame to explicitly opt in")
    values = {key: os.environ.get("VLM_TRACKING_" + key, "").strip()
              for key in ("BASE_URL", "MODEL", "API_KEY")}
    missing = [f"VLM_TRACKING_{key}" for key, value in values.items() if not value]
    if missing:
        raise ValueError("Set " + ", ".join(missing))
    return OpenAICompatibleVLM(
        base_url=values["BASE_URL"], model=values["MODEL"], key=values["API_KEY"],
    )


def _dino(args):
    path = args.weights
    if path is None:
        env = os.environ.get("VLM_TRACKING_WEIGHTS")
        path = Path(env) if env else None
    if path is None:
        raise ValueError("Provide the official DINOv2 checkpoint with --weights or VLM_TRACKING_WEIGHTS")
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("DINOv2 checkpoint SHA-256 does not match the supported official ViT-S/14 checkpoint")
    return Dino(path, device=args.device)


def execute(source, encoder, *, emit, max_frames=None, initial_mask=None, query=None,
            request=None, clarifications=(), overlays=None, encoder_name="dinov2_vits14"):
    stream = iter(source)
    first = next(stream, None)
    if first is None:
        raise RuntimeError("Source produced no frames")
    session = TrackingPipeline(encoder)
    endpoint_kind = getattr(request, "endpoint_kind", None)
    if query is None:
        init_kind = "supplied_mask"
    elif endpoint_kind == "loopback_https":
        init_kind = "loopback_grounding"
    elif source.mode == "synthetic_smoke":
        init_kind = "mocked_vlm_transport"
    else:
        init_kind = "cloud_grounding"
    compute = {}
    if isinstance(encoder, Dino):
        device = encoder.device
        compute = {"compute": {
            "device": device.type,
            "processor": (torch.cuda.get_device_name(device) if device.type == "cuda"
                          else platform.processor() or platform.machine()),
            "torch_version": str(torch.__version__),
            "cuda_runtime_version": torch.version.cuda if device.type == "cuda" else None,
            "checkpoint_sha256": CHECKPOINT_SHA256,
        }}
    emit({
        "type": "run",
        "source": source.mode,
        "encoder": encoder_name,
        "identity_policy": session.policy,
        **({"source_config": source.info} if hasattr(source, "info") else {}),
        **compute,
        "initialization": init_kind,
    })
    if query is not None:
        selection = ground(first, query, request, clarifications)
        emit(selection.row())
        if selection.status != "selected":
            return
        result = session.initialize(first, decision=selection)
    else:
        mask = read_initial_mask(initial_mask, first.rgb.shape[:2])
        result = session.initialize(first, mask=mask)
    if overlays is not None:
        overlays.mkdir(parents=True, exist_ok=False)
    measurements = []
    count = 0

    def publish(observation):
        nonlocal count
        row = observation.row()
        if hasattr(source, "queue"):
            row["queue_dropped_so_far"] = source.queue.dropped
        if overlays is not None:
            render(observation).save(overlays / f"{observation.frame.frame_id:06d}.png")
        emit(row)
        # Keep the cold initialization frame separate from the local steady loop.
        if count:
            measurements.append((observation.processing_ms, observation.frame_age_ms,
                                 observation.identity_ms))
        count += 1

    publish(result)
    remaining = None if max_frames is None else max_frames - 1
    starts = source.stats()
    began = time.perf_counter()
    for frame in islice(stream, remaining):
        publish(session.step(frame))
    elapsed = time.perf_counter() - began
    stats = source.stats()
    measures = np.asarray(measurements)
    report = {}
    if len(measures):
        for i, name in enumerate(("processing_ms", "frame_age_ms", "identity_ms")):
            report[name] = {f"p{p}": float(np.percentile(measures[:, i], p)) for p in (50, 95)}
        report["processing_only_fps"] = float(1000 / measures[:, 0].mean())
    if hasattr(source, "queue"):
        arrivals = stats["source_frames"] - starts["source_frames"]
        report["post_init_elapsed_s"] = elapsed
        report["delivered_fps"] = (count - 1) / elapsed if elapsed > 0 else None
        report["source_arrivals"] = arrivals
        report["source_dispatch_fps"] = arrivals / elapsed if elapsed > 0 else None
        for kind in ("queue_dropped", "sensor_sequence_gaps"):
            report[kind] = stats[kind] - starts[kind] if stats[kind] is not None else None
        report["host_queue_drop_ratio"] = report["queue_dropped"] / arrivals if arrivals else None
    emit({"type": "summary", "frames_processed": count, "metrics_excluding_initial_frame": report, **stats})


def _output_options(parser):
    parser.add_argument("--output", type=Path, help="New JSONL file (default: stdout)")
    parser.add_argument("--overlays", type=Path, help="New directory for local RGB overlays; omitted by default")


def _dino_options(parser):
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--cpu-threads", type=_positive, default=2,
                        help="Torch CPU threads (default: 2)")
    parser.add_argument("--max-frames", type=_positive)
    parser.add_argument("--allow-cloud-frame", action="store_true",
                        help="Send the initial RGB view/candidate sheet and query to the configured VLM")
    parser.add_argument("--clarification", action="append", default=[],
                        help="Optional previous reply to a clarification")
    _output_options(parser)


def _positive(text):
    try:
        result = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a positive integer") from None
    if result < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def _speed(text):
    try:
        result = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a positive playback multiplier") from None
    if not np.isfinite(result) or not 0.01 <= result <= 50:
        raise argparse.ArgumentTypeError("playback multiplier must be within 0.01–50")
    return result


def _parser():
    parser = argparse.ArgumentParser(prog="vlm-tracking", description=__doc__)
    mode = parser.add_subparsers(dest="mode", required=True)
    smoke = mode.add_parser("smoke", help="Keyless synthetic fixture; no weights or network")
    _output_options(smoke)
    sample = mode.add_parser("make-example", help="Write synthetic observations for local DINO replay")
    sample.add_argument("directory", type=Path, help="New output directory")
    replay = mode.add_parser("replay", help="Process RGB-D observations in causal order")
    replay.add_argument("observations", type=Path)
    replay.add_argument("--pace", type=_speed, metavar="MULTIPLIER",
                        help="dispatch at recorded cadence times MULTIPLIER using the live queue")
    init = replay.add_mutually_exclusive_group(required=True)
    init.add_argument("--initial-mask", type=Path)
    init.add_argument("--query")
    _dino_options(replay)
    live = mode.add_parser("live", help="Experimental RealSense camera source")
    live.add_argument("--query", required=True)
    live.add_argument("--width", type=_positive, default=640)
    live.add_argument("--height", type=_positive, default=480)
    live.add_argument("--fps", type=_positive, default=15)
    _dino_options(live)
    live.set_defaults(max_frames=300)
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        if getattr(args, "overlays", None) and args.overlays.exists():
            raise FileExistsError("The overlay directory must not already exist")
        if args.mode == "make-example":
            data, mask = observations()
            args.directory.mkdir(parents=True, exist_ok=False)
            np.savez_compressed(args.directory / "observations.npz", **data)
            np.savez_compressed(args.directory / "initial_mask.npz", mask=mask)
            return 0
        if args.mode == "smoke":
            torch.set_num_threads(2)
            source, encoder = SyntheticFrames(), FixtureEncoder()
            query, request = "track the red object", fixture_provider()
            init, budget, clarifications, encoder_name = None, None, (), "fixture_encoder"
            source_context = nullcontext(source)
        else:
            query = args.query
            if query is None and (args.allow_cloud_frame or args.clarification):
                raise ValueError("Cloud opt-in and clarifications require a language query")
            request = _provider(args) if query is not None else None
            torch.set_num_threads(args.cpu_threads)
            encoder = _dino(args)
            clarifications = args.clarification
            budget, encoder_name = args.max_frames, "dinov2_vits14"
            if args.mode == "replay":
                replay = Replay(args.observations)
                source_context = PacedReplay(replay, args.pace) if args.pace else nullcontext(replay)
                init = args.initial_mask
            else:
                source_context = RealSense(args.width, args.height, args.fps)
                init = None
        output = args.output.open("x", encoding="utf-8") if args.output else nullcontext(sys.stdout)
        with output as handle, source_context as source:
            execute(source, encoder, emit=lambda row: _write_jsonl(handle, row),
                    max_frames=budget, initial_mask=init, query=query, request=request,
                    clarifications=clarifications, overlays=args.overlays, encoder_name=encoder_name)
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        print(f"vlm-tracking: {error}", file=sys.stderr)
        return 2
