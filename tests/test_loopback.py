"""Exercise the unmodified HTTPS client with a local scripted provider, not a VLM."""

import base64
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import ssl
import subprocess
import sys
from threading import Thread

import numpy as np
from PIL import Image
import pytest

from vlm_tracking.cli import execute
from vlm_tracking.example import FixtureEncoder, SyntheticFrames, observations
from vlm_tracking.grounding import ground
from vlm_tracking.provider import OpenAICompatibleVLM, ProviderError


KEY = "dummy-local-loopback-key"
MODEL = "scripted-loopback-fixture"
QUERY = "跟踪红色物体"
SELECTED = {"status": "selected", "candidate_ids": [1], "region": 1,
            "evidence": "scripted fixture response", "conflicts": []}
CLARIFY = {"status": "clarify", "candidate_ids": [1, 2],
           "question": "你指哪个物体？", "conflicts": []}
NOT_FOUND = {"status": "not_found", "candidate_ids": [], "conflicts": []}


@pytest.fixture(scope="module")
def tls_files(tmp_path_factory):
    executable = shutil.which("openssl")
    if executable is None:
        pytest.skip("OpenSSL CLI is required to generate an ephemeral test CA")
    directory = tmp_path_factory.mktemp("loopback-tls")
    ca_key, ca_cert = directory / "ca.key", directory / "ca.crt"
    key, csr, cert = (directory / name for name in ("server.key", "server.csr", "server.crt"))
    extensions = directory / "server.ext"
    extensions.write_text(
        "basicConstraints=critical,CA:FALSE\n"
        "keyUsage=critical,digitalSignature,keyEncipherment\n"
        "extendedKeyUsage=serverAuth\nsubjectAltName=IP:127.0.0.1\n",
        encoding="ascii",
    )

    def openssl(*args):
        subprocess.run([executable, *map(str, args)], check=True, capture_output=True,
                       timeout=20)

    openssl(
        "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-sha256", "-days", 1,
        "-subj", "/CN=VLM-Tracking ephemeral loopback CA",
        "-addext", "basicConstraints=critical,CA:TRUE,pathlen:0",
        "-addext", "keyUsage=critical,keyCertSign,cRLSign",
        "-keyout", ca_key, "-out", ca_cert,
    )
    openssl(
        "req", "-new", "-newkey", "rsa:2048", "-nodes", "-sha256",
        "-subj", "/CN=127.0.0.1", "-keyout", key, "-out", csr,
    )
    openssl(
        "x509", "-req", "-sha256", "-days", 1, "-in", csr,
        "-CA", ca_cert, "-CAkey", ca_key, "-CAcreateserial",
        "-extfile", extensions, "-out", cert,
    )
    empty_cert_dir = directory / "no-system-trust-dir"
    empty_cert_dir.mkdir()
    return ca_cert, cert, key, empty_cert_dir


@pytest.fixture
def trust_local_only(monkeypatch, tls_files):
    ca_cert, _, _, empty_cert_dir = tls_files
    values = {
        "SSL_CERT_FILE": str(ca_cert),
        "SSL_CERT_DIR": str(empty_cert_dir),
        "NO_PROXY": "127.0.0.1,localhost",
        "no_proxy": "127.0.0.1,localhost",
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    return values


@contextmanager
def loopback(tls_files, *, status=200, body=b"", headers=()):
    """Serve one fixed response per received request, recording metadata in memory."""
    _, cert, key, _ = tls_files
    requests = []
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)

    class Handler(BaseHTTPRequestHandler):
        def _reply(self):
            size = int(self.headers.get("Content-Length", "0"))
            request_body = self.rfile.read(size) if 0 <= size <= 1_000_000 else b""
            requests.append((self.command, self.path, dict(self.headers.items()), request_body))
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            for name, value in headers:
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        do_POST = _reply
        do_GET = _reply

        def log_message(self, *_):
            # No ISO timestamp, credential, image, or prompt is logged.
            return

    class Server(ThreadingHTTPServer):
        daemon_threads = True

        def get_request(self):
            sock, address = super().get_request()
            sock.settimeout(5)
            try:
                return context.wrap_socket(sock, server_side=True), address
            except Exception:
                sock.close()
                raise

    with Server(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.03}, daemon=True)
        worker.start()
        try:
            yield f"https://127.0.0.1:{server.server_port}", requests
        finally:
            server.shutdown()
            worker.join(timeout=5)


def response(selection):
    return json.dumps(
        {"choices": [{"message": {"content": json.dumps(selection, ensure_ascii=False)}}]},
        ensure_ascii=False,
    ).encode("utf-8")


def provider(origin):
    return OpenAICompatibleVLM(base_url=origin + "/v1", model=MODEL, key=KEY, timeout=5)


def assert_request(requests, *, query=QUERY, clarifications=()):
    assert len(requests) == 1
    method, path, headers, body = requests[0]
    assert method == "POST"
    assert path == "/v1/chat/completions"
    assert headers["Authorization"] == f"Bearer {KEY}"
    assert headers["Content-Type"] == "application/json"
    assert KEY.encode() not in body
    payload = json.loads(body)
    assert payload["model"] == MODEL
    (message,) = payload["messages"]
    assert message["role"] == "user"
    image, text = message["content"]
    assert image["type"] == "image_url"
    assert text["type"] == "text"
    assert json.loads(text["text"].rsplit("User input: ", 1)[1]) == {
        "description": query, "clarifications": list(clarifications),
    }
    data_url = image["image_url"]["url"]
    prefix, content = data_url.split(",", 1)
    assert prefix == "data:image/jpeg;base64"
    with Image.open(BytesIO(base64.b64decode(content, validate=True))) as sheet:
        assert sheet.format == "JPEG"
        sheet.load()
        assert sheet.mode == "RGB"
        # The synthetic RGB is 256x192; the two crop tiles enlarge the sheet.
        assert sheet.width > 256 and sheet.height > 192


def test_selected_sends_one_request_then_tracks_locally(tls_files, trust_local_only):
    source = SyntheticFrames()
    rows = []
    with loopback(tls_files, body=response(SELECTED)) as (origin, requests):
        execute(source, FixtureEncoder(), emit=rows.append, query=QUERY,
                request=provider(origin), encoder_name="fixture_encoder")
        assert_request(requests)
    assert rows[0]["initialization"] == "loopback_grounding"
    assert rows[1]["type"] == "grounding"
    assert rows[1]["status"] == "selected" and rows[1]["requests"] == 1
    frames = [row for row in rows if row["type"] == "frame"]
    assert len(frames) == 8 and rows[-1]["frames_processed"] == 8
    assert frames[0]["target"]["roi_xyxy"] == [32, 58, 96, 114]
    assert {row["target"]["track_id"] for row in frames} == {1}


@pytest.mark.parametrize("selection", [CLARIFY, NOT_FOUND], ids=["clarify", "not_found"])
def test_valid_abstention_does_not_initialize(tls_files, trust_local_only, selection):
    def never_encode(_):
        pytest.fail("An abstention must not initialize the local tracker")

    rows = []
    replies = ("桌子左边那个",)
    with loopback(tls_files, body=response(selection)) as (origin, requests):
        execute(SyntheticFrames(), never_encode, emit=rows.append, query=QUERY,
                request=provider(origin), clarifications=replies)
        assert_request(requests, clarifications=replies)
    assert [row["type"] for row in rows] == ["run", "grounding"]
    assert rows[-1]["status"] == selection["status"]
    assert rows[-1]["region"] is None
    assert rows[-1]["question"] == selection.get("question")


def test_out_of_range_region_rejected(tls_files, trust_local_only):
    selection = {**SELECTED, "region": 999, "candidate_ids": [999]}
    with loopback(tls_files, body=response(selection)) as (origin, requests):
        with pytest.raises(ValueError, match="candidate IDs must be existing integers"):
            ground(next(iter(SyntheticFrames())), QUERY, provider(origin))
        assert_request(requests)


@pytest.mark.parametrize("status,body,error", [
    (401, b"the API server could not authenticate dummy-local-loopback-key", "HTTP 401"),
    (200, b"not readable JSON: dummy-local-loopback-key", "did not return valid JSON"),
    (200, json.dumps({"choices": [{"message": {"content": "not a selection"}}]}).encode(),
     "did not return a JSON selection"),
], ids=["http-status", "malformed-envelope", "malformed-selection"])
def test_wire_errors_are_sanitized(tls_files, trust_local_only, status, body, error):
    with loopback(tls_files, status=status, body=body) as (origin, requests):
        with pytest.raises(ProviderError, match=error) as exc:
            ground(next(iter(SyntheticFrames())), QUERY, provider(origin))
        assert KEY not in str(exc.value)
        assert_request(requests)


def test_redirect_is_not_followed_to_other_loopback_origin(tls_files, trust_local_only):
    with loopback(tls_files, body=b"{}") as (other_origin, other_requests):
        with loopback(tls_files, status=302, body=b"{}", headers=(
            ("Location", other_origin + "/must-not-follow"),
        )) as (origin, requests):
            with pytest.raises(ProviderError, match="HTTP 302"):
                ground(next(iter(SyntheticFrames())), QUERY, provider(origin))
            assert_request(requests)
            assert not other_requests


def test_untrusted_certificate_fails_before_http(tls_files, trust_local_only, monkeypatch):
    monkeypatch.delenv("SSL_CERT_FILE")
    with loopback(tls_files, body=response(SELECTED)) as (origin, requests):
        with pytest.raises(ProviderError, match="Could not complete"):
            ground(next(iter(SyntheticFrames())), QUERY, provider(origin))
        assert not requests


@pytest.mark.parametrize("returns", [True, False], ids=["reacquires", "never_returns"])
def test_production_cli_with_official_local_weights(tls_files, trust_local_only, tmp_path, returns):
    weights = os.environ.get("VLM_TRACKING_WEIGHTS")
    if not weights:
        pytest.skip("Set VLM_TRACKING_WEIGHTS to the official local checkpoint to run this test")
    observations_path = tmp_path / "observations.npz"
    data, _ = observations()
    if not returns:
        # Keep the distractor present, but never show the selected object again.
        for field in ("rgb", "depth"):
            data[field][4:] = data[field][3]
    np.savez_compressed(observations_path, **data)
    # Deliberately do not inherit environment credentials or proxy endpoints.
    env = {
        **trust_local_only, "PATH": os.defpath, "PYTHONUTF8": "1",
        "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2",
        "VLM_TRACKING_MODEL": MODEL, "VLM_TRACKING_API_KEY": KEY,
    }
    args = [sys.executable, "-m", "vlm_tracking", "replay", str(observations_path),
            "--weights", str(Path(weights).resolve()), "--query", QUERY,
            "--allow-cloud-frame", "--device", "cpu"]
    with loopback(tls_files, body=response(SELECTED)) as (origin, requests):
        result = subprocess.run(args, env={**env, "VLM_TRACKING_BASE_URL": origin + "/v1"},
                                cwd=tmp_path, capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stderr
        assert_request(requests)
    assert KEY not in result.stdout and KEY not in result.stderr
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    assert rows[0]["encoder"] == "dinov2_vits14"
    assert rows[0]["compute"]["device"] == "cpu"
    assert rows[0]["initialization"] == "loopback_grounding"
    assert rows[1]["type"] == "grounding" and rows[1]["status"] == "selected"
    frames = [row for row in rows if row["type"] == "frame"]
    assert len(frames) == 8 and rows[-1]["frames_processed"] == 8
    assert frames[0]["target"]["roi_xyxy"] == [32, 58, 96, 114]
    assert {row["target"]["track_id"] for row in frames} == {1}
    for frame in frames[2:(5 if returns else 8)]:
        assert frame["target"]["state"] == "lost"
        assert frame["target"]["point_camera_m"] is None
        assert frame["target"]["roi_xyxy"] is None
    if returns:
        assert frames[5]["target"]["event"] == "reacquired"
        assert frames[5]["target"]["roi_xyxy"] == [80, 58, 144, 114]
        assert frames[5]["target"]["point_camera_m"][2] == pytest.approx(0.63)
    else:
        assert not any(frame["target"]["event"] == "reacquired" for frame in frames)
