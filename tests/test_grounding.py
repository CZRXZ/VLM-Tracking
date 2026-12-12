import base64
from dataclasses import replace
from io import BytesIO
import json

from PIL import Image
import pytest

from vlm_tracking.example import FixtureEncoder, SyntheticFrames
from vlm_tracking.grounding import ground
from vlm_tracking.pipeline import TrackingPipeline
from vlm_tracking.provider import OpenAICompatibleVLM, ProviderError


SELECTED = dict(status="selected", region=1, candidate_ids=[1], evidence="red", conflicts=[])


def first():
    return next(iter(SyntheticFrames()))


def run(reply):
    return ground(first(), "track the red object", lambda *_: reply)


def test_provider_is_called_once_with_a_jpeg_sheet():
    requests = []
    frame = first()

    def mock(url, *, key, payload, timeout):
        requests.append((url, key, payload, timeout))
        return {"choices": [{"message": {"content": json.dumps(SELECTED)}}]}

    provider = OpenAICompatibleVLM(
        base_url="https://example.invalid/compatible-mode/v1/",
        model="fixture",
        key="test-only",
        transport=mock,
    )
    decision = ground(frame, "track the red object", provider)
    assert len(requests) == 1 and decision.requests == 1
    url, key, payload, timeout = requests[0]
    assert url == "https://example.invalid/compatible-mode/v1/chat/completions"
    assert key == "test-only" and timeout == 45
    assert "test-only" not in json.dumps(payload)
    image, text = payload["messages"][0]["content"]
    data_url = image["image_url"]["url"]
    assert data_url.startswith("data:image/jpeg;base64,")
    with Image.open(BytesIO(base64.b64decode(data_url.split(",", 1)[1]))) as decoded:
        assert decoded.format == "JPEG"
        assert decoded.height > frame.rgb.shape[0]
    assert "track the red object" in text["text"]
    assert decision.snapshot.frame is frame
    assert decision.status == "selected" and decision.mask.any()
    assert not decision.mask.flags.writeable


@pytest.mark.parametrize("reply,status", [
    ({**SELECTED, "candidate_ids": [1, 2]}, "clarify"),
    ({**SELECTED, "conflicts": ["shape mismatch"]}, "clarify"),
    ({"status": "clarify", "candidate_ids": [1, 2], "question": "Left or right?", "conflicts": []}, "clarify"),
    ({"status": "not_found", "candidate_ids": [], "conflicts": []}, "not_found"),
])
def test_abstention_has_no_mask(reply, status):
    decision = run(reply)
    assert decision.status == status
    assert decision.mask is None and decision.region is None
    assert bool(decision.question) == (status == "clarify")


@pytest.mark.parametrize("reply", [
    {**SELECTED, "region": True},
    {**SELECTED, "candidate_ids": [1, 1]},
    {**SELECTED, "candidate_ids": [0]},
    {**SELECTED, "candidate_ids": [3]},
    {**SELECTED, "status": "invalid"},
    {**SELECTED, "status": "not_found"},
    {"status": "clarify", "candidate_ids": [1, 2], "question": " ", "conflicts": []},
])
def test_invalid_response_aborts_instead_of_guessing(reply):
    with pytest.raises(ValueError, match="Invalid provider response"):
        run(reply)


def test_no_regions_never_calls_provider():
    frame = first()
    frame = replace(frame, depth=frame.depth.copy())
    frame.depth.fill(0.78)

    def forbidden(*_):
        pytest.fail("Provider was called with no candidates")

    assert ground(frame, "track a cup", forbidden).requests == 0


def test_selection_from_a_different_frame_cannot_initialize():
    decision = run(SELECTED)
    session = TrackingPipeline(FixtureEncoder())
    with pytest.raises(ValueError, match="exact initialized frame"):
        session.initialize(replace(decision.snapshot.frame, frame_id=1), decision=decision)


@pytest.mark.parametrize("url", [
    "http://example.invalid/v1", "https://example.invalid", "https://user@foo.invalid/v1",
    "https://foo.invalid/v1?q=1", "https://foo.invalid/v1#fragment",
])
def test_provider_endpoint_requires_explicit_https_without_embedded_credentials(url):
    with pytest.raises(ValueError, match="HTTPS"):
        OpenAICompatibleVLM(base_url=url, model="fixture", key="test-only")


def test_no_raw_service_message_in_error():
    provider = OpenAICompatibleVLM(
        base_url="https://example.invalid/v1",
        model="fixture",
        key="test-only",
        transport=lambda *_args, **_kwargs: {
            "choices": [{"message": {"content": "secret request body"}}],
        },
    )
    with pytest.raises(ProviderError, match="did not return a JSON") as exc:
        provider(Image.new("RGB", (20, 20)), "test")
    assert "secret" not in str(exc.value)


def test_malformed_key_is_rejected_without_logging_its_value():
    key = "private-fixture\ncredential"
    with pytest.raises(ValueError, match="printable ASCII") as error:
        OpenAICompatibleVLM(base_url="https://example.invalid/v1", model="fixture", key=key)
    assert "private-fixture" not in str(error.value)


@pytest.mark.parametrize("content", [
    '{"status":"not_found","status":"selected"}', '{"status":"selected","region":NaN}',
])
def test_provider_rejects_ambiguous_json(content):
    provider = OpenAICompatibleVLM(
        base_url="https://example.invalid/v1",
        model="fixture",
        key="dummy-fixture-only",
        transport=lambda *_args, **_kwargs: {"choices": [{"message": {"content": content}}]},
    )
    with pytest.raises(ProviderError, match="did not return a JSON"):
        provider(Image.new("RGB", (20, 20)), "test")


def test_provider_does_not_return_a_reflected_credential():
    key = "placeholder-fixture-key"
    escaped = r'"\u0070laceholder-fixture-key"'
    content = '{"status":"clarify","question":' + escaped + ',"candidate_ids":[],"conflicts":[]}'
    provider = OpenAICompatibleVLM(
        base_url="https://example.invalid/v1",
        model="fixture",
        key=key,
        transport=lambda *_args, **_kwargs: {"choices": [{"message": {"content": content}}]},
    )
    with pytest.raises(ProviderError, match="reflecting credentials") as error:
        provider(Image.new("RGB", (20, 20)), "test")
    assert key not in str(error.value)


def test_missing_visible_evidence_cannot_initialize_track():
    with pytest.raises(ValueError, match="no visible evidence"):
        run({**SELECTED, "evidence": ""})
