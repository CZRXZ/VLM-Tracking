"""One BYOK OpenAI-compatible VLM request; no retry or implicit network use."""
import base64
import io
from ipaddress import ip_address
import json
import urllib.error
import urllib.parse
import urllib.request


class ProviderError(RuntimeError):
    """Provider or response failure containing no raw request or response body."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _is_loopback(host):
    host = host.rstrip(".").lower()
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return host == "localhost" or host.endswith(".localhost")


def _parse_json(text):
    def unique_pairs(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError("Duplicate JSON key")
            out[key] = value
        return out

    def no_constant(_):
        raise ValueError("Non-finite JSON value")

    return json.loads(text, object_pairs_hook=unique_pairs, parse_constant=no_constant)


def _https_json(url, *, key, payload, timeout):
    try:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
            method="POST",
        )
        options = [_NoRedirect()]
        if _is_loopback(urllib.parse.urlsplit(url).hostname):
            options.append(urllib.request.ProxyHandler({}))
        opener = urllib.request.build_opener(*options)
        with opener.open(request, timeout=timeout) as response:
            body = response.read(1_000_001)
    except urllib.error.HTTPError as error:
        raise ProviderError(f"VLM service returned HTTP {error.code}") from None
    except (OSError, ValueError, urllib.error.URLError):
        raise ProviderError("Could not complete the VLM service request") from None
    if len(body) > 1_000_000:
        raise ProviderError("VLM response exceeded the size limit")
    try:
        return _parse_json(body)
    except (ValueError, UnicodeError):
        raise ProviderError("VLM service did not return valid JSON") from None


class OpenAICompatibleVLM:
    def __init__(self, *, base_url, model, key, timeout=45, transport=None):
        try:
            url = urllib.parse.urlsplit(base_url)
            _ = url.port
        except (TypeError, ValueError):
            raise ValueError("Use an HTTPS provider base URL ending in /v1") from None
        if (
            url.scheme != "https" or not url.hostname or url.query or url.fragment
            or any(not 33 <= ord(c) <= 126 for c in base_url)
            or url.username is not None or url.password is not None
            or not url.path.rstrip("/").endswith("/v1")
        ):
            raise ValueError("Use an HTTPS provider base URL ending in /v1 with no credentials")
        if not model.strip() or not key.strip():
            raise ValueError("Set VLM_TRACKING_MODEL and VLM_TRACKING_API_KEY")
        if any(not 33 <= ord(c) <= 126 for c in key.strip()):
            # Don't let the HTTP stack raise an exception containing the key.
            raise ValueError("VLM API key must be printable ASCII with no embedded whitespace")
        if not 1 <= timeout <= 120:
            raise ValueError("VLM timeout must be between 1 and 120 seconds")
        self.endpoint_kind = "loopback_https" if _is_loopback(url.hostname) else "configured_https"
        self._endpoint = base_url.rstrip("/") + "/chat/completions"
        self._model = model.strip()
        self._key = key.strip()
        self._timeout = timeout
        self._transport = transport or _https_json

    def __call__(self, image, prompt):
        with io.BytesIO() as raw:
            image.save(raw, format="JPEG", quality=90)
            encoded = base64.b64encode(raw.getvalue()).decode("ascii")
        payload = {
            "model": self._model,
            "max_tokens": 1024,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}},
                    {"type": "text", "text": prompt},
                ],
            }],
        }
        reply = self._transport(self._endpoint, key=self._key, payload=payload, timeout=self._timeout)
        try:
            content = reply["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise ProviderError("VLM service response is missing its message") from None
        if not isinstance(content, str):
            raise ProviderError("VLM answer is not text")
        if len(self._key) >= 8 and self._key in content:
            raise ProviderError("VLM response was rejected for reflecting credentials")
        content = content.strip()
        lines = content.splitlines()
        if len(lines) >= 3 and lines[0].lower() in ("```json", "```") and lines[-1] == "```":
            content = "\n".join(lines[1:-1])
        try:
            result = _parse_json(content)
            # Also check decoded nested text for a credential echoed with JSON escapes.
            if len(self._key) >= 8 and self._key in json.dumps(result, ensure_ascii=False):
                raise ProviderError("VLM response was rejected for reflecting credentials")
            return result
        except (ValueError, UnicodeError):
            raise ProviderError("VLM did not return a JSON selection") from None
