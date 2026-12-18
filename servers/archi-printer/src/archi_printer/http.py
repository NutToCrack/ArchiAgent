"""The little bit of HTTP the printer interfaces need, on the standard library.

Printers answer on a local network, often over plain HTTP with a self-signed certificate if any, and they are
slow to answer while they are busy. So: generous timeouts, no redirects followed blindly, and the body of an
error read and passed on, because a printer's own error message ("printer is printing") is the useful one.
"""

from __future__ import annotations

import json
import mimetypes
import secrets
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from archi.config import ArchiError

USER_AGENT = "archi-printer/0.1 (local architectural model tool)"
CONNECT_S = 10
READ_S = 120
UPLOAD_S = 900  # a 100 MB G-code over wifi to an SD card is slow, and giving up halfway leaves a part file


class HttpError(Exception):
    """A printer answered, but with an error. `body` is what it said, which is usually the point."""

    def __init__(self, status: int, body: str, url: str) -> None:
        super().__init__(f"{status} at {url}: {body[:400]}")
        self.status, self.body, self.url = status, body, url


def _request(req: urllib.request.Request, timeout: float) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - the user's own printer address
            return int(r.status), r.read()
    except urllib.error.HTTPError as exc:
        raise HttpError(int(exc.code), exc.read().decode("utf-8", "replace"), req.full_url) from exc
    except urllib.error.URLError as exc:
        raise ArchiError(f"Nothing answered at {req.full_url} ({exc.reason}). Check that the printer is on, "
                         f"that this computer is on the same network, and that the address is the one its "
                         f"screen or web page shows.") from exc
    except TimeoutError as exc:
        raise ArchiError(f"{req.full_url} did not answer within {timeout:.0f} s. The printer may be busy "
                         f"starting a print; try again in a minute.") from exc


def _headers(key: str | None, extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {"User-Agent": USER_AGENT}
    if key:
        headers["X-Api-Key"] = key  # every one of the three reads this header
    headers.update(extra or {})
    return headers


def url_of(base: str, path: str, query: dict[str, Any] | None = None) -> str:
    joined = base.rstrip("/") + path
    if query:
        joined += "?" + urllib.parse.urlencode({k: v for k, v in query.items() if v is not None})
    return joined


def get_json(base: str, path: str, key: str | None = None, query: dict[str, Any] | None = None,
             timeout: float = READ_S) -> Any:
    url = url_of(base, path, query)
    status, body = _request(urllib.request.Request(url, headers=_headers(key)), timeout)
    try:
        return json.loads(body.decode("utf-8", "replace"))
    except ValueError as exc:
        raise ArchiError(f"{url} answered {status} but not with JSON, so there is no printer interface Archi "
                         f"knows at that address.") from exc


def post_json(base: str, path: str, key: str | None = None, payload: dict[str, Any] | None = None,
              query: dict[str, Any] | None = None, timeout: float = READ_S) -> Any:
    url = url_of(base, path, query)
    data = json.dumps(payload).encode("utf-8") if payload is not None else b""
    req = urllib.request.Request(url, data=data, method="POST",
                                headers=_headers(key, {"Content-Type": "application/json"}))
    status, body = _request(req, timeout)
    if not body.strip():
        return {}
    try:
        return json.loads(body.decode("utf-8", "replace"))
    except ValueError:
        return {"status": status, "text": body.decode("utf-8", "replace")[:400]}


def delete(base: str, path: str, key: str | None = None, timeout: float = READ_S) -> int:
    req = urllib.request.Request(url_of(base, path), method="DELETE", headers=_headers(key))
    return _request(req, timeout)[0]


def post_file(base: str, path: str, file: Path, field: str = "file", fields: dict[str, str] | None = None,
              key: str | None = None, name: str | None = None, timeout: float = UPLOAD_S) -> Any:
    """A multipart upload, built by hand: the body is assembled in memory, since a plate's G-code is megabytes,
    not gigabytes, and a streamed multipart body needs a Content-Length that only a second pass can give."""
    boundary = "----archi" + secrets.token_hex(16)
    filename = name or file.name
    kind = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    parts: list[bytes] = []
    for k, v in (fields or {}).items():
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; "
                 f"filename=\"{filename}\"\r\nContent-Type: {kind}\r\n\r\n".encode())
    parts.append(file.read_bytes())
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    body = b"".join(parts)
    req = urllib.request.Request(url_of(base, path), data=body, method="POST",
                                headers=_headers(key, {"Content-Type": f"multipart/form-data; boundary={boundary}",
                                                       "Content-Length": str(len(body))}))
    status, out = _request(req, timeout)
    try:
        return json.loads(out.decode("utf-8", "replace"))
    except ValueError:
        return {"status": status}


def put_file(base: str, path: str, file: Path, key: str | None = None,
             extra: dict[str, str] | None = None, timeout: float = UPLOAD_S) -> Any:
    """A plain PUT of the file's bytes, which is how PrusaLink takes an upload."""
    body = file.read_bytes()
    req = urllib.request.Request(url_of(base, path), data=body, method="PUT",
                                headers=_headers(key, {"Content-Type": "application/octet-stream",
                                                       "Content-Length": str(len(body)), **(extra or {})}))
    status, out = _request(req, timeout)
    try:
        return json.loads(out.decode("utf-8", "replace"))
    except ValueError:
        return {"status": status}
