"""Small, slow client for the public query service behind https://redatam.ine.gov.py/.

The portal's own menu gives anonymous visitors a program editor ("RedCompiler")
and query forms. Both send a REDATAM program to ``/execute`` and then read the
JSON tables it wrote. This client sends the same request, one at a time, with a
pause between programs. It needs no login and uses no administrative endpoint.
"""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

PORTAL_URL = "https://redatam.ine.gov.py/"
SERVICE_URL = "https://redatam.ine.gov.py/redxrest/v1"
DATABASE = "cen22"
USER_AGENT = "paraguay-io-census-extraction/1.0 (+https://github.com/mossinato/paraguay-io)"
RETRY_DELAYS_SECONDS = (5, 20, 60)


class RedatamError(RuntimeError):
    """The service rejected a program or could not be reached."""


def program_body(program: str, database: str = DATABASE) -> bytes:
    """Request body in the shape the portal's editor sends: one line of program text."""
    payload = {"alias": database, "display": False, "spc": " ".join(program.split())}
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


class RedatamClient:
    def __init__(
        self,
        *,
        pause_seconds: float = 4.0,
        file_pause_seconds: float = 0.5,
        timeout_seconds: float = 300.0,
        opener: Callable[..., Any] = urllib.request.urlopen,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.pause_seconds = pause_seconds
        self.file_pause_seconds = file_pause_seconds
        self.timeout_seconds = timeout_seconds
        self.programs_run = 0
        self._open = opener
        self._sleep = sleep

    def _request(self, url: str, body: bytes | None = None) -> bytes:
        headers = {"User-Agent": USER_AGENT}
        if body is not None:
            headers["Content-Type"] = "text/plain"
        for delay in (*RETRY_DELAYS_SECONDS, None):
            try:
                request = urllib.request.Request(url, data=body, headers=headers)
                with self._open(request, timeout=self.timeout_seconds) as response:
                    return response.read()
            except urllib.error.HTTPError as error:
                # An HTTP error is the service's answer (bad program, refusal). Repeating
                # the request would not change it and would only add load.
                detail = error.read().decode("utf-8", errors="replace")[:1500]
                raise RedatamError(f"HTTP {error.code} from {url}: {detail}") from error
            except (
                urllib.error.URLError,
                http.client.IncompleteRead,
                TimeoutError,
                ConnectionError,
            ) as error:
                if delay is None:
                    raise RedatamError(f"{url} could not be reached: {error}") from error
                self._sleep(delay)
        raise AssertionError("unreachable")

    def dictionary(self, database: str = DATABASE) -> dict[str, Any]:
        return json.loads(self._request(f"{SERVICE_URL}/dictionary?alias={database}"))

    def run(self, program: str) -> dict[str, dict[str, Any]]:
        """Run one program and return its tables by name."""
        if self.programs_run:
            self._sleep(self.pause_seconds)
        self.programs_run += 1
        answer = json.loads(self._request(f"{SERVICE_URL}/execute", program_body(program)))
        if "outputs" not in answer:
            raise RedatamError(f"Unexpected answer: {json.dumps(answer)[:1500]}")
        tables: dict[str, dict[str, Any]] = {}
        for output in answer["outputs"]:
            self._sleep(self.file_pause_seconds)
            url = f"{SERVICE_URL}/files/{answer['redsessionid']}/{output['file']}"
            tables[output["name"]] = json.loads(self._request(url))
        return tables
