"""Cached downloads of INE files, with the facts each publication must cite."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import quote

INE_SITE = "https://www.ine.gov.py/"


@dataclass(frozen=True)
class CachedFile:
    path: Path
    url: str
    last_modified: str
    retrieved: str
    sha256: str

    def as_report(self) -> dict[str, str]:
        return {
            "url": self.url,
            "retrieved": self.retrieved,
            "last_modified": self.last_modified,
            "sha256": self.sha256,
        }


def ine_url(path: str) -> str:
    return INE_SITE + quote(path)


def fetch(
    path: str, *, folder: Path, signature: bytes, allow_network: bool
) -> CachedFile:
    """Download ``path`` of the INE site once and record when and what it was.

    INE answers a missing file with a web page, so the first bytes are checked.
    """
    url = ine_url(path)
    target = folder / Path(path).name
    log_path = folder / "sources.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.is_file() else {}
    if not target.is_file() or target.name not in log:
        if not allow_network:
            raise FileNotFoundError(
                f"{target} is not cached and --offline is set. Source: {url}"
            )
        import requests

        folder.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        with requests.get(url, timeout=120, stream=True) as response:
            response.raise_for_status()
            with partial.open("wb") as handle:
                for chunk in response.iter_content(1 << 20):
                    handle.write(chunk)
            modified = response.headers.get("Last-Modified")
        with partial.open("rb") as handle:
            if not handle.read(len(signature)) == signature:
                raise RuntimeError(f"{url} did not return the expected kind of file.")
        partial.replace(target)
        log[target.name] = {
            "retrieved": date.today().isoformat(),
            "last_modified": (
                parsedate_to_datetime(modified).date().isoformat() if modified else ""
            ),
        }
        log_path.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    with target.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return CachedFile(target, url, sha256=digest, **log[target.name])
