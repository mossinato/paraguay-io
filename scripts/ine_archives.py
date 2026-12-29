"""Read members of the ZIP and RAR packages of INE *Cartografía Digital 2022*.

RAR packages need the ``rarfile`` module and an ``unrar`` binary on ``PATH``, or
``UNRAR_TOOL`` set to its location.
"""

from __future__ import annotations

import os
import shutil
import zipfile
from pathlib import Path

try:
    import rarfile
except ImportError:  # pragma: no cover - optional until pip install
    rarfile = None  # type: ignore[assignment]


def configure_unrar() -> None:
    if rarfile is None:
        return
    for candidate in (
        os.environ.get("UNRAR_TOOL"),
        shutil.which("unrar"),
        shutil.which("unrar-free"),
    ):
        if candidate and Path(candidate).is_file():
            rarfile.UNRAR_TOOL = candidate
            return


def _archive_kind(path: Path) -> str:
    if zipfile.is_zipfile(path):
        return "zip"
    if rarfile is not None and rarfile.is_rarfile(path):
        return "rar"
    msg = (
        f"Unsupported or corrupt INE cartography archive: {path.name}. "
        "Expected a ZIP or RAR package from INE Cartografía Digital 2022."
    )
    raise ValueError(msg)


def list_archive_members(path: Path) -> list[str]:
    kind = _archive_kind(path)
    if kind == "zip":
        with zipfile.ZipFile(path) as archive:
            return archive.namelist()
    configure_unrar()
    if rarfile is None:
        msg = "RAR archive requires the rarfile package (uv pip install rarfile)."
        raise ImportError(msg)
    with rarfile.RarFile(path) as archive:
        return archive.namelist()


def extract_archive_member(path: Path, member: str, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    kind = _archive_kind(path)
    if kind == "zip":
        with zipfile.ZipFile(path) as archive:
            archive.extract(member, destination)
    else:
        configure_unrar()
        if rarfile is None:
            raise ImportError(
                "RAR archive requires the rarfile package (uv pip install rarfile)."
            )
        try:
            with rarfile.RarFile(path) as archive:
                archive.extract(member, destination)
        except rarfile.RarCannotExec as exc:
            msg = (
                f"Cannot extract {member} from {path.name}: no working unrar binary. "
                "Install unrar or set UNRAR_TOOL to its path."
            )
            raise RuntimeError(msg) from exc
    target = destination / member
    if not target.is_file():
        msg = f"Expected extracted file at {target}."
        raise FileNotFoundError(msg)
    return target
