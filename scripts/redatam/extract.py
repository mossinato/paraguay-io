"""Download the CNPV 2022 barrio tables from INE's public REDATAM portal.

Runs one REDATAM program per table, Asunción first and then the whole country,
and stores every answer unchanged, together with the program that produced it::

    <output>/raw/dictionary.json.gz
    <output>/raw/<scope>/<table id>.json.gz      scope: asuncion, national, district

Finished files are skipped, so an interrupted run can be resumed. Standard
library only. Reproduce::

    python -m scripts.redatam.extract --output data/raw/redatam
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.redatam.catalog import (
    ASUNCION_SELECTION,
    TABLES,
    base_programs,
    district_programs,
    table_program,
)
from scripts.redatam.client import DATABASE, SERVICE_URL, RedatamClient, RedatamError

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "data" / "raw" / "redatam"
SCOPES = ("asuncion", "national", "district")


def write_gzip_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    temporary = path.with_name(path.name + ".part")
    # mtime=0 keeps the bytes identical when the content is identical.
    with open(temporary, "wb") as handle, gzip.GzipFile(
        filename="", fileobj=handle, mode="wb", mtime=0
    ) as archive:
        archive.write(text.encode("utf-8"))
    temporary.replace(path)


def read_gzip_json(path: Path) -> Any:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def programs_for(scope: str) -> dict[str, str]:
    if scope == "district":
        return district_programs()
    selection = ASUNCION_SELECTION if scope == "asuncion" else ""
    programs = base_programs(selection)
    programs.update(
        {
            table.id: table_program(table, selection)
            for table in TABLES
            if scope == "asuncion" or not table.in_geoportal
        }
    )
    return programs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--scope", choices=SCOPES, action="append")
    parser.add_argument("--only", action="append", help="table id; repeat for several")
    parser.add_argument("--pause", type=float, default=4.0, help="seconds between programs")
    parser.add_argument("--force", action="store_true", help="download again")
    args = parser.parse_args(argv)

    client = RedatamClient(pause_seconds=args.pause)
    raw = args.output / "raw"
    dictionary_path = raw / "dictionary.json.gz"
    if args.force or not dictionary_path.exists():
        write_gzip_json(dictionary_path, client.dictionary())

    failures: list[str] = []
    for scope in args.scope or SCOPES:
        for table_id, program in programs_for(scope).items():
            path = raw / scope / f"{table_id}.json.gz"
            if (args.only and table_id not in args.only) or (path.exists() and not args.force):
                continue
            started = time.monotonic()
            try:
                tables = client.run(program)
            except RedatamError as error:
                failures.append(f"{scope}/{table_id}: {error}")
                print(f"FAILED {scope}/{table_id}: {error}", flush=True)
                if len(failures) >= 5:
                    print("Stopping after 5 failures.", flush=True)
                    return 1
                continue
            write_gzip_json(
                path,
                {
                    "id": table_id,
                    "scope": scope,
                    "database": DATABASE,
                    "service": SERVICE_URL,
                    "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds"),
                    "program": program,
                    "tables": tables,
                },
            )
            cells = sum(len(table["data"]) for table in tables.values())
            seconds = time.monotonic() - started
            print(f"{scope}/{table_id}: {cells} cells in {seconds:.1f} s", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
