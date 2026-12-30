#!/usr/bin/env python3
"""Export trips by destination district from the 2021 mobility survey.

INE's Encuesta de Movilidad del Área Metropolitana de Asunción 2021 asked the
residents of 11 districts about every trip of one working day. The trip file
gives an origin and a destination zone. Four districts are split into two or
three zones whose borders INE prints only as a picture, so they cannot be drawn
from a source. Each zone lies in one district, so the export joins the zones
into their district (``scripts/crosswalks/ama2021_zones.json``).

The 16 by 16 matrix computed from the file is compared with Table 113 of INE's
report, cell by cell, before anything is published. Only district totals are
written, never a person, household, or trip. A figure from fewer than 30 sampled
trips stays null with the reason ``small_sample``. A purpose or origin row of the
popup also needs a coefficient of variation of at most 20%.

The margin of error follows the sample design: strata, then census segments
(ultimate clusters). INE prints none by district, so these are our figures.

Writes ``values/district/<id>.json``, ``index.json``, and
``reports/ine-mobility-survey-2021.json`` under
``public/data/paraguay/indicators/`` (see ``docs/INDICATOR_FORMAT.md``). The
download stays under ``data/interim/ine-ama-2021/`` (gitignored).

Reproduce (needs ``unrar`` on ``PATH``)::

    uv pip install requests
    python scripts/export_ama_mobility.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from export_asuncion_indicators import Report, SourceTableError  # noqa: E402
from indicator_format import (  # noqa: E402
    area_codes,
    build_indicator,
    indicators_dir,
    publish_indicators,
    quantile_breaks,
    rounded,
    write_json,
)
from ine_downloads import fetch, ine_url  # noqa: E402

DEFAULT_DOWNLOAD_DIR = ROOT / "data" / "interim" / "ine-ama-2021"
CROSSWALK_PATH = SCRIPTS_DIR / "crosswalks" / "ama2021_zones.json"
REGION_ID = "paraguay"
GEOGRAPHY = "paraguay-district"
YEAR = 2021
SOURCE_NAME = "INE, Encuesta de Movilidad del Área Metropolitana de Asunción 2021"
SOURCE_TABLE = "Viaje.csv (trip file)"
PUBLICATION_URL = ine_url(
    "microdato/encuesta-de-movilidad-del-area-metropolitana-de-asuncion-ama-2021"
)
ARCHIVE = (
    "Publicaciones/Biblioteca/documento/dataset/AMA-2021/2021/3bb46-FORMATO-CSV-AMA2021.rar"
)
# Report, Table 37.
PUBLISHED_TRIPS = 2_470_360

HOME, WORK, LEISURE, SHOPPING, STUDY = 1, 2, 3, 5, 7
PURPOSES = (
    (WORK, "work", "For work"),
    (SHOPPING, "shopping", "For shopping"),
    (LEISURE, "leisure", "For leisure or eating out"),
    (STUDY, "study", "For study"),
)
MIN_SAMPLE = 30
VARIATION_LIMIT = 20
RELIABILITY = {
    "detail": "variation",
    "limit": VARIATION_LIMIT,
    "label": f"Low reliability (INE limit: {VARIATION_LIMIT}%)",
}
OUTSIDE = "outside"


@dataclass(frozen=True)
class Trip:
    segment: str
    origin_zone: int
    destination_zone: int
    purpose: int
    weight: float


@dataclass(frozen=True)
class Estimate:
    value: float
    error: float
    #: Sampled trips behind the figure. For a share, those in the numerator.
    sample: int

    @property
    def variation(self) -> float:
        return 100 * self.error / self.value if self.value else math.inf

    @property
    def publishable(self) -> bool:
        return self.sample >= MIN_SAMPLE and self.variation <= VARIATION_LIMIT


class Sample:
    """Trips with the strata and census segments they were drawn from."""

    def __init__(self, trips: Sequence[Trip], strata: Mapping[str, str]) -> None:
        self.trips = trips
        self.segments: dict[str, list[str]] = defaultdict(list)
        for segment, stratum in strata.items():
            self.segments[stratum].append(segment)
        missing = {trip.segment for trip in trips} - set(strata)
        if missing:
            raise SourceTableError(f"Trips in unknown census segments: {sorted(missing)}.")

    def _error(self, scores: Mapping[str, float]) -> float:
        """Standard error of a total from the spread between segments of a stratum.

        A stratum with one sampled segment is compared with the overall mean.
        """
        count = sum(len(segments) for segments in self.segments.values())
        overall = sum(scores.values()) / count
        variance = 0.0
        for segments in self.segments.values():
            values = [scores.get(segment, 0.0) for segment in segments]
            size = len(values)
            if size == 1:
                variance += (values[0] - overall) ** 2
                continue
            mean = sum(values) / size
            variance += size / (size - 1) * sum((value - mean) ** 2 for value in values)
        return math.sqrt(variance)

    def total(self, include: Callable[[Trip], bool]) -> Estimate:
        chosen = [trip for trip in self.trips if include(trip)]
        scores: dict[str, float] = defaultdict(float)
        for trip in chosen:
            scores[trip.segment] += trip.weight
        return Estimate(sum(scores.values()), self._error(scores), len(chosen))

    def share(
        self, include: Callable[[Trip], bool], of: Callable[[Trip], bool]
    ) -> Estimate:
        """Percent of the trips in ``of`` that are also in ``include``."""
        whole = [trip for trip in self.trips if of(trip)]
        total = sum(trip.weight for trip in whole)
        ratio = sum(trip.weight for trip in whole if include(trip)) / total
        scores: dict[str, float] = defaultdict(float)
        for trip in whole:
            scores[trip.segment] += 100 * trip.weight * (include(trip) - ratio) / total
        return Estimate(100 * ratio, self._error(scores), sum(map(include, whole)))


def decimal(text: str) -> float:
    return float(text.strip().replace(",", "."))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="latin-1", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=";"))


def parse_trips(rows: Sequence[Mapping[str, str]]) -> list[Trip]:
    return [
        Trip(
            segment=row["UPM"].strip(),
            origin_zone=int(row["idzonaOrigen"]),
            destination_zone=int(row["idzonadestino"]),
            purpose=int(row["IdCategoriaActividad"]),
            weight=decimal(row["Fex"]),
        )
        for row in rows
    ]


def parse_strata(rows: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Census segment -> stratum, from all sampled households."""
    strata: dict[str, str] = {}
    for row in rows:
        segment, stratum = row["UPM"].strip(), row["IdZonaEstratoSEDistancia"].strip()
        if strata.setdefault(segment, stratum) != stratum:
            raise SourceTableError(f"Census segment {segment} is in two strata.")
    return strata


@dataclass(frozen=True)
class Zones:
    ids: list[int]
    district_of: dict[int, str]
    labels: dict[str, str]
    published_matrix: list[list[int]]

    @classmethod
    def load(cls, path: Path = CROSSWALK_PATH) -> Zones:
        payload = json.loads(path.read_text(encoding="utf-8"))
        zones = payload["zones"]
        district_of = {zone["id"]: zone["district"] for zone in zones}
        district_of.update({zone["id"]: OUTSIDE for zone in payload["external_zones"]})
        return cls(
            ids=[zone["id"] for zone in zones],
            district_of=district_of,
            labels={zone["district"]: zone["label"] for zone in zones},
            published_matrix=payload["published_matrix"],
        )


def check_source(
    rows: Sequence[Mapping[str, str]], trips: Sequence[Trip], zones: Zones, report: Report
) -> None:
    report.equal(
        "Weighted trips and report Table 37",
        rounded(sum(trip.weight for trip in trips), 0),
        PUBLISHED_TRIPS,
    )
    matrix: defaultdict[tuple[int, int], float] = defaultdict(float)
    for trip in trips:
        matrix[trip.origin_zone, trip.destination_zone] += trip.weight
    gaps = [
        abs(matrix[origin, destination] - published)
        for origin, row in zip(zones.ids, zones.published_matrix, strict=True)
        for destination, published in zip(zones.ids, row, strict=True)
    ]
    report.check(
        f"Largest difference in the {len(gaps)} cells of the zone matrix (report Table 113)",
        computed=rounded(max(gaps), 2),
        published=0,
        ok=max(gaps) <= 1,
    )
    # The file also codes the district of each origin. It must agree with the zone.
    stated: dict[int, Counter[str]] = defaultdict(Counter)
    for row in rows:
        stated[int(row["idzonaOrigen"])][row["IdDistritoOrigen"].strip().zfill(4)] += 1
    agree = total = 0
    for zone in zones.ids:
        code, count = stated[zone].most_common(1)[0]
        if code != zones.district_of[zone]:
            raise SourceTableError(f"Zone {zone} lies in district {code}, not as listed.")
        agree += count
        total += stated[zone].total()
    report.check(
        "Percent of trips whose zone and stated origin district agree",
        computed=rounded(100 * agree / total, 2),
        published=None,
        ok=agree / total > 0.99,
    )


WARNING = (
    "One working day in late 2021, during the recovery from the pandemic. Counts only "
    "residents of these 11 districts."
)
NOTES = (
    "Each household was asked about one day, Tuesday to Saturday, from September to "
    "November 2021.",
    "Residents aged 4 and over of the urban areas of the 11 districts were asked. Trips by "
    "people who live elsewhere, such as commuters from Itauguá, are missing.",
    "A trip counts at its destination. Going back home is left out, because it says where "
    "people live and not where they go.",
    "Asunción, Capiatá, Limpio, and Luque have two or three survey zones. INE prints their "
    "borders only as a picture, so the zones are joined into the district.",
)
PRECISION_NOTE = (
    "INE prints no margin of error by district. This one was computed from the sample design. "
    f"INE calls an estimate unreliable when its coefficient of variation is above "
    f"{VARIATION_LIMIT}%. Figures from fewer than {MIN_SAMPLE} sampled trips are not shown."
)
ROW_NOTE = (
    f"A row appears only with at least {MIN_SAMPLE} sampled trips and a coefficient of "
    f"variation of at most {VARIATION_LIMIT}%."
)


def build_indicators(
    sample: Sample, zones: Zones, codes: Sequence[str], source: Mapping[str, str]
) -> list[dict[str, Any]]:
    districts = sorted(zones.labels)
    missing = {code: "outside_sample" for code in codes if code not in zones.labels}

    def origin(trip: Trip) -> str:
        return zones.district_of[trip.origin_zone]

    def arrives(code: str) -> Callable[[Trip], bool]:
        return lambda trip: (
            trip.purpose != HOME and zones.district_of[trip.destination_zone] == code
        )

    def spread(values: Mapping[str, float | int | None]) -> dict[str, float | int | None]:
        return {code: values.get(code) for code in codes}

    def rows(
        detail_id: str, label: str, estimates: Mapping[str, Estimate]
    ) -> list[dict[str, Any]]:
        values = {
            code: rounded(item.value, 0) for code, item in estimates.items() if item.publishable
        }
        if not values:
            return []
        return [
            {
                "id": detail_id,
                "label": label,
                "unit": "trips",
                "decimals": 0,
                "values": spread(values),
            }
        ]

    def indicator(
        all_estimates: Mapping[str, Estimate],
        *,
        unit: str,
        break_decimals: int,
        reference: Estimate,
        details: Sequence[dict[str, Any]] = (),
        notes: Sequence[str] = (),
        sample_label: str = "Sampled trips",
        **fields: Any,
    ) -> dict[str, Any]:
        places = 1 if unit == "percent" else 0
        estimates = {
            code: item for code, item in all_estimates.items() if item.sample >= MIN_SAMPLE
        }
        too_few = {code: "small_sample" for code in all_estimates if code not in estimates}
        values = {code: rounded(item.value, places) for code, item in estimates.items()}
        return build_indicator(
            theme="mobility",
            group="Trips on a working day, 2021",
            geography=GEOGRAPHY,
            unit=unit,
            decimals=places,
            year=YEAR,
            basis="survey_estimate",
            source=source,
            values=spread(values),
            missing={**missing, **too_few},
            breaks=quantile_breaks(values.values(), classes=4, decimals=break_decimals),
            intervals={
                code: [
                    rounded(max(0, item.value - 1.96 * item.error), places),
                    rounded(item.value + 1.96 * item.error, places),
                ]
                for code, item in estimates.items()
            },
            interval_label="95% confidence interval",
            reliability=RELIABILITY,
            reference={
                "label": "The 11 districts",
                "value": rounded(reference.value, places),
                "note": "All sampled districts together.",
            },
            details=[
                {
                    "id": "variation",
                    "label": "Coefficient of variation",
                    "unit": "percent",
                    "decimals": 1,
                    "values": spread(
                        {code: rounded(item.variation, 1) for code, item in estimates.items()}
                    ),
                },
                {
                    "id": "sample",
                    "label": sample_label,
                    "unit": "sampled_trips",
                    "decimals": 0,
                    "values": spread({code: item.sample for code, item in estimates.items()}),
                },
                *details,
            ],
            warning=WARNING,
            notes=[*notes, *NOTES, PRECISION_NOTE],
            **fields,
        )

    def by_district(extra: Callable[[Trip, str], bool]) -> dict[str, Estimate]:
        return {
            code: sample.total(
                lambda trip, code=code: arrives(code)(trip) and extra(trip, code)
            )
            for code in districts
        }

    def inside(trip: Trip) -> bool:
        return (
            trip.purpose != HOME and zones.district_of[trip.destination_zone] != OUTSIDE
        )

    def crossing(trip: Trip) -> bool:
        return origin(trip) != zones.district_of[trip.destination_zone]

    purposes = {
        key: by_district(lambda trip, _, purpose=purpose: trip.purpose == purpose)
        for purpose, key, _ in PURPOSES
    }
    return [
        indicator(
            by_district(lambda trip, _: True),
            indicator_id="trips-arriving-2021",
            label="Trips arriving on a working day (2021)",
            description=(
                "Trips that end in the district on one working day, for any reason except "
                "going back home."
            ),
            unit="trips",
            break_decimals=-3,
            reference=sample.total(inside),
            details=[
                row for _, key, label in PURPOSES for row in rows(key, label, purposes[key])
            ],
            notes=[ROW_NOTE],
        ),
        indicator(
            purposes["work"],
            indicator_id="trips-arriving-work-2021",
            label="Trips arriving for work (2021)",
            description="Trips to a workplace in the district on one working day.",
            unit="trips",
            break_decimals=-3,
            reference=sample.total(lambda trip: inside(trip) and trip.purpose == WORK),
        ),
        indicator(
            by_district(lambda trip, code: origin(trip) != code),
            indicator_id="trips-from-other-districts-2021",
            label="Trips arriving from other districts (2021)",
            description=(
                "Trips that start in another district and end in this one on one working day, "
                "for any reason except going back home."
            ),
            unit="trips",
            break_decimals=-3,
            reference=sample.total(lambda trip: inside(trip) and crossing(trip)),
            details=[
                row
                for start in districts
                for row in rows(
                    f"from-{start}",
                    f"From {zones.labels[start]}",
                    {
                        code: item
                        for code, item in by_district(
                            lambda trip, _, start=start: origin(trip) == start
                        ).items()
                        if code != start
                    },
                )
            ],
            notes=[ROW_NOTE],
        ),
        indicator(
            {
                code: sample.share(
                    lambda trip, code=code: origin(trip) != code, arrives(code)
                )
                for code in districts
            },
            indicator_id="share-from-other-districts-2021",
            label="Share of arriving trips from other districts (2021)",
            description=(
                "Of the trips that end in the district on one working day, except those going "
                "back home, the share that starts in another district."
            ),
            unit="percent",
            break_decimals=0,
            reference=sample.share(crossing, inside),
            sample_label="Sampled trips from other districts",
        ),
    ]


def export_indicators(*, download_dir: Path, allow_network: bool) -> dict[str, Any]:
    archive = fetch(ARCHIVE, folder=download_dir, signature=b"Rar!", allow_network=allow_network)
    names = ("Viaje.csv", "ViviendaHogar.csv")
    for name in names:
        subprocess.run(
            ["unrar", "e", "-o+", "-inul", str(archive.path), f"CSV/{name}", f"{download_dir}/"],
            check=True,
        )
    rows, households = (read_csv(download_dir / name) for name in names)
    zones = Zones.load()
    trips = parse_trips(rows)
    report = Report()
    check_source(rows, trips, zones, report)
    sample = Sample(trips, parse_strata(households))
    codes = area_codes(GEOGRAPHY)
    source = {
        "name": SOURCE_NAME,
        "table": SOURCE_TABLE,
        "url": archive.url,
        "publication_url": PUBLICATION_URL,
        "last_modified": archive.last_modified,
        "sha256": archive.sha256,
    }
    indicators = build_indicators(sample, zones, codes, source)
    publish_indicators(REGION_ID, indicators)
    summary = {
        "geography": GEOGRAPHY,
        "areas": len(codes),
        "indicators": [
            {
                "id": item["id"],
                "year": item["year"],
                "with_value": sum(value is not None for value in item["values"].values()),
                "too_few_cases": [
                    code for code, why in item["missing"].items() if why == "small_sample"
                ],
                "above_reliability_limit": sorted(
                    code
                    for code, value in item["details"][0]["values"].items()
                    if value is not None and value > VARIATION_LIMIT
                ),
            }
            for item in indicators
        ],
        "sources": [archive.as_report()],
        "sample": {
            "trips": len(trips),
            "households": len(households),
            "census_segments": sum(len(items) for items in sample.segments.values()),
            "strata": len(sample.segments),
            "strata_with_one_segment": sum(len(x) == 1 for x in sample.segments.values()),
        },
        "zones": {str(zone): zones.district_of[zone] for zone in zones.ids},
        "checks": report.checks,
    }
    write_json(indicators_dir(REGION_ID) / "reports" / "ine-mobility-survey-2021.json", summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-dir", type=Path, default=DEFAULT_DOWNLOAD_DIR)
    parser.add_argument("--offline", action="store_true", help="Use the cached archive only")
    args = parser.parse_args(argv)
    summary = export_indicators(
        download_dir=args.download_dir.expanduser().resolve(), allow_network=not args.offline
    )
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
