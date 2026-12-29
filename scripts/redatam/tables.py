"""Read REDATAM frequency tables.

A table lists its dimensions and a flat row-major list of cells. REDATAM writes
an empty cell as ``null`` and leaves out cases to which the variable does not
apply, so ``null`` here means "no case", not "withheld". ``check_marginals``
proves that for every table: if cells were withheld, the barrio cells would not
add up to the same table requested without barrios.
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Iterator
from typing import Any

Key = tuple[int, ...]


def dimension_values(table: dict[str, Any]) -> list[list[int]]:
    return [
        [int(value) for value in dimension["values"]]
        for dimension in table["metadata"]["dimensions"]
    ]


def dimension_labels(table: dict[str, Any]) -> list[dict[int, str]]:
    return [
        {
            int(value): str(label).strip()
            for value, label in zip(dimension["values"], dimension["labels"], strict=True)
        }
        for dimension in table["metadata"]["dimensions"]
    ]


def cells(table: dict[str, Any]) -> Iterator[tuple[Key, int]]:
    """Every non-empty cell as (codes, count)."""
    combinations = itertools.product(*dimension_values(table))
    for codes, count in zip(combinations, table["data"], strict=True):
        if count is not None:
            yield codes, int(count)


def counts_by_area(table: dict[str, Any]) -> dict[int, Counter[Key]]:
    """First dimension -> remaining codes -> count."""
    areas: dict[int, Counter[Key]] = {}
    for (area, *codes), count in cells(table):
        areas.setdefault(area, Counter())[tuple(codes)] += count
    return areas


def check_marginals(by_area: dict[str, Any], overall: dict[str, Any]) -> list[str]:
    """Differences between the barrio table summed over barrios and the overall table."""
    summed: Counter[Key] = Counter()
    for counts in counts_by_area(by_area).values():
        summed.update(counts)
    expected = Counter(dict(cells(overall)))
    return [
        f"{key}: barrios add to {summed[key]}, table without barrios has {expected[key]}"
        for key in sorted(set(summed) | set(expected))
        if summed[key] != expected[key]
    ]
