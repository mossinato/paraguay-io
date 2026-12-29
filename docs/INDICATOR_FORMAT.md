# Indicator format

One format covers every statistical indicator the map can color: neighborhoods, districts, and departments, from published tables, REDATAM, surveys, or projections. The map picker, legend, and popup read only this format, so a new indicator needs no UI code.

- Python side: [`scripts/indicator_format.py`](../scripts/indicator_format.py) holds the registries, validation, and publication.
- TypeScript side: [`src/lib/indicators/schema.ts`](../src/lib/indicators/schema.ts) holds the matching Zod schema and types.

## Files

```
public/data/<region_id>/indicators/
  index.json                      metadata of every indicator, without values
  values/<geography_level>/<id>.json   one complete indicator
  reports/<dataset>.json          join and total checks of one export
```

`index.json` is generated from the files under `values/`. Never edit it by hand. After a merge conflict, run `python scripts/indicator_format.py`.

The browser loads `index.json` once and loads an indicator file only when someone selects it.

## Indicator file

| Field | Meaning |
| --- | --- |
| `format_version` | `1` |
| `id` | Lowercase words joined by hyphens. Unique within a geography level. Reuse the same id for the same measure at another level. |
| `label` | English name shown in the picker, legend, and popup |
| `description` | One or two sentences that say who is counted and what the denominator is |
| `theme` | Theme id from `THEMES` |
| `group` | Optional heading inside the theme, or `null` |
| `geography` | Geography id from `GEOGRAPHIES`. It names the boundary file and its code properties. |
| `geography_level` | `neighborhood`, `district`, or `department` |
| `unit`, `unit_suffix` | Unit id from `UNITS` and the text printed after a value |
| `decimals` | Decimals shown in the UI. Values may be stored with more. |
| `year` | Reference year of the data |
| `basis` | `census`, `model_estimate`, `survey_estimate`, or `projection` |
| `source` | `name`, `table`, `url` (the file), `publication_url` (the page), `last_modified` (HTTP date of the file, `YYYY-MM-DD`, or an empty string), `sha256` of the file |
| `license` | `name` and `url` |
| `notes` | Limits a reader must know. Shown in the legend. |
| `classification.breaks` | Increasing lower bounds of classes 2 to n. A value equal to a break belongs to the higher class. At most 6 breaks. |
| `reference` | Published total for the parent area: `label`, `value`, and optional `interval` and `note`. `null` when the source publishes none. |
| `values` | Official code to number or `null`. **Every area in the boundary file must be listed.** |
| `missing` | Official code to a reason id, for exactly the areas whose value is `null` |
| `intervals`, `interval_label` | Lower and upper limits by code. Required for `model_estimate`. |
| `details` | Extra popup rows, each with `id`, `label`, `unit`, `unit_suffix`, `decimals`, and `values`. Use them for numerators, denominators, and companion figures. |
| `reliability` | Optional. `detail` (id of the detail that measures precision, such as a coefficient of variation), `limit`, and `label`. The popup shows `label` for each area above `limit`, and the legend counts those areas. Every area with a value needs the measure. |
| `warning` | Optional. One short sentence a reader must see before using the map, such as a year that cannot be compared. The legend shows it without opening the notes, and the popup shows it too. |
| `area_notes` | Optional. Official code to one sentence that a reader needs for that area only, such as a boundary that changed after the data was collected. The popup shows it, also for an area without a value. |

## Official codes

Keys are strings with leading zeros.

| Geography id | Key | Example |
| --- | --- | --- |
| `asuncion-neighborhood` | INE `CLAVE_BAR`: department, district, area, neighborhood | `00001001` |
| `paraguay-district` | department and district | `0101` |
| `paraguay-department` | department | `01` |

Join on codes. When a source table has only names, list every printed spelling in a reviewed file under `scripts/crosswalks/` and fail on any other spelling. Do not match by similarity.

## Geographies

Each entry in `GEOGRAPHIES` names the boundary file, the properties that form the code, and the name properties. When the index is built it also gets:

- `bounds`: west, south, east, north of the boundaries. The map uses it to zoom.
- `area_names`: display names by code, read from the reviewed crosswalk named in the registry, or `null` to use the names in the boundary file.

The map joins values to boundaries by code in the map style, so the page never needs the features themselves. To serve a geography as vector tiles, keep the code properties in the tiles and return a vector source from `boundarySource` in [`src/lib/indicators/map-layers.ts`](../src/lib/indicators/map-layers.ts). The picker, legend, popup, and colors stay the same. `area_codes` and `boundary_bounds` in `indicator_format.py` read GeoJSON, so a tiled geography also needs its code list and bounds there.

## Missing values

Never publish zero for missing data. Use `null` and one reason:

| Reason | Use |
| --- | --- |
| `uninhabited` | No resident population, such as Ñu Guasú |
| `not_published` | The source does not give a value |
| `suppressed` | Withheld for confidentiality |
| `not_investigated` | The question was not asked there, such as items skipped in the indigenous census |
| `small_count` | We hide the value because the numbers are small. See [Small numbers](#small-numbers) |
| `outside_sample` | The survey does not cover the area, such as Boquerón and Alto Paraguay in the EPHC |
| `not_applicable` | The measure is not defined, such as an average over an empty group |
| `unmatched` | The source row could not be joined |
| `not_listed` | The source has no row for the area because it was not a separate district in that source. Say in `area_notes` where it was counted |
| `small_sample` | A survey covers the area, but with too few cases for an estimate |

## Data older than today's districts

The map draws the 263 districts of 2022. A source from before that has fewer, because Paraguay kept creating districts out of older ones. Never copy, split, or estimate the old value for the new district.

[`scripts/crosswalks/later_districts.json`](../scripts/crosswalks/later_districts.json) lists the 25 districts that are not in the 2011 economic census, the districts their area came from, and 3 districts whose boundary moved without a new district. `python scripts/later_districts.py` checks the list against INE's 2012 and 2022 boundaries. For a source from the same period:

- Give the new district `null` and the reason `not_listed`.
- Keep the value of the older district as published. It covers the older, larger area.
- Pass `census_area_notes(LaterDistricts.load(), labels)` as `area_notes`, so the popup of both says so.

## Rates

Use the denominator the source publishes for that table, and publish the numerator and denominator as `details`. If a table has counts but no denominator, say in `label` and `description` which other denominator is used.

## Small numbers

INE publishes counts of any size. Hiding small numbers is our own rule, for reliability and privacy. Use the reason `small_count`:

- Hide every rate or mean whose denominator is under 50 people, households, or dwellings.
- For deaths, indigenous belonging, and disability, hide it when the denominator is under 100 or when there are 1 to 4 cases. Zero stays visible.
- Map deaths only by district and by Asunción neighborhood.

A hidden value must not be recoverable:

- Leave every `details` entry of that area `null`. Validation rejects the file otherwise.
- Round `reference` to the displayed decimals. The exact total minus the visible counts would give the sum of the hidden ones.
- Compute the class breaks from the visible values only.
- Do not write the hidden numbers, or a total that gives them, in a report or note.

[`scripts/redatam/indicators.py`](../scripts/redatam/indicators.py) applies the rule to the REDATAM tables.

## Add indicators

```python
from indicator_format import build_indicator, publish_indicators, quantile_breaks

indicator = build_indicator(
    indicator_id="households-with-internet",
    label="Households with internet",
    description="Share of occupied private households with an internet connection.",
    theme="housing",
    group="Connectivity",
    geography="paraguay-district",
    unit="percent",
    decimals=1,
    year=2022,
    basis="census",
    source=source,
    values=values,
    missing={},
    breaks=quantile_breaks(values.values()),
)
publish_indicators("paraguay", [indicator])
```

1. Write an export script under `scripts/` that builds indicators with `build_indicator`. It validates each one and raises with every problem found.
2. Call `publish_indicators(region_id, indicators)`. It writes only the indicators passed in, then rebuilds the index, so exports do not overwrite each other.
3. The map already reads the indexes of `asuncion` and `paraguay`. For another region, add its `index.json` URL to `INDICATOR_INDEX_URLS` in `src/lib/indicators/data.ts`. For the first indicators of a region, add the index to the region manifest as `export_asuncion_indicators.py` does.
4. A new theme, unit, geography, or missing reason is one entry in `scripts/indicator_format.py`. A new palette also needs its colors in `src/lib/indicators/choropleth.ts`.
5. Run `uv run pytest` and `pnpm test`. Both check every published indicator file.
