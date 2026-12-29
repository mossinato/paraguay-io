import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";

import type { CatalogEntry } from "../src/lib/indicators/data.ts";
import {
  LONG_THEME,
  pickerThemes,
} from "../src/lib/indicators/picker.ts";
import { indicatorIndexSchema } from "../src/lib/indicators/schema.ts";

const index = indicatorIndexSchema.parse(
  JSON.parse(
    readFileSync(
      join(
        import.meta.dirname,
        "../public/data/asuncion/indicators/index.json",
      ),
      "utf8",
    ),
  ),
);
const entries: CatalogEntry[] = index.indicators.map((entry) => ({
  ...entry,
  key: entry.id,
  url: entry.path,
}));
const search = (query: string, geography = "asuncion-neighborhood") =>
  pickerThemes(index.themes, entries, geography, query);
const found = (query: string, geography?: string) =>
  search(query, geography).flatMap(({ groups }) =>
    groups.flatMap((group) => group.entries.map(({ id }) => id)),
  );

test("search matches the start of words, not the middle", () => {
  const vehicles = found("car");
  assert.ok(vehicles.includes("dwellings-with-car"));
  assert.ok(vehicles.includes("dwellings-with-any-car-or-truck"));
  assert.ok(!vehicles.includes("disability-self-care"));
  assert.deepEqual(found("cars"), vehicles);
});

test("search ignores case, accents, and word order", () => {
  const heater = "dwellings-with-water-heater";
  assert.deepEqual(found("HEATER water"), [heater]);
  assert.deepEqual(found("termocalefon"), [heater]);
  assert.ok(found("housing appliances").includes(heater));
  assert.deepEqual(found("heater sewer"), []);
  assert.ok(found("int").includes("dwellings-with-internet"));
});

test("everyday words find the household and service indicators", () => {
  for (const [query, id] of [
    ["trash", "dwellings-with-garbage-collection"],
    ["internet", "dwellings-with-internet"],
    ["laptop", "dwellings-with-computer"],
    ["sewer", "dwellings-with-sewer"],
    ["rent", "dwellings-on-rented-lot"],
    ["women", "households-headed-by-women"],
    ["alone", "one-person-households"],
    ["motorcycle", "dwellings-with-motorcycle"],
  ]) {
    assert.ok(found(query).includes(id), `${query} finds ${id}`);
  }
});

test("an empty search lists every indicator once, under its area type", () => {
  assert.deepEqual(
    index.geographies.flatMap(({ id }) => found("", id)).toSorted(),
    entries.map(({ id }) => id).toSorted(),
  );
});

test("everyday words find the segment indicators", () => {
  for (const [query, id] of [
    ["pharmacy", "businesses-pharmacies"],
    ["grocery", "businesses-grocery-shops"],
    ["bakery", "businesses-bakeries"],
    ["bank", "businesses-banks-payments"],
    ["density", "occupied-dwelling-density"],
    ["socioeconomic", "socioeconomic-level"],
  ]) {
    assert.ok(found(query, "asuncion-segment").includes(id), `${query} finds ${id}`);
  }
});

test("only long themes close their groups", () => {
  for (const { count, groups } of search("")) {
    const closed = groups.filter(({ collapsible }) => collapsible);
    if (count <= LONG_THEME) {
      assert.equal(closed.length, 0);
    } else {
      assert.ok(closed.length > 0);
    }
    assert.ok(closed.every((group) => group.label && group.entries.length > 1));
  }
});
