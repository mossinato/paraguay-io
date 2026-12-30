import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";

import { featureFilter } from "@maplibre/maplibre-gl-style-spec";

import { MAP_LAYERS } from "../src/lib/layers.ts";
import {
  ALL_BUSINESSES,
  POINT_LAYER_IDS,
  SECTOR_COLORS,
  businessDetails,
  businessFilterExpression,
  countBusinesses,
  pointsMetaSchema,
} from "../src/lib/point-layers.ts";

const meta = pointsMetaSchema.parse(
  JSON.parse(
    readFileSync(
      join(import.meta.dirname, "../public/data/asuncion/points.meta.json"),
      "utf8",
    ),
  ),
);

test("both point layers are in the sidebar and start off", () => {
  for (const id of POINT_LAYER_IDS) {
    const layer = MAP_LAYERS.find((item) => item.id === id);
    assert.ok(layer);
    assert.ok(!layer.defaultVisible);
  }
});

test("the filter counts add up", () => {
  const { count, sectors, groups } = meta.businesses;
  const total = (values: number[]) => values.reduce((sum, value) => sum + value, 0);
  assert.equal(countBusinesses(meta, ALL_BUSINESSES), count);
  assert.equal(
    total(sectors.map(({ id }) => countBusinesses(meta, { sector: id, group: null }))),
    count,
  );
  assert.equal(
    total(groups.map(({ id }) => countBusinesses(meta, { sector: null, group: id }))),
    count,
  );
  assert.deepEqual(sectors.map(({ id }) => id).sort(), Object.keys(SECTOR_COLORS).sort());
});

test("the map filter combines sector and activity group", () => {
  const matches = (sector: string | null, group: string | null) =>
    featureFilter(businessFilterExpression({ sector, group }), "layers[0].filter").filter(
      { zoom: 14 },
      { type: 1, properties: { sector: "commerce", group: "pharmacies" } } as never,
    );
  assert.equal(matches(null, null), true);
  assert.equal(matches("commerce", null), true);
  assert.equal(matches("commerce", "pharmacies"), true);
  assert.equal(matches("services", "pharmacies"), false);
  assert.equal(matches(null, "bakeries"), false);
});

test("the popup shows sector and activity, and says when a text is withheld", () => {
  assert.deepEqual(
    businessDetails(
      { sector: "commerce", group: "pharmacies", activity: "FARMACIA" },
      meta,
    ),
    { sector: "Commerce", activity: "Farmacia", group: "Pharmacies" },
  );
  const withheld = businessDetails({ sector: "services", group: "other" }, meta);
  assert.match(withheld.activity, /Not shown/);
  assert.equal(withheld.group, null);
});
