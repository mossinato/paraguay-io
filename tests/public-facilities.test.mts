import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";

import { MAP_LAYERS } from "../src/lib/layers.ts";
import {
  FACILITY_LAYERS,
  formatFacilityPopupHtml,
} from "../src/lib/public-facilities.ts";

test("the 2012 locations are in the sidebar, start off, and say their year", () => {
  for (const { id, dataUrl } of FACILITY_LAYERS) {
    const layer = MAP_LAYERS.find((item) => item.id === id);
    assert.ok(layer);
    assert.ok(!layer.defaultVisible);
    assert.match(layer.note ?? "", /INE 2012/);
    assert.ok(existsSync(join(import.meta.dirname, "../public", dataUrl)));
  }
});

test("the popup shows today's district, and the older one only if it differs", () => {
  const place = {
    name: "ESCUELA <b>",
    district_name: "Yby Pytá",
    department_name: "Canindeyú",
  };
  const html = formatFacilityPopupHtml("ine-schools-2012", place);
  assert.match(html, /School in 2012/);
  assert.match(html, /ESCUELA &lt;b&gt;/);
  assert.match(html, /Yby Pytá, Canindeyú/);
  assert.match(html, /INE Cartografía Digital 2012/);
  assert.doesNotMatch(html, /2012 file/);
  assert.match(
    formatFacilityPopupHtml("ine-schools-2012", {
      ...place,
      district_2012: "Villa Ygatimí",
    }),
    /District in the 2012 file:<\/span> Villa Ygatimí/,
  );
});

test("a withheld name is explained", () => {
  assert.match(
    formatFacilityPopupHtml("ine-health-2012", { district_name: "Luque" }),
    /name not shown/,
  );
});
