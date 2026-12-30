import assert from "node:assert/strict";
import { readFileSync, readdirSync, existsSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";

import { createExpression } from "@maplibre/maplibre-gl-style-spec";

import {
  NO_DATA_CLASS,
  NO_DATA_COLOR,
  areaColorExpression,
  areaFromProperties,
  areaOpacityExpression,
  classColors,
  classIndexOf,
  classLabels,
  classifyAreas,
  formatIndicatorValue,
  formatValue,
  hasWholeValues,
  indicatorPopupHtml,
  legendLabels,
  unreliableAreas,
} from "../src/lib/indicators/choropleth.ts";
import {
  indicatorIndexSchema,
  indicatorSchema,
  type Indicator,
  type IndicatorGeography,
} from "../src/lib/indicators/schema.ts";

const DATA = join(import.meta.dirname, "../public/data");
const readJson = (path: string): unknown =>
  JSON.parse(readFileSync(path, "utf8"));

const regions = readdirSync(DATA)
  .map((region) => join(DATA, region, "indicators"))
  .filter((directory) => existsSync(join(directory, "index.json")));

function evaluate(expression: unknown, properties: object): unknown {
  const parsed = createExpression(expression, "fill-color");
  assert.equal(parsed.result, "success", JSON.stringify(parsed.value));
  if (parsed.result !== "success") {
    return undefined;
  }
  return parsed.value.evaluate(
    { zoom: 5 },
    { type: "Polygon", properties: { ...properties } },
  );
}

const asuncion = join(DATA, "asuncion/indicators");
const poverty = indicatorSchema.parse(
  readJson(join(asuncion, "values/neighborhood/monetary-poverty-rate.json")),
);
const neighborhoods = indicatorIndexSchema
  .parse(readJson(join(asuncion, "index.json")))
  .geographies.find(({ id }) => id === "asuncion-neighborhood")!;

const districts: IndicatorGeography = {
  ...neighborhoods,
  id: "paraguay-district",
  level: "district",
  code_properties: ["department_code", "district_code"],
  name_property: "district_name",
  parent_name_property: "department_name",
  area_names: null,
};
const districtIndicator: Indicator = {
  ...poverty,
  basis: "census",
  classification: { breaks: [10, 20] },
  values: { "0101": 5, "0102": 10, "0103": null, "1101": 25 },
  missing: { "0103": "not_published" },
  intervals: undefined,
  details: undefined,
  reference: null,
};

for (const directory of regions) {
  test(`published files match the schema: ${directory.split("/").at(-2)}`, () => {
    const index = indicatorIndexSchema.parse(
      readJson(join(directory, "index.json")),
    );
    for (const { id, path } of index.indicators) {
      const indicator = indicatorSchema.parse(readJson(join(directory, path)));
      assert.equal(indicator.id, id);
      assert.ok(
        classColors("blue", indicator.classification.breaks.length + 1).length >
          1,
      );
    }
  });
}

test("a value equal to a break belongs to the higher class", () => {
  assert.equal(classIndexOf(9.99, [10, 20]), 0);
  assert.equal(classIndexOf(10, [10, 20]), 1);
  assert.equal(classIndexOf(20, [10, 20]), 2);
  assert.equal(classIndexOf(0, [10, 20]), 0);
  assert.equal(classIndexOf(null, [10, 20]), NO_DATA_CLASS);
});

test("each class has its own color", () => {
  for (let count = 2; count <= 7; count += 1) {
    assert.equal(new Set(classColors("purple", count)).size, count);
  }
});

test("colors join on a code made of several properties", () => {
  const classes = classifyAreas(districtIndicator);
  const colors = classColors("blue", 3);
  const paint = areaColorExpression(districts, classes, colors);
  const color = (department_code: string, district_code: string) =>
    evaluate(paint, { department_code, district_code });
  assert.equal(color("01", "01"), colors[0]);
  assert.equal(color("01", "02"), colors[1]);
  assert.equal(color("11", "01"), colors[2]);
  assert.equal(color("01", "03"), NO_DATA_COLOR);
  assert.equal(color("99", "99"), NO_DATA_COLOR);
});

test("every neighborhood boundary gets the color of its value", () => {
  const boundary = readJson(
    join(DATA, "asuncion/neighborhoods.geojson"),
  ) as GeoJSON.FeatureCollection;
  const classes = classifyAreas(poverty);
  const colors = classColors(
    "purple",
    poverty.classification.breaks.length + 1,
  );
  const paint = areaColorExpression(neighborhoods, classes, colors);
  for (const { properties } of boundary.features) {
    const value = poverty.values[properties!.clave_bar];
    const expected =
      value === null
        ? NO_DATA_COLOR
        : colors[classIndexOf(value, poverty.classification.breaks)];
    assert.equal(evaluate(paint, properties!), expected);
  }
  assert.deepEqual(classes.noData, ["00001064"]);
});

test("the legend filter dims the other classes", () => {
  const classes = classifyAreas(districtIndicator);
  const opacity = areaOpacityExpression(districts, classes, NO_DATA_CLASS);
  assert.ok(Array.isArray(opacity));
  assert.deepEqual(opacity[2], ["0103"]);
  assert.equal(typeof areaOpacityExpression(districts, classes, null), "number");
});

test("small values are not shown as zero", () => {
  const percent = { decimals: 1, unit_suffix: "%" };
  assert.equal(formatValue(0.03, percent), "<0.1%");
  assert.equal(formatValue(0, percent), "0.0%");
  assert.equal(formatValue(1234.56, percent), "1,234.6%");
  assert.deepEqual(classLabels([5, 15], "%"), [
    "Under 5%",
    "5 to 15%",
    "15% or more",
  ]);
});

test("classes of whole values do not share a limit", () => {
  assert.deepEqual(classLabels([31, 34, 35, 37], " years", true), [
    "Under 31",
    "31 to 33",
    "34",
    "35 to 36",
    "37 or more",
  ]);
  const medianAge = indicatorSchema.parse(
    readJson(join(asuncion, "values/neighborhood/median-age.json")),
  );
  assert.equal(hasWholeValues(medianAge), true);
  assert.equal(hasWholeValues(poverty), false);
});

test("the popup shows the estimate, its limits, source, and year", () => {
  const area = areaFromProperties(
    { clave_bar: "00001026", name: "BANCO SAN MIGUEL" },
    neighborhoods,
  );
  const html = indicatorPopupHtml(area, poverty, {});
  assert.match(html, /Banco San Miguel/);
  assert.match(html, /42\.53%/);
  assert.match(html, /Confidence limits:<\/span> 33\.36% to 51\.71%/);
  assert.match(html, /Estimate, 2022\. INE/);
  assert.doesNotMatch(html, /read it as 0%/);
});

test("the popup explains a lower limit below zero", () => {
  const recoleta = { code: "00001041", name: "Recoleta", parent: null };
  const html = indicatorPopupHtml(recoleta, poverty, {});
  assert.match(html, /-0\.15% to 0\.43%/);
  assert.match(html, /read it as 0%/);
});

test("the flag sits under the popup row it is about", () => {
  const read = (id: string) =>
    indicatorSchema.parse(
      readJson(join(asuncion, `values/neighborhood/${id}.json`)),
    );
  const popup = (code: string, id: string) =>
    indicatorPopupHtml({ code, name: "A", parent: null }, read(id), {});
  const flag = "Low reliability: fewer than 50 poor residents (our estimate)";
  // San Blás has 41 poor residents, Banco San Miguel more than 50, Manorá none.
  for (const id of ["ipm-incidence", "ipm-index", "ipm-intensity"]) {
    assert.ok(popup("00001066", id).includes(flag), id);
    assert.ok(!popup("00001026", id).includes(flag), id);
    assert.ok(!popup("00001058", id).includes(flag), id);
  }
  const rate = popup("00001066", "ipm-incidence");
  assert.ok(rate.indexOf("Average intensity") < rate.indexOf(flag));
  assert.ok(rate.indexOf(flag) < rate.indexOf("IPM (H × A)"));
  assert.equal(unreliableAreas(read("ipm-intensity")).length, 35);
});

test("the popup of an area without a value gives the reason, not zero", () => {
  const area = areaFromProperties(
    { clave_bar: "00001064", name: "ÑU GUASU" },
    neighborhoods,
  );
  const html = indicatorPopupHtml(area, poverty, {
    uninhabited: "No resident population",
  });
  assert.match(html, /No data/);
  assert.match(html, /No resident population/);
  assert.doesNotMatch(html, /<strong/);
});

test("areas above the reliability limit are flagged", () => {
  const measure = (values: Indicator["values"]) => [
    {
      id: "cv",
      label: "Coefficient of variation",
      unit: "percent",
      unit_suffix: "%",
      decimals: 1,
      values,
    },
  ];
  const survey: Indicator = {
    ...districtIndicator,
    basis: "survey_estimate",
    reliability: { detail: "cv", limit: 20, label: "Low reliability <20%" },
    details: measure({ "0101": 20, "0102": 20.1, "0103": null, "1101": 92 }),
  };
  assert.deepEqual(unreliableAreas(survey).sort(), ["0102", "1101"]);
  assert.deepEqual(unreliableAreas(districtIndicator), []);

  const html = (code: string) =>
    indicatorPopupHtml({ code, name: "A", parent: null }, survey, {});
  assert.match(html("0102"), /Low reliability &lt;20%/);
  assert.doesNotMatch(html("0101"), /Low reliability/);
  assert.doesNotMatch(html("0103"), /Low reliability/);
});

test("the popup escapes names and shows the parent area", () => {
  const area = areaFromProperties(
    {
      department_code: "01",
      district_code: "01",
      district_name: "<b>A</b>",
      department_name: "Concepción",
    },
    districts,
  );
  assert.equal(area.code, "0101");
  const html = indicatorPopupHtml(area, districtIndicator, {});
  assert.match(html, /&lt;b&gt;A/);
  assert.match(html, /Concepción/);
});

test("the popup explains an area whose boundary changed, with or without a value", () => {
  const businesses = indicatorSchema.parse(
    readJson(join(DATA, "paraguay/indicators/values/district/businesses-2010.json")),
  );
  const popup = (code: string) =>
    indicatorPopupHtml({ code, name: "X", parent: null }, businesses, {
      not_listed: "Not a separate district in this source",
    });
  assert.match(popup("0112"), /No data/);
  assert.match(popup("0112"), /Its area was counted in Horqueta/);
  assert.match(popup("0103"), /covers a larger area, with land now in Arroyito/);
  assert.match(popup("0103"), /Reference year 2010/);
  assert.doesNotMatch(popup("1101"), /area was|larger area/);
  assert.match(popup("1412"), /Its area was counted in Corpus Christi and Villa Curuguaty/);
  assert.doesNotMatch(popup("1412"), /Katuet/);
  assert.match(popup("1416"), /Nueva Esperanza/);
  assert.doesNotMatch(popup("1416"), /Katuet/);
  assert.doesNotMatch(popup("1408"), /larger area|Ybyraroban/);
});

test("the popup shows the note of the area and of an approximate position", () => {
  const geography: IndicatorGeography = {
    ...districts,
    point_areas: {
      codes: ["0102"],
      legend: "Circles are approximate.",
      popup: "The position is approximate.",
    },
  };
  const indicator: Indicator = {
    ...districtIndicator,
    area_notes: { "0101": "Misprinted <here>." },
  };
  const html = (district_code: string) =>
    indicatorPopupHtml(
      areaFromProperties(
        { department_code: "01", district_code, district_name: "A" },
        geography,
      ),
      indicator,
      {},
    );
  assert.match(html("01"), /Misprinted &lt;here&gt;\./);
  assert.doesNotMatch(html("01"), /approximate/);
  assert.match(html("02"), /The position is approximate\./);
  assert.doesNotMatch(html("02"), /Misprinted/);
});

const level = indicatorSchema.parse(
  readJson(join(asuncion, "values/segment/socioeconomic-level.json")),
);
const segments = indicatorIndexSchema
  .parse(readJson(join(asuncion, "index.json")))
  .geographies.find(({ id }) => id === "asuncion-segment")!;

test("every census segment gets the color of its level", () => {
  const boundary = readJson(
    join(DATA, "asuncion/census-segments.geojson"),
  ) as GeoJSON.FeatureCollection;
  const colors = classColors("teal", 4);
  const paint = areaColorExpression(segments, classifyAreas(level), colors);
  assert.equal(boundary.features.length, 1480);
  for (const { properties } of boundary.features) {
    const value = level.values[properties!.segment_id]!;
    assert.equal(evaluate(paint, properties!), colors[value - 1]);
  }
});

test("a level shows its name, never its number", () => {
  assert.deepEqual(legendLabels(level), [
    "Low",
    "Lower middle",
    "Upper middle",
    "High",
  ]);
  assert.equal(formatIndicatorValue(1, level), "Low");
  assert.equal(formatIndicatorValue(4, level), "High");
});

test("the segment popup shows the warning and says whose id it is", () => {
  const [code] = Object.keys(level.values);
  const area = areaFromProperties(
    { segment_id: code, name: "Census segment", neighborhood: "Sajonia" },
    segments,
  );
  const html = indicatorPopupHtml(area, level, {}, segments.code_note);
  assert.match(html, /Sajonia/);
  assert.match(html, /relative to Asunción/);
  assert.match(html, /not income/);
  assert.ok(html.includes(`${code} (Paraguay-io id, not an INE code)`));
});

test("popups show the key notes, and an area note only for its area", () => {
  const dwellings = indicatorSchema.parse(
    readJson(join(asuncion, "values/segment/occupied-dwellings.json")),
  );
  const popup = (code: string) =>
    indicatorPopupHtml({ code, name: "Census segment", parent: null }, dwellings, {});
  const [explained] = Object.keys(dwellings.area_notes!);
  const other = Object.keys(dwellings.values).find((code) => code !== explained)!;
  assert.match(popup(explained), /There are no totals for Ñu Guasú/);
  assert.doesNotMatch(popup(other), /There are no totals/);
  for (const code of [explained, other]) {
    assert.match(popup(code), /approximate locations/);
  }
});

test("classes need one label each", () => {
  const broken = {
    ...level,
    classification: { breaks: [2, 3, 4], labels: ["Low", "High"] },
  };
  assert.equal(indicatorSchema.safeParse(broken).success, false);
});
