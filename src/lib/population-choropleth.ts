import type {
  DataDrivenPropertyValueSpecification,
  ExpressionSpecification,
} from "maplibre-gl";

import { escapeHtml } from "@/lib/indicators/choropleth";

export const POPULATION_DEPARTMENTS_LAYER_ID = "population-departments";
export const POPULATION_DISTRICTS_LAYER_ID = "population-districts";
export const POPULATION_CLICK_LAYER_IDS = [
  `${POPULATION_DEPARTMENTS_LAYER_ID}-fill`,
  `${POPULATION_DISTRICTS_LAYER_ID}-fill`,
  `${POPULATION_DISTRICTS_LAYER_ID}-points`,
] as const;

/** Stepped breaks (residents per km²) from rural departments to Asunción. */
export const DENSITY_BREAKS = [1, 5, 15, 50, 150, 400, 1000, 2500, 6000] as const;

export const DENSITY_COLORS = [
  "#fff7ec",
  "#fee8c8",
  "#fdd49e",
  "#fdbb84",
  "#fc8d59",
  "#ef6548",
  "#d7301f",
  "#b30000",
  "#7f0000",
  "#4a0000",
] as const;

export const POINT_POPULATION_BREAKS = [3000, 6000, 9000, 12000] as const;

export const POINT_POPULATION_COLORS = [
  "#fee8c8",
  "#fdbb84",
  "#ef6548",
  "#b30000",
  "#4a0000",
] as const;

export function populationSubLayerIds(layerId: string): string[] {
  if (layerId === POPULATION_DEPARTMENTS_LAYER_ID) {
    return [`${layerId}-fill`, `${layerId}-outline`];
  }
  if (layerId === POPULATION_DISTRICTS_LAYER_ID) {
    return [
      `${layerId}-fill`,
      `${layerId}-outline`,
      `${layerId}-points`,
    ];
  }
  return [layerId];
}

export function isPopulationLayerId(layerId: string): boolean {
  return (
    layerId === POPULATION_DEPARTMENTS_LAYER_ID ||
    layerId === POPULATION_DISTRICTS_LAYER_ID
  );
}

export function densityFillColorExpression(): ExpressionSpecification {
  const stops: (number | string)[] = [];
  for (let i = 0; i < DENSITY_BREAKS.length; i += 1) {
    stops.push(DENSITY_BREAKS[i], DENSITY_COLORS[i + 1]);
  }
  return [
    "step",
    ["coalesce", ["get", "population_density_per_km2"], 0],
    DENSITY_COLORS[0],
    ...stops,
  ];
}

export function pointPopulationColorExpression(): DataDrivenPropertyValueSpecification<string> {
  return [
    "step",
    ["get", "population_total"],
    POINT_POPULATION_COLORS[0],
    POINT_POPULATION_BREAKS[0],
    POINT_POPULATION_COLORS[1],
    POINT_POPULATION_BREAKS[1],
    POINT_POPULATION_COLORS[2],
    POINT_POPULATION_BREAKS[2],
    POINT_POPULATION_COLORS[3],
    POINT_POPULATION_BREAKS[3],
    POINT_POPULATION_COLORS[4],
  ];
}

export function pointPopulationRadiusExpression(): DataDrivenPropertyValueSpecification<number> {
  return [
    "step",
    ["get", "population_total"],
    6,
    4000,
    8,
    7000,
    10,
    10000,
    12,
  ];
}

const numberFormatter = new Intl.NumberFormat("en-US");
const densityFormatter = new Intl.NumberFormat("en-US", {
  maximumFractionDigits: 2,
});

type PopulationProperties = GeoJSON.GeoJsonProperties;

export function formatPopulationPopupHtml(
  properties: PopulationProperties,
): string {
  if (!properties) {
    return "<p>No data</p>";
  }

  const departmentName = String(properties.department_name ?? "—");
  const districtName = properties.district_name;
  const total = properties.population_total;
  const density = properties.population_density_per_km2;
  const censusYear = properties.census_year;
  const urban = properties.population_urban;
  const rural = properties.population_rural;

  const label = 'style="color:#71717a"';
  const row = 'style="margin:0.35rem 0;font-size:0.875rem;line-height:1.35"';
  const rows: string[] = [];
  rows.push(
    `<p style="margin:0;font-weight:600;font-size:0.9375rem">${escapeHtml(departmentName)}</p>`,
  );
  if (districtName != null && String(districtName).length > 0) {
    rows.push(
      `<p style="margin:0.15rem 0 0;font-size:0.875rem;color:#3f3f46">${escapeHtml(String(districtName))}</p>`,
    );
  }
  if (typeof total === "number") {
    rows.push(
      `<p ${row}><span ${label}>Population:</span> ${numberFormatter.format(total)}</p>`,
    );
  }
  if (density != null && typeof density === "number") {
    rows.push(
      `<p ${row}><span ${label}>Density:</span> ${densityFormatter.format(density)} per km²</p>`,
    );
  } else {
    rows.push(
      `<p ${row}><span ${label}>Density:</span> Not available (no INE district polygon)</p>`,
    );
  }
  if (typeof censusYear === "number") {
    rows.push(
      `<p ${row}><span ${label}>Census year:</span> ${censusYear}</p>`,
    );
  }
  if (typeof urban === "number" || typeof rural === "number") {
    const urbanText =
      typeof urban === "number" ? numberFormatter.format(urban) : "—";
    const ruralText =
      typeof rural === "number" ? numberFormatter.format(rural) : "—";
    rows.push(
      `<p ${row}><span ${label}>Urban / rural:</span> ${urbanText} / ${ruralText}</p>`,
    );
  }

  return rows.join("");
}

export function featureCollectionBounds(
  collection: GeoJSON.FeatureCollection,
): [[number, number], [number, number]] | null {
  let minLng = Infinity;
  let minLat = Infinity;
  let maxLng = -Infinity;
  let maxLat = -Infinity;

  const extendCoords = (coords: unknown): void => {
    if (!Array.isArray(coords)) {
      return;
    }
    if (coords.length >= 2 && typeof coords[0] === "number") {
      const lng = coords[0];
      const lat = coords[1];
      minLng = Math.min(minLng, lng);
      maxLng = Math.max(maxLng, lng);
      minLat = Math.min(minLat, lat);
      maxLat = Math.max(maxLat, lat);
      return;
    }
    for (const part of coords) {
      extendCoords(part);
    }
  };

  for (const feature of collection.features) {
    const geometry = feature.geometry;
    if (geometry && "coordinates" in geometry) {
      extendCoords(geometry.coordinates);
    }
  }

  if (!Number.isFinite(minLng)) {
    return null;
  }

  return [
    [minLng, minLat],
    [maxLng, maxLat],
  ];
}