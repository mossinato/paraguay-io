import type { LayerSpecification } from "maplibre-gl";

import { escapeHtml } from "./indicators/choropleth.ts";

/** INE's 2012 locations, built by scripts/export_public_facilities.py. */
export const FACILITY_LAYERS = [
  {
    id: "ine-health-2012",
    label: "Health facilities",
    dataUrl: "/data/paraguay/cartography/health-facilities-2012.pmtiles",
    swatch: "#dc2626",
  },
  {
    id: "ine-schools-2012",
    label: "Schools",
    dataUrl: "/data/paraguay/cartography/schools-2012.pmtiles",
    swatch: "#ca8a04",
  },
  {
    id: "ine-police-2012",
    label: "Police stations",
    dataUrl: "/data/paraguay/cartography/police-stations-2012.pmtiles",
    swatch: "#1e3a8a",
  },
] as const;

export type FacilityLayerId = (typeof FACILITY_LAYERS)[number]["id"];

const SOURCE_LAYERS: Record<FacilityLayerId, string> = {
  "ine-health-2012": "health_facilities",
  "ine-schools-2012": "schools",
  "ine-police-2012": "police_stations",
};

const KINDS: Record<FacilityLayerId, string> = {
  "ine-health-2012": "Health facility",
  "ine-schools-2012": "School",
  "ine-police-2012": "Police station",
};

export const FACILITIES_ATTRIBUTION =
  '<a href="https://www.ine.gov.py/microdato/cartografia-digital-2012-locales-de-salud-policiales-y-educacion" target="_blank" rel="noreferrer">INE Cartografía Digital 2012</a>';

/** Style layers share the id of their map layer, because each has only one. */
export const FACILITY_LAYER_IDS: FacilityLayerId[] = FACILITY_LAYERS.map(
  ({ id }) => id,
);

type CircleLayer = Extract<LayerSpecification, { type: "circle" }>;

export function facilityStyleLayers(id: FacilityLayerId): readonly CircleLayer[] {
  const { swatch } = FACILITY_LAYERS.find((layer) => layer.id === id)!;
  return [
    {
      id,
      type: "circle",
      source: id,
      "source-layer": SOURCE_LAYERS[id],
      paint: {
        "circle-color": swatch,
        "circle-radius": ["interpolate", ["linear"], ["zoom"], 5, 1.2, 9, 2.5, 13, 5, 17, 8],
        "circle-stroke-color": "#ffffff",
        "circle-stroke-width": ["interpolate", ["linear"], ["zoom"], 8, 0, 11, 1],
      },
    },
  ];
}

export function formatFacilityPopupHtml(
  layerId: string,
  properties: GeoJSON.GeoJsonProperties,
): string {
  const text = (key: string): string => escapeHtml(String(properties?.[key] ?? "—"));
  const kind = KINDS[layerId as FacilityLayerId] ?? "Public facility";
  const row = 'style="margin:0.35rem 0;font-size:0.875rem;line-height:1.35"';
  const label = 'style="color:#71717a"';
  const note = 'style="margin:0.35rem 0 0;font-size:0.75rem;line-height:1.35;color:#52525b"';
  const name = properties?.name
    ? text("name")
    : "Private clinic (name not shown, because it may be a person's)";

  return [
    `<p style="margin:0;padding-right:1rem;font-weight:600;font-size:0.9375rem">${name}</p>`,
    `<p style="margin:0.15rem 0 0;font-size:0.875rem;color:#3f3f46">${kind} in 2012</p>`,
    `<p ${row}><span ${label}>District today:</span> ${text("district_name")}, ${text("department_name")}</p>`,
    properties?.district_2012
      ? `<p ${row}><span ${label}>District in the 2012 file:</span> ${text("district_2012")}</p>`
      : "",
    `<p ${row}><span ${label}>Source:</span> ${FACILITIES_ATTRIBUTION}</p>`,
    `<p ${note}>It may have moved, closed, or changed its name since 2012.</p>`,
  ].join("");
}
