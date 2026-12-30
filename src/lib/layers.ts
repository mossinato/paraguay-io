import { FACILITY_LAYERS } from "./public-facilities.ts";

export type MapLayerKind = "fill" | "line" | "circle" | "raster" | "vector";

export type MapLayerDefinition = {
  id: string;
  label: string;
  kind: MapLayerKind;
  dataUrl?: string;
  fillColor?: string;
  fillOpacity?: number;
  defaultVisible?: boolean;
  /** Source and year, shown under the sidebar label. */
  note?: string;
  /** Point color, shown in the sidebar where several point layers can be mixed. */
  swatch?: string;
};

const INE_CARTOGRAPHY_NOTE = "National · INE Cartografía Digital 2022";

/** National reference layers, drawn by `cartography-layers.ts`. All start off. */
export const CARTOGRAPHY_LAYERS = [
  {
    id: "ine-districts",
    label: "District boundaries",
    kind: "vector",
    dataUrl: "/data/paraguay/cartography/districts.pmtiles",
    note: INE_CARTOGRAPHY_NOTE,
  },
  {
    id: "ine-district-cities",
    label: "District cities",
    kind: "vector",
    dataUrl: "/data/paraguay/cartography/district-cities.geojson",
    note: INE_CARTOGRAPHY_NOTE,
  },
  {
    id: "ine-barrios",
    label: "Barrios and localities",
    kind: "vector",
    dataUrl: "/data/paraguay/cartography/barrios.pmtiles",
    note: INE_CARTOGRAPHY_NOTE,
  },
  {
    id: "ine-census-blocks",
    label: "Census blocks",
    kind: "vector",
    dataUrl: "/data/paraguay/cartography/census-blocks.pmtiles",
    note: `${INE_CARTOGRAPHY_NOTE}. Outlines only, visible at city zoom.`,
  },
  {
    id: "ine-main-roads",
    label: "Main roads",
    kind: "vector",
    dataUrl: "/data/paraguay/cartography/main-roads.pmtiles",
    note: INE_CARTOGRAPHY_NOTE,
  },
  {
    id: "ine-indigenous-communities",
    label: "Indigenous communities",
    kind: "vector",
    dataUrl: "/data/paraguay/cartography/indigenous-communities.pmtiles",
    note: "National · INE Censo 2022. Approximate limits, no legal standing. INE: for statistical use only.",
  },
  ...FACILITY_LAYERS.map((layer) => ({
    ...layer,
    kind: "vector" as const,
    note: "National · INE 2012. Dated: places may have moved or closed.",
  })),
] as const satisfies readonly MapLayerDefinition[];

export type CartographyLayerId = (typeof CARTOGRAPHY_LAYERS)[number]["id"];

export const MAP_LAYERS: readonly MapLayerDefinition[] = [
  {
    id: "flood-2026-12",
    label: "December 2026 flood",
    kind: "fill",
    dataUrl: "/data/flood_2026_12.geojson",
    fillColor: "#1d4ed8",
    fillOpacity: 0.4,
    defaultVisible: true,
  },
  {
    id: "satellite-imagery",
    label: "Satellite imagery",
    kind: "raster",
    defaultVisible: false,
  },
  {
    id: "city-boundary",
    label: "City boundary",
    kind: "line",
    dataUrl: "/data/asuncion/city-boundary.geojson",
    defaultVisible: true,
  },
  {
    id: "neighborhoods",
    label: "Neighborhoods",
    kind: "fill",
    dataUrl: "/data/asuncion/neighborhoods.geojson",
    fillColor: "#0f766e",
    fillOpacity: 0.22,
  },
  {
    id: "population-departments",
    label: "Population by department",
    kind: "fill",
    dataUrl: "/data/paraguay/population_departments.geojson",
    defaultVisible: false,
  },
  {
    id: "population-districts",
    label: "Population by district",
    kind: "fill",
    dataUrl: "/data/paraguay/population_districts.geojson",
    defaultVisible: false,
  },
  {
    id: "poi-commercial",
    label: "Commercial POIs",
    kind: "vector",
    note: "Businesses in Asunción · INE Census 2022",
  },
  {
    id: "occupied-dwellings",
    label: "Occupied dwellings",
    kind: "vector",
    note: "Asunción, street level only · INE Census 2022",
  },
  { id: "competitors", label: "Competitors", kind: "circle" },
  {
    id: "road-network",
    label: "Road network",
    kind: "line",
    dataUrl: "/data/asuncion/road-network.geojson",
  },
  { id: "accessibility", label: "Accessibility", kind: "fill" },
  { id: "opportunity-score", label: "Opportunity score", kind: "fill" },
  ...CARTOGRAPHY_LAYERS,
] as const;

export type LayerVisibility = Record<string, boolean>;

export function defaultLayerVisibility(): LayerVisibility {
  return Object.fromEntries(
    MAP_LAYERS.map((layer) => [layer.id, Boolean(layer.defaultVisible)]),
  );
}

