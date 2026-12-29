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
};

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
] as const;

export type LayerVisibility = Record<string, boolean>;

export function defaultLayerVisibility(): LayerVisibility {
  return Object.fromEntries(
    MAP_LAYERS.map((layer) => [layer.id, Boolean(layer.defaultVisible)]),
  );
}

