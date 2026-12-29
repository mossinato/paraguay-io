import type { ExpressionSpecification } from "maplibre-gl";

export const ROAD_NETWORK_LAYER_ID = "road-network";

export type RoadSurfaceLegendItem = {
  surface: "Tierra" | "Empedrado" | "Asfalto";
  label: string;
  color: string;
  dashArray: readonly [number, number] | null;
};

/** English labels for the three requested INE `surface` values. */
export const ROAD_SURFACE_LEGEND_ITEMS: readonly RoadSurfaceLegendItem[] = [
  {
    surface: "Tierra",
    label: "Dirt",
    color: "#b45309",
    dashArray: [4.2, 2.8],
  },
  {
    surface: "Empedrado",
    label: "Cobblestone",
    color: "#6d28d9",
    dashArray: [2.4, 2.0],
  },
  {
    surface: "Asfalto",
    label: "Asphalt",
    color: "#1c1917",
    dashArray: null,
  },
] as const;

export const ROAD_SURFACE_OTHER_COLOR = "#64748b";

const ROAD_SURFACE_OTHER_DASH: readonly [number, number] = [1, 0];

export function roadSurfaceColorExpression(): ExpressionSpecification {
  return [
    "match",
    ["get", "surface"],
    "Tierra",
    ROAD_SURFACE_LEGEND_ITEMS[0].color,
    "Empedrado",
    ROAD_SURFACE_LEGEND_ITEMS[1].color,
    "Asfalto",
    ROAD_SURFACE_LEGEND_ITEMS[2].color,
    ROAD_SURFACE_OTHER_COLOR,
  ];
}

export function roadSurfaceDashExpression(): ExpressionSpecification {
  return [
    "match",
    ["get", "surface"],
    "Tierra",
    ["literal", [...ROAD_SURFACE_LEGEND_ITEMS[0].dashArray!]],
    "Empedrado",
    ["literal", [...ROAD_SURFACE_LEGEND_ITEMS[1].dashArray!]],
    "Asfalto",
    ["literal", [...ROAD_SURFACE_OTHER_DASH]],
    ["literal", [...ROAD_SURFACE_OTHER_DASH]],
  ];
}
