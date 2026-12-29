import type { ExpressionSpecification } from "maplibre-gl";

export const ROAD_NETWORK_LAYER_ID = "road-network";
export const ROAD_NETWORK_CASING_LAYER_ID = "road-network-casing";

export const ROAD_LINE_WIDTH = 1.7;
export const ROAD_CASING_WIDTH = 3.7;

type RoadSurfaceStyle = {
  label: string;
  color: string;
  /** Dash and gap in line widths, or null for a solid line. */
  dashArray: readonly [number, number] | null;
};

/** Styles keyed by the published INE `surface` value. */
const ROAD_SURFACE_STYLES: Readonly<Record<string, RoadSurfaceStyle>> = {
  Tierra: { label: "Dirt", color: "#b45309", dashArray: [4.2, 2.8] },
  Empedrado: { label: "Cobblestone", color: "#6d28d9", dashArray: [2.4, 2.0] },
  Asfalto: { label: "Asphalt", color: "#1c1917", dashArray: null },
};

/** Hormigón, Ripio, Vía Férrea, and Adoquinado. */
const OTHER_SURFACES_STYLE: RoadSurfaceStyle = {
  label: "Other surfaces",
  color: "#64748b",
  dashArray: null,
};

export const ROAD_SURFACE_LEGEND_ITEMS: readonly RoadSurfaceStyle[] = [
  ...Object.values(ROAD_SURFACE_STYLES),
  OTHER_SURFACES_STYLE,
];

function matchSurface<T>(
  output: (style: RoadSurfaceStyle) => T,
): ExpressionSpecification {
  return [
    "match",
    ["get", "surface"],
    ...Object.entries(ROAD_SURFACE_STYLES).flatMap(([surface, style]) => [
      surface,
      output(style),
    ]),
    output(OTHER_SURFACES_STYLE),
  ] as unknown as ExpressionSpecification;
}

export function roadSurfaceColorExpression(): ExpressionSpecification {
  return matchSurface(({ color }) => color);
}

export function roadSurfaceDashExpression(): ExpressionSpecification {
  return matchSurface(({ dashArray }) => ["literal", dashArray ?? [1, 0]]);
}
