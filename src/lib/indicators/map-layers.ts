import type {
  ExpressionSpecification,
  FilterSpecification,
  LayerSpecification,
  Map as MapLibreMap,
  SourceSpecification,
} from "maplibre-gl";

import { areaColorExpression, areaOpacityExpression } from "./choropleth";
import type { IndicatorGeography } from "./schema";
import type { ActiveIndicator } from "./use-indicator-selection";

const FILL_LAYER_ID = "indicator-fill";
const POINTS_LAYER_ID = "indicator-points";
const OUTLINE_LAYER_ID = "indicator-outline";
const LAYER_IDS = [FILL_LAYER_ID, OUTLINE_LAYER_ID, POINTS_LAYER_ID] as const;
export const INDICATOR_CLICK_LAYER_IDS = [FILL_LAYER_ID, POINTS_LAYER_ID];

const POLYGONS: FilterSpecification = [
  "in",
  ["geometry-type"],
  ["literal", ["Polygon", "MultiPolygon"]],
];
// Six districts have no INE polygon and are published as points.
const POINTS: FilterSpecification = ["==", ["geometry-type"], "Point"];

// At city zoom a full-width outline would hide the color of small segments.
const SEGMENT_OUTLINE_WIDTH: ExpressionSpecification = [
  "interpolate",
  ["linear"],
  ["zoom"],
  11,
  0.1,
  14,
  0.5,
  16,
  1,
];

type BoundarySource = { source: SourceSpecification; sourceLayer?: string };

/**
 * The only place that knows how boundaries are delivered. To add vector tiles,
 * return a vector source and its `sourceLayer` here.
 */
function boundarySource(geography: IndicatorGeography): BoundarySource {
  return { source: { type: "geojson", data: geography.boundary_url } };
}

export function indicatorSourceId(geography: IndicatorGeography): string {
  return `indicator-${geography.id}`;
}

export function addIndicatorLayers(
  map: MapLibreMap,
  active: ActiveIndicator,
  beforeId: string | undefined,
): void {
  const { geography, classes, colors } = active;
  const { source, sourceLayer } = boundarySource(geography);
  const sourceId = indicatorSourceId(geography);
  if (!map.getSource(sourceId)) {
    map.addSource(sourceId, source);
  }

  const shared = {
    source: sourceId,
    ...(sourceLayer ? { "source-layer": sourceLayer } : {}),
  };
  const color = areaColorExpression(geography, classes, colors);
  const opacity = areaOpacityExpression(geography, classes, null);
  const layers: LayerSpecification[] = [
    {
      ...shared,
      id: FILL_LAYER_ID,
      type: "fill",
      filter: POLYGONS,
      paint: { "fill-color": color, "fill-opacity": opacity },
    },
    {
      ...shared,
      id: OUTLINE_LAYER_ID,
      type: "line",
      filter: POLYGONS,
      paint: {
        "line-color": "#3f3f46",
        "line-width":
          geography.level === "segment" ? SEGMENT_OUTLINE_WIDTH : 0.75,
      },
    },
    {
      ...shared,
      id: POINTS_LAYER_ID,
      type: "circle",
      filter: POINTS,
      paint: {
        "circle-color": color,
        "circle-opacity": opacity,
        "circle-radius": 7,
        "circle-stroke-color": "#3f3f46",
        "circle-stroke-width": 1.5,
      },
    },
  ];
  const before = beforeId && map.getLayer(beforeId) ? beforeId : undefined;
  for (const layer of layers) {
    map.addLayer(layer, before);
  }
}

export function removeIndicatorLayers(map: MapLibreMap): void {
  // A removed map has no style left to clean up.
  if (!map.style) {
    return;
  }
  for (const id of LAYER_IDS) {
    if (map.getLayer(id)) {
      map.removeLayer(id);
    }
  }
}

export function highlightClass(
  map: MapLibreMap,
  { geography, classes }: ActiveIndicator,
  selectedClass: number | null,
): void {
  const opacity = areaOpacityExpression(geography, classes, selectedClass);
  map.setPaintProperty(FILL_LAYER_ID, "fill-opacity", opacity);
  map.setPaintProperty(POINTS_LAYER_ID, "circle-opacity", opacity);
}

/** `coveredLeft` is the width in pixels that a floating legend takes. */
export function zoomToGeography(
  map: MapLibreMap,
  { bounds }: IndicatorGeography,
  coveredLeft = 0,
): void {
  map.fitBounds(bounds, {
    padding: { top: 40, right: 40, bottom: 40, left: 40 + coveredLeft },
    duration: 800,
  });
}

/**
 * Move only when the current view cannot show the areas usefully, such as
 * picking a district indicator while looking at one city.
 */
export function zoomIfFarOff(
  map: MapLibreMap,
  geography: IndicatorGeography,
): void {
  const [west, south, east, north] = geography.bounds;
  const view = map.getBounds();
  const apart =
    view.getEast() < west ||
    view.getWest() > east ||
    view.getNorth() < south ||
    view.getSouth() > north;
  const fittedZoom = map.cameraForBounds(geography.bounds)?.zoom;
  const zoomGap =
    fittedZoom === undefined ? 0 : Math.abs(fittedZoom - map.getZoom());
  if (apart || zoomGap > 3) {
    zoomToGeography(map, geography);
  }
}
