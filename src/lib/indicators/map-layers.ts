import type {
  ExpressionSpecification,
  FilterSpecification,
  LayerSpecification,
  Map as MapLibreMap,
  SourceSpecification,
} from "maplibre-gl";

import {
  INE_CARTOGRAPHY_ATTRIBUTION,
  pmtilesUrl,
} from "@/lib/cartography-layers";

import {
  areaColorExpression,
  areaFromProperties,
  areaOpacityExpression,
} from "./choropleth";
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

type BoundarySource = { source: SourceSpecification; sourceLayer?: string };

/** The only place that knows how boundaries are delivered. */
function boundarySource(geography: IndicatorGeography): BoundarySource {
  if (geography.vector_tiles) {
    return {
      source: {
        type: "vector",
        url: pmtilesUrl(geography.boundary_url),
        attribution: INE_CARTOGRAPHY_ATTRIBUTION,
      },
      sourceLayer: geography.vector_tiles.source_layer,
    };
  }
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
  // Thousands of small areas would turn into solid lines at country zoom.
  const lineWidth: ExpressionSpecification | number = geography.vector_tiles
    ? ["interpolate", ["linear"], ["zoom"], 6, 0.05, 9, 0.25, 12, 0.75]
    : 0.75;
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
      paint: { "line-color": "#3f3f46", "line-width": lineWidth },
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

/** Codes of the areas drawn on the visible part of the map. */
export function areasInView(
  map: MapLibreMap,
  geography: IndicatorGeography,
): Set<string> {
  const features = map.queryRenderedFeatures({
    layers: INDICATOR_CLICK_LAYER_IDS.filter((id) => map.getLayer(id)),
  });
  return new Set(
    features.map(
      ({ properties }) => areaFromProperties(properties, geography).code,
    ),
  );
}

/** `coveredLeft` is the width in pixels that a floating legend takes. */
export function zoomToGeography(
  map: MapLibreMap,
  { bounds, vector_tiles: tiles }: IndicatorGeography,
  coveredLeft = 0,
): void {
  const camera = map.cameraForBounds(bounds, {
    padding: { top: 40, right: 40, bottom: 40, left: 40 + coveredLeft },
  });
  if (!camera) {
    return;
  }
  // Below the first tile zoom nothing is drawn, so a small screen shows a part.
  const zoom = Math.max(camera.zoom ?? 0, tiles?.min_zoom ?? 0);
  map.easeTo({ ...camera, zoom, duration: 800 });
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
  const minZoom = geography.vector_tiles?.min_zoom;
  if (minZoom !== undefined) {
    // Neighborhoods are most useful at city zoom, so a close view stays.
    if (apart) {
      zoomToGeography(map, geography);
    } else if (map.getZoom() < minZoom) {
      map.easeTo({ zoom: minZoom, duration: 800 });
    }
    return;
  }
  const fittedZoom = map.cameraForBounds(geography.bounds)?.zoom;
  const zoomGap =
    fittedZoom === undefined ? 0 : Math.abs(fittedZoom - map.getZoom());
  if (apart || zoomGap > 3) {
    zoomToGeography(map, geography);
  }
}
