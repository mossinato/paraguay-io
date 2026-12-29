export const ASUNCION_CENTER: [number, number] = [-57.6359, -25.2867];
export const ASUNCION_ZOOM = 12;

/** OpenFreeMap Positron, a free open basemap with no API key. */
export const BASEMAP_STYLE_URL = "https://tiles.openfreemap.org/styles/positron";
export const BASEMAP_NAME = "OpenFreeMap Positron";

/**
 * MapLibre resolves its worker from import.meta.url. Bundlers often rewrite that
 * URL, so the worker file is copied into public/ and loaded from this path.
 */
export const MAPLIBRE_WORKER_URL = "/maplibre/maplibre-gl-worker.mjs";

/** First symbol layer in OpenFreeMap Positron; custom overlays insert below this. */
export const BASEMAP_LABEL_LAYER_ID = "waterway_line_label";

/** Published December 2026 flood bbox: [west, south, east, north] in EPSG:4326. */
export const SATELLITE_BOUNDS: [number, number, number, number] = [
  -57.75054, -25.400722, -57.483114, -25.179278,
];
export const SATELLITE_TILE_URL = "/data/asuncion/satellite/{z}/{x}/{y}.jpg";
export const SATELLITE_META_URL = "/data/asuncion/satellite.meta.json";
export const SATELLITE_MIN_ZOOM = 10;
export const SATELLITE_MAX_ZOOM = 14;
export const SATELLITE_LICENSE_NOTICE =
  "Contains modified Copernicus Sentinel data 2026";
export const SATELLITE_FALLBACK_CAPTURE_DATE = "2026-12-13";
