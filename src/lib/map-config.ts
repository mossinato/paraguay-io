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
