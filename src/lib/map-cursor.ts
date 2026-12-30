import type { Map as MapLibreMap, MapLayerMouseEvent } from "maplibre-gl";

import { INDICATOR_CLICK_LAYER_IDS } from "@/lib/indicators/map-layers";
import { INDIGENOUS_COMMUNITIES_FILL_ID } from "@/lib/indigenous-communities";
import { BUSINESSES_LAYER_ID } from "@/lib/point-layers";
import { POPULATION_CLICK_LAYER_IDS } from "@/lib/population-choropleth";
import { FACILITY_LAYER_IDS } from "@/lib/public-facilities";

const CLICKABLE_LAYER_IDS = [
  ...POPULATION_CLICK_LAYER_IDS,
  ...INDICATOR_CLICK_LAYER_IDS,
  INDIGENOUS_COMMUNITIES_FILL_ID,
  ...FACILITY_LAYER_IDS,
  BUSINESSES_LAYER_ID,
];

export function showPointerCursor(event: MapLayerMouseEvent): void {
  event.target.getCanvas().style.cursor = "pointer";
}

/**
 * Restores the cursor when the mouse leaves one clickable layer. The hand stays while
 * another clickable layer is under the mouse, since that layer sends no new `mouseenter`.
 * Leaving the map itself also ends here, and then every layer sends `mouseenter` again.
 */
export function updateCursorOnLeave(event: MapLayerMouseEvent): void {
  const map: MapLibreMap = event.target;
  const layers = CLICKABLE_LAYER_IDS.filter((id) => map.getLayer(id));
  const clickable =
    event.originalEvent.type !== "mouseout" &&
    map.queryRenderedFeatures(event.point, { layers }).length > 0;
  map.getCanvas().style.cursor = clickable ? "pointer" : "";
}
