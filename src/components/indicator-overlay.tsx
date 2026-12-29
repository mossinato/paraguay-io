"use client";

import { useEffect, useState } from "react";
import {
  Popup,
  type ErrorEvent,
  type Map as MapLibreMap,
  type MapLayerMouseEvent,
} from "maplibre-gl";

import { IndicatorLegend } from "@/components/indicator-legend";
import {
  areaFromProperties,
  indicatorPopupHtml,
} from "@/lib/indicators/choropleth";
import {
  INDICATOR_CLICK_LAYER_IDS,
  addIndicatorLayers,
  highlightClass,
  indicatorSourceId,
  removeIndicatorLayers,
  zoomIfFarOff,
  zoomToGeography,
} from "@/lib/indicators/map-layers";
import { businessAt } from "@/lib/point-layers";
import type { ActiveIndicator } from "@/lib/indicators/use-indicator-selection";
import { showPointerCursor, updateCursorOnLeave } from "@/lib/map-cursor";

type IndicatorOverlayProps = {
  map: MapLibreMap;
  active: ActiveIndicator;
  beforeLayerId: string;
  besideRoadLegend: boolean;
  onClear: () => void;
  onBoundaryError: () => void;
};

/** Draws one indicator. Mount it with a key so each indicator starts fresh. */
export function IndicatorOverlay({
  map,
  active,
  beforeLayerId,
  besideRoadLegend,
  onClear,
  onBoundaryError,
}: IndicatorOverlayProps) {
  const [selectedClass, setSelectedClass] = useState<number | null>(null);
  const { geography } = active;

  useEffect(() => {
    let popup: Popup | null = null;
    const onClick = (event: MapLayerMouseEvent): void => {
      const feature = event.features?.[0];
      // A layer drawn above the areas answers this click instead.
      if (!feature || event.defaultPrevented || businessAt(map, event.point)) {
        return;
      }
      const area = areaFromProperties(feature.properties, geography);
      // An open popup closes itself on every map click, so it cannot be reused.
      popup?.remove();
      popup = new Popup({ closeButton: true, maxWidth: "280px" })
        .setLngLat(event.lngLat)
        .setHTML(
          indicatorPopupHtml(
            area,
            active.indicator,
            active.missingReasons,
            geography.code_note,
          ),
        )
        .addTo(map);
    };

    addIndicatorLayers(map, active, beforeLayerId);
    map.on("click", INDICATOR_CLICK_LAYER_IDS, onClick);
    map.on("mouseenter", INDICATOR_CLICK_LAYER_IDS, showPointerCursor);
    map.on("mouseleave", INDICATOR_CLICK_LAYER_IDS, updateCursorOnLeave);
    return () => {
      map.off("click", INDICATOR_CLICK_LAYER_IDS, onClick);
      map.off("mouseenter", INDICATOR_CLICK_LAYER_IDS, showPointerCursor);
      map.off("mouseleave", INDICATOR_CLICK_LAYER_IDS, updateCursorOnLeave);
      map.getCanvas().style.cursor = "";
      popup?.remove();
      removeIndicatorLayers(map);
    };
  }, [map, active, geography, beforeLayerId]);

  useEffect(() => {
    zoomIfFarOff(map, geography);
  }, [map, geography]);

  useEffect(() => {
    const sourceId = indicatorSourceId(geography);
    const onError = (event: ErrorEvent & { sourceId?: string }): void => {
      if (event.sourceId === sourceId) {
        console.error(event.error);
        removeIndicatorLayers(map);
        map.removeSource(sourceId);
        onBoundaryError();
      }
    };
    map.on("error", onError);
    return () => {
      map.off("error", onError);
    };
  }, [map, geography, onBoundaryError]);

  useEffect(() => {
    highlightClass(map, active, selectedClass);
  }, [map, active, selectedClass]);

  return (
    <IndicatorLegend
      active={active}
      besideRoadLegend={besideRoadLegend}
      selectedClass={selectedClass}
      onSelectClass={setSelectedClass}
      onZoomToAreas={() => zoomToGeography(map, geography)}
      onClear={onClear}
    />
  );
}
