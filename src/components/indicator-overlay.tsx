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
  areasInView,
  highlightClass,
  indicatorSourceId,
  removeIndicatorLayers,
  zoomIfFarOff,
  zoomToGeography,
} from "@/lib/indicators/map-layers";
import type { ActiveIndicator } from "@/lib/indicators/use-indicator-selection";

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
  const minZoom = geography.vector_tiles?.min_zoom ?? 0;
  const [tooFarOut, setTooFarOut] = useState(false);

  useEffect(() => {
    const onZoom = (): void => setTooFarOut(map.getZoom() < minZoom);
    onZoom();
    map.on("zoomend", onZoom);
    return () => {
      map.off("zoomend", onZoom);
    };
  }, [map, minZoom]);

  const [inView, setInView] = useState<Set<string> | null>(null);
  const hasCaution = Boolean(active.indicator.reliability);

  useEffect(() => {
    if (!hasCaution) {
      return;
    }
    const onIdle = (): void => setInView(areasInView(map, geography));
    map.on("idle", onIdle);
    return () => {
      map.off("idle", onIdle);
    };
  }, [map, geography, hasCaution]);

  useEffect(() => {
    let popup: Popup | null = null;
    const onClick = (event: MapLayerMouseEvent): void => {
      const feature = event.features?.[0];
      // A layer drawn above the areas has already answered this click.
      if (!feature || event.defaultPrevented) {
        return;
      }
      const area = areaFromProperties(feature.properties, geography);
      // An open popup closes itself on every map click, so it cannot be reused.
      popup?.remove();
      popup = new Popup({ closeButton: true, maxWidth: "280px" })
        .setLngLat(event.lngLat)
        .setHTML(
          indicatorPopupHtml(area, active.indicator, active.missingReasons),
        )
        .addTo(map);
    };
    const onEnter = (): void => {
      map.getCanvas().style.cursor = "pointer";
    };
    const onLeave = (): void => {
      map.getCanvas().style.cursor = "";
    };

    addIndicatorLayers(map, active, beforeLayerId);
    map.on("click", INDICATOR_CLICK_LAYER_IDS, onClick);
    map.on("mouseenter", INDICATOR_CLICK_LAYER_IDS, onEnter);
    map.on("mouseleave", INDICATOR_CLICK_LAYER_IDS, onLeave);
    return () => {
      map.off("click", INDICATOR_CLICK_LAYER_IDS, onClick);
      map.off("mouseenter", INDICATOR_CLICK_LAYER_IDS, onEnter);
      map.off("mouseleave", INDICATOR_CLICK_LAYER_IDS, onLeave);
      onLeave();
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
      tooFarOut={tooFarOut}
      inView={inView}
      selectedClass={selectedClass}
      onSelectClass={setSelectedClass}
      onZoomToAreas={() => zoomToGeography(map, geography)}
      onClear={onClear}
    />
  );
}
