"use client";

import { useEffect, useRef, useState } from "react";
import { Popup, type Map as MapLibreMap, type MapLayerMouseEvent } from "maplibre-gl";

import { showPointerCursor, updateCursorOnLeave } from "@/lib/map-cursor";
import { keepPopupInView } from "@/lib/map-popup";
import {
  BUSINESSES_LAYER_ID,
  DWELLINGS_MIN_ZOOM,
  addPointLayer,
  businessDetails,
  businessFilterExpression,
  removePointLayer,
  type BusinessFilter,
  type PointLayerId,
  type PointsMeta,
} from "@/lib/point-layers";

type PointOverlayProps = {
  map: MapLibreMap;
  layerId: PointLayerId;
  filter: BusinessFilter;
  meta: PointsMeta | null;
};

function popupContent(
  properties: GeoJSON.GeoJsonProperties,
  meta: PointsMeta | null,
): HTMLElement {
  const { sector, activity, group } = businessDetails(properties, meta);
  const content = document.createElement("div");
  const line = (text: string, style: string) => {
    const element = document.createElement("p");
    element.textContent = text;
    element.style.cssText = `margin:0;line-height:1.35;${style}`;
    content.append(element);
  };
  line(activity, "padding-right:1rem;font-weight:600;font-size:0.9375rem");
  line(`Sector: ${sector}`, "margin-top:0.25rem;font-size:0.8125rem");
  if (group) {
    line(`Group: ${group}`, "margin-top:0.25rem;font-size:0.8125rem");
  }
  line(
    "Approximate location. INE, Portal Geoestadístico, census 2022. For statistical use only.",
    "margin-top:0.4rem;font-size:0.6875rem;color:#52525b",
  );
  return content;
}

/** Draws one point layer and prints its source and limits over the map. */
export function PointOverlay({ map, layerId, filter, meta }: PointOverlayProps) {
  const isBusinesses = layerId === BUSINESSES_LAYER_ID;
  const [tooFar, setTooFar] = useState(false);
  const latest = useRef({ filter, meta });

  useEffect(() => {
    latest.current = { filter, meta };
  }, [filter, meta]);

  useEffect(() => {
    let popup: Popup | null = null;
    const onClick = (event: MapLayerMouseEvent): void => {
      const feature = event.features?.[0];
      if (feature?.geometry.type !== "Point") {
        return;
      }
      popup?.remove();
      popup = new Popup({ closeButton: true, maxWidth: "260px" })
        .setLngLat(event.lngLat)
        .setDOMContent(popupContent(feature.properties, latest.current.meta))
        .addTo(map);
      keepPopupInView(map, popup);
    };

    addPointLayer(map, layerId, latest.current.filter);
    if (isBusinesses) {
      map.on("click", layerId, onClick);
      map.on("mouseenter", layerId, showPointerCursor);
      map.on("mouseleave", layerId, updateCursorOnLeave);
    }
    return () => {
      if (isBusinesses) {
        map.off("click", layerId, onClick);
        map.off("mouseenter", layerId, showPointerCursor);
        map.off("mouseleave", layerId, updateCursorOnLeave);
        map.getCanvas().style.cursor = "";
      }
      popup?.remove();
      removePointLayer(map, layerId);
    };
  }, [map, layerId, isBusinesses]);

  useEffect(() => {
    if (isBusinesses) {
      map.setFilter(layerId, businessFilterExpression(filter));
    }
  }, [map, layerId, isBusinesses, filter]);

  useEffect(() => {
    if (isBusinesses) {
      return;
    }
    const update = (): void => setTooFar(map.getZoom() < DWELLINGS_MIN_ZOOM);
    update();
    map.on("zoom", update);
    return () => {
      map.off("zoom", update);
    };
  }, [map, isBusinesses]);

  return (
    <div className="rounded-md border border-zinc-200 bg-white/95 px-2 py-1.5 shadow-sm">
      <p className="font-medium text-zinc-900">
        {isBusinesses ? "Businesses" : "Occupied dwellings"}, INE Census 2022
      </p>
      <p>
        Approximate locations. INE allows only statistical use (“exclusivo para fines
        estadísticos”).
      </p>
      {tooFar ? <p className="font-medium">Zoom in to see the dwellings.</p> : null}
    </div>
  );
}
