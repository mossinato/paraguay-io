"use client";

import { useEffect, useRef } from "react";
import {
  Map as MapLibreMap,
  NavigationControl,
  setWorkerUrl,
  type GeoJSONSource,
} from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";

import {
  MAP_LAYERS,
  type LayerVisibility,
  type MapLayerDefinition,
} from "@/lib/layers";
import {
  ASUNCION_CENTER,
  ASUNCION_ZOOM,
  BASEMAP_STYLE_URL,
  MAPLIBRE_WORKER_URL,
} from "@/lib/map-config";

setWorkerUrl(MAPLIBRE_WORKER_URL);

const EMPTY_COLLECTION: GeoJSON.FeatureCollection = {
  type: "FeatureCollection",
  features: [],
};

function addOverlayLayer(map: MapLibreMap, layer: MapLayerDefinition): void {
  if (layer.kind === "fill") {
    map.addLayer({
      id: layer.id,
      type: "fill",
      source: layer.id,
      paint: {
        "fill-color": "#2563eb",
        "fill-opacity": 0.28,
        "fill-outline-color": "#1d4ed8",
      },
    });
    return;
  }

  if (layer.kind === "line") {
    map.addLayer({
      id: layer.id,
      type: "line",
      source: layer.id,
      paint: {
        "line-color": "#1e3a8a",
        "line-width": 2,
      },
    });
    return;
  }

  map.addLayer({
    id: layer.id,
    type: "circle",
    source: layer.id,
    paint: {
      "circle-color": "#b45309",
      "circle-radius": 5,
      "circle-stroke-color": "#ffffff",
      "circle-stroke-width": 1,
    },
  });
}

function applyVisibility(map: MapLibreMap, visibility: LayerVisibility): void {
  for (const layer of MAP_LAYERS) {
    if (!map.getLayer(layer.id)) {
      continue;
    }
    map.setLayoutProperty(
      layer.id,
      "visibility",
      visibility[layer.id] ? "visible" : "none",
    );
  }
}

type AsuncionMapProps = {
  visibility: LayerVisibility;
};

export function AsuncionMap({ visibility }: AsuncionMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<MapLibreMap | null>(null);
  const visibilityRef = useRef(visibility);

  useEffect(() => {
    visibilityRef.current = visibility;
  }, [visibility]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) {
      return;
    }

    const map = new MapLibreMap({
      container,
      style: BASEMAP_STYLE_URL,
      center: ASUNCION_CENTER,
      zoom: ASUNCION_ZOOM,
    });
    map.addControl(new NavigationControl(), "top-right");
    mapRef.current = map;

    map.on("load", () => {
      for (const layer of MAP_LAYERS) {
        const existing = map.getSource(layer.id);
        if (!existing) {
          map.addSource(layer.id, {
            type: "geojson",
            data: EMPTY_COLLECTION,
          });
        } else {
          (existing as GeoJSONSource).setData(EMPTY_COLLECTION);
        }
        if (!map.getLayer(layer.id)) {
          addOverlayLayer(map, layer);
        }
      }
      applyVisibility(map, visibilityRef.current);
    });

    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) {
      return;
    }
    applyVisibility(map, visibility);
  }, [visibility]);

  return <div ref={containerRef} className="h-full w-full" />;
}
