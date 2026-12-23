"use client";

import { useCallback, useEffect, useRef } from "react";
import {
  Map as MapLibreMap,
  NavigationControl,
  Popup,
  setWorkerUrl,
  type FilterSpecification,
  type GeoJSONSource,
  type MapLayerMouseEvent,
} from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";

import { PopulationLegend } from "@/components/population-legend";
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
import {
  POPULATION_DEPARTMENTS_LAYER_ID,
  POPULATION_DISTRICTS_LAYER_ID,
  densityFillColorExpression,
  featureCollectionBounds,
  formatPopulationPopupHtml,
  isPopulationLayerId,
  pointPopulationColorExpression,
  pointPopulationRadiusExpression,
  populationSubLayerIds,
} from "@/lib/population-choropleth";

setWorkerUrl(MAPLIBRE_WORKER_URL);

const EMPTY_COLLECTION: GeoJSON.FeatureCollection = {
  type: "FeatureCollection",
  features: [],
};

const POLYGON_GEOMETRY_FILTER: FilterSpecification = [
  "in",
  ["geometry-type"],
  ["literal", ["Polygon", "MultiPolygon"]],
];

const POINT_GEOMETRY_FILTER: FilterSpecification = [
  "==",
  ["geometry-type"],
  "Point",
];

async function loadLayerData(
  layer: MapLayerDefinition,
): Promise<GeoJSON.FeatureCollection> {
  if (!layer.dataUrl) {
    return EMPTY_COLLECTION;
  }

  const response = await fetch(layer.dataUrl);
  if (!response.ok) {
    throw new Error(`Failed to load ${layer.dataUrl}: ${response.status}`);
  }

  return (await response.json()) as GeoJSON.FeatureCollection;
}

function addSimpleOverlayLayer(map: MapLibreMap, layer: MapLayerDefinition): void {
  if (layer.kind === "fill") {
    map.addLayer({
      id: layer.id,
      type: "fill",
      source: layer.id,
      paint: {
        "fill-color": layer.fillColor ?? "#2563eb",
        "fill-opacity": layer.fillOpacity ?? 0.28,
        "fill-outline-color": layer.fillColor ?? "#1d4ed8",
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

function addPopulationLayers(map: MapLibreMap, layerId: string): void {
  const fillId = `${layerId}-fill`;
  const outlineId = `${layerId}-outline`;

  map.addLayer({
    id: fillId,
    type: "fill",
    source: layerId,
    filter: POLYGON_GEOMETRY_FILTER,
    paint: {
      "fill-color": densityFillColorExpression(),
      "fill-opacity": 0.72,
    },
  });

  map.addLayer({
    id: outlineId,
    type: "line",
    source: layerId,
    filter: POLYGON_GEOMETRY_FILTER,
    paint: {
      "line-color": "#334155",
      "line-width": layerId === POPULATION_DEPARTMENTS_LAYER_ID ? 1.25 : 0.75,
    },
  });

  if (layerId === POPULATION_DISTRICTS_LAYER_ID) {
    map.addLayer({
      id: `${layerId}-points`,
      type: "circle",
      source: layerId,
      filter: POINT_GEOMETRY_FILTER,
      paint: {
        "circle-color": pointPopulationColorExpression(),
        "circle-radius": pointPopulationRadiusExpression(),
        "circle-stroke-color": "#334155",
        "circle-stroke-width": 1.5,
      },
    });
  }
}

function setLayerGroupVisibility(
  map: MapLibreMap,
  layerId: string,
  visible: boolean,
): void {
  const visibility = visible ? "visible" : "none";
  const ids = isPopulationLayerId(layerId)
    ? populationSubLayerIds(layerId)
    : [layerId];
  for (const id of ids) {
    if (map.getLayer(id)) {
      map.setLayoutProperty(id, "visibility", visibility);
    }
  }
}

function applyVisibility(map: MapLibreMap, visibility: LayerVisibility): void {
  for (const layer of MAP_LAYERS) {
    setLayerGroupVisibility(map, layer.id, Boolean(visibility[layer.id]));
  }
}

const POPULATION_INTERACTIVE_LAYERS = [
  `${POPULATION_DEPARTMENTS_LAYER_ID}-fill`,
  `${POPULATION_DISTRICTS_LAYER_ID}-fill`,
  `${POPULATION_DISTRICTS_LAYER_ID}-points`,
] as const;

type AsuncionMapProps = {
  visibility: LayerVisibility;
};

export function AsuncionMap({ visibility }: AsuncionMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<MapLibreMap | null>(null);
  const visibilityRef = useRef(visibility);
  const layerDataRef = useRef<Record<string, GeoJSON.FeatureCollection>>({});
  const popupRef = useRef<Popup | null>(null);

  useEffect(() => {
    visibilityRef.current = visibility;
  }, [visibility]);

  const showAllParaguay = useCallback(() => {
    const map = mapRef.current;
    if (!map) {
      return;
    }

    const visiblePopulationIds = [
      POPULATION_DEPARTMENTS_LAYER_ID,
      POPULATION_DISTRICTS_LAYER_ID,
    ].filter((id) => visibilityRef.current[id]);

    if (visiblePopulationIds.length === 0) {
      return;
    }

    let minLng = Infinity;
    let minLat = Infinity;
    let maxLng = -Infinity;
    let maxLat = -Infinity;

    for (const layerId of visiblePopulationIds) {
      const bounds = featureCollectionBounds(layerDataRef.current[layerId] ?? EMPTY_COLLECTION);
      if (!bounds) {
        continue;
      }
      minLng = Math.min(minLng, bounds[0][0]);
      minLat = Math.min(minLat, bounds[0][1]);
      maxLng = Math.max(maxLng, bounds[1][0]);
      maxLat = Math.max(maxLat, bounds[1][1]);
    }

    if (!Number.isFinite(minLng)) {
      return;
    }

    map.fitBounds(
      [
        [minLng, minLat],
        [maxLng, maxLat],
      ],
      { padding: 40, duration: 800 },
    );
  }, []);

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

    const onPopulationClick = (event: MapLayerMouseEvent): void => {
      const feature = event.features?.[0];
      if (!feature?.properties) {
        return;
      }

      popupRef.current?.remove();
      const html = formatPopulationPopupHtml(feature.properties);
      popupRef.current = new Popup({
        closeButton: true,
        maxWidth: "280px",
      })
        .setLngLat(event.lngLat)
        .setHTML(html)
        .addTo(map);
    };

    const setPointerCursor = (): void => {
      map.getCanvas().style.cursor = "pointer";
    };
    const clearPointerCursor = (): void => {
      map.getCanvas().style.cursor = "";
    };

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
        if (!map.getLayer(layer.id) && !isPopulationLayerId(layer.id)) {
          addSimpleOverlayLayer(map, layer);
        }
        if (isPopulationLayerId(layer.id) && !map.getLayer(`${layer.id}-fill`)) {
          addPopulationLayers(map, layer.id);
        }
      }
      applyVisibility(map, visibilityRef.current);

      for (const layerId of POPULATION_INTERACTIVE_LAYERS) {
        map.on("click", layerId, onPopulationClick);
        map.on("mouseenter", layerId, setPointerCursor);
        map.on("mouseleave", layerId, clearPointerCursor);
      }

      void Promise.all(
        MAP_LAYERS.map(async (layer) => {
          const data = await loadLayerData(layer);
          if (mapRef.current !== map) {
            return;
          }
          layerDataRef.current[layer.id] = data;
          const source = map.getSource(layer.id);
          if (source) {
            (source as GeoJSONSource).setData(data);
          }
        }),
      ).catch((error: unknown) => {
        console.error(error);
      });
    });

    return () => {
      for (const layerId of POPULATION_INTERACTIVE_LAYERS) {
        map.off("click", layerId, onPopulationClick);
        map.off("mouseenter", layerId, setPointerCursor);
        map.off("mouseleave", layerId, clearPointerCursor);
      }
      popupRef.current?.remove();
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

  return (
    <div className="relative h-full w-full">
      <div ref={containerRef} className="h-full w-full" />
      <PopulationLegend
        visibility={visibility}
        onShowAllParaguay={showAllParaguay}
      />
    </div>
  );
}