"use client";

import { useCallback, useEffect, useRef, useState } from "react";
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

import { IndicatorOverlay } from "@/components/indicator-overlay";
import { PointOverlay } from "@/components/point-overlay";
import { PopulationLegend } from "@/components/population-legend";
import { RoadSurfaceLegend } from "@/components/road-surface-legend";
import {
  addCartographyLayers,
  applyCartographyVisibility,
} from "@/lib/cartography-layers";
import {
  INDIGENOUS_COMMUNITIES_FILL_ID,
  formatIndigenousCommunityPopupHtml,
} from "@/lib/indigenous-communities";
import {
  MAP_LAYERS,
  type LayerVisibility,
  type MapLayerDefinition,
} from "@/lib/layers";
import {
  FACILITY_LAYER_IDS,
  formatFacilityPopupHtml,
} from "@/lib/public-facilities";
import {
  ROAD_CASING_WIDTH,
  ROAD_LINE_WIDTH,
  ROAD_NETWORK_CASING_LAYER_ID,
  ROAD_NETWORK_LAYER_ID,
  roadSurfaceColorExpression,
  roadSurfaceDashExpression,
} from "@/lib/road-surface";
import {
  ASUNCION_CENTER,
  ASUNCION_ZOOM,
  BASEMAP_LABEL_LAYER_ID,
  BASEMAP_STYLE_URL,
  MAPLIBRE_WORKER_URL,
  SATELLITE_BOUNDS,
  SATELLITE_FALLBACK_CAPTURE_DATE,
  SATELLITE_LICENSE_NOTICE,
  SATELLITE_MAX_ZOOM,
  SATELLITE_META_URL,
  SATELLITE_MIN_ZOOM,
  SATELLITE_TILE_URL,
} from "@/lib/map-config";
import { showPointerCursor, updateCursorOnLeave } from "@/lib/map-cursor";
import {
  POPULATION_CLICK_LAYER_IDS,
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
import type { ActiveIndicator } from "@/lib/indicators/use-indicator-selection";
import {
  POINT_LAYER_IDS,
  businessAt,
  type BusinessFilter,
  type PointLayerId,
  type PointsMeta,
} from "@/lib/point-layers";
import { keepPopupInView } from "@/lib/map-popup";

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

const NEIGHBORHOODS_LAYER_ID = "neighborhoods";
const NEIGHBORHOODS_FILL_OPACITY =
  MAP_LAYERS.find(({ id }) => id === NEIGHBORHOODS_LAYER_ID)?.fillOpacity ?? 0.28;
const NEIGHBORHOODS_OUTLINE_LAYER_ID = "neighborhoods-outline";
const FLOOD_LAYER_ID = "flood-2026-12";
const CITY_BOUNDARY_LAYER_ID = "city-boundary";
const SATELLITE_LAYER_ID = "satellite-imagery";

type SatelliteMeta = {
  acquisition_datetime_utc?: string;
  license_notice?: string;
};

function captureDateFromMeta(meta: SatelliteMeta): string {
  const raw = meta.acquisition_datetime_utc;
  if (!raw) {
    return SATELLITE_FALLBACK_CAPTURE_DATE;
  }
  return raw.slice(0, 10);
}

function isRasterLayer(layer: MapLayerDefinition): boolean {
  return layer.kind === "raster";
}

async function loadLayerData(
  layer: MapLayerDefinition,
): Promise<GeoJSON.FeatureCollection> {
  if (!layer.dataUrl || isRasterLayer(layer)) {
    return EMPTY_COLLECTION;
  }

  const response = await fetch(layer.dataUrl);
  if (!response.ok) {
    throw new Error(`Failed to load ${layer.dataUrl}: ${response.status}`);
  }

  return (await response.json()) as GeoJSON.FeatureCollection;
}

function addSatelliteRasterLayer(map: MapLibreMap, beforeId?: string): void {
  if (!map.getSource(SATELLITE_LAYER_ID)) {
    map.addSource(SATELLITE_LAYER_ID, {
      type: "raster",
      tiles: [SATELLITE_TILE_URL],
      tileSize: 256,
      minzoom: SATELLITE_MIN_ZOOM,
      maxzoom: SATELLITE_MAX_ZOOM,
      bounds: SATELLITE_BOUNDS,
    });
  }
  if (!map.getLayer(SATELLITE_LAYER_ID)) {
    map.addLayer(
      {
        id: SATELLITE_LAYER_ID,
        type: "raster",
        source: SATELLITE_LAYER_ID,
        paint: {
          "raster-opacity": 1,
          "raster-fade-duration": 0,
        },
      },
      beforeId,
    );
  }
}

function addSimpleOverlayLayer(
  map: MapLibreMap,
  layer: MapLayerDefinition,
  beforeId?: string,
): void {
  if (isRasterLayer(layer)) {
    return;
  }

  if (layer.kind === "fill") {
    map.addLayer(
      {
        id: layer.id,
        type: "fill",
        source: layer.id,
        paint: {
          "fill-color": layer.fillColor ?? "#2563eb",
          "fill-opacity": layer.fillOpacity ?? 0.28,
          "fill-outline-color":
            layer.id === NEIGHBORHOODS_LAYER_ID
              ? "#115e59"
              : (layer.fillColor ?? "#1d4ed8"),
        },
      },
      beforeId,
    );
    if (layer.id === NEIGHBORHOODS_LAYER_ID) {
      map.addLayer(
        {
          id: NEIGHBORHOODS_OUTLINE_LAYER_ID,
          type: "line",
          source: layer.id,
          paint: {
            "line-color": "#115e59",
            "line-width": 1.15,
          },
        },
        beforeId,
      );
    }
    return;
  }

  if (layer.kind === "line") {
    const isRoadNetwork = layer.id === ROAD_NETWORK_LAYER_ID;
    if (isRoadNetwork) {
      map.addLayer(
        {
          id: ROAD_NETWORK_CASING_LAYER_ID,
          type: "line",
          source: layer.id,
          paint: {
            "line-color": "#ffffff",
            "line-width": ROAD_CASING_WIDTH,
            "line-opacity": 0.8,
          },
          layout: {
            "line-cap": "round",
            "line-join": "round",
          },
        },
        beforeId,
      );
      map.addLayer(
        {
          id: layer.id,
          type: "line",
          source: layer.id,
          paint: {
            "line-color": roadSurfaceColorExpression(),
            "line-dasharray": roadSurfaceDashExpression(),
            "line-width": ROAD_LINE_WIDTH,
            "line-opacity": 0.94,
          },
          layout: {
            "line-cap": "butt",
            "line-join": "round",
          },
        },
        beforeId,
      );
      return;
    }
    map.addLayer(
      {
        id: layer.id,
        type: "line",
        source: layer.id,
        paint: {
          "line-color": "#1e3a8a",
          "line-width": 2.5,
        },
      },
      beforeId,
    );
    return;
  }

  map.addLayer(
    {
      id: layer.id,
      type: "circle",
      source: layer.id,
      paint: {
        "circle-color": "#b45309",
        "circle-radius": 5,
        "circle-stroke-color": "#ffffff",
        "circle-stroke-width": 1,
      },
    },
    beforeId,
  );
}

function addPopulationLayers(
  map: MapLibreMap,
  layerId: string,
  beforeId?: string,
): void {
  const fillId = `${layerId}-fill`;
  const outlineId = `${layerId}-outline`;

  map.addLayer(
    {
      id: fillId,
      type: "fill",
      source: layerId,
      filter: POLYGON_GEOMETRY_FILTER,
      paint: {
        "fill-color": densityFillColorExpression(),
        "fill-opacity": 0.42,
      },
    },
    beforeId,
  );

  map.addLayer(
    {
      id: outlineId,
      type: "line",
      source: layerId,
      filter: POLYGON_GEOMETRY_FILTER,
      paint: {
        "line-color": "#334155",
        "line-width": layerId === POPULATION_DEPARTMENTS_LAYER_ID ? 1.25 : 0.75,
      },
    },
    beforeId,
  );

  if (layerId === POPULATION_DISTRICTS_LAYER_ID) {
    map.addLayer(
      {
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
      },
      beforeId,
    );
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
    : layerId === NEIGHBORHOODS_LAYER_ID
      ? [layerId, NEIGHBORHOODS_OUTLINE_LAYER_ID]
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
  // The light casing separates roads from imagery; the pale basemap needs none.
  setLayerGroupVisibility(
    map,
    ROAD_NETWORK_CASING_LAYER_ID,
    Boolean(visibility[ROAD_NETWORK_LAYER_ID] && visibility[SATELLITE_LAYER_ID]),
  );
  applyCartographyVisibility(map, visibility);
}

type AsuncionMapProps = {
  visibility: LayerVisibility;
  activeIndicator: ActiveIndicator | null;
  onClearIndicator: () => void;
  onIndicatorError: () => void;
  businessFilter: BusinessFilter;
  /** Point layers whose location file is on this server. */
  availablePoints: readonly PointLayerId[];
  pointsMeta: PointsMeta | null;
};

export function AsuncionMap({
  visibility,
  activeIndicator,
  onClearIndicator,
  onIndicatorError,
  businessFilter,
  availablePoints,
  pointsMeta,
}: AsuncionMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<MapLibreMap | null>(null);
  const visibilityRef = useRef(visibility);
  const layerDataRef = useRef<Record<string, GeoJSON.FeatureCollection>>({});
  const popupRef = useRef<Popup | null>(null);
  const popupLayerIdRef = useRef<string | null>(null);
  const [satelliteCaptureDate, setSatelliteCaptureDate] = useState(
    SATELLITE_FALLBACK_CAPTURE_DATE,
  );
  const [loadedMap, setLoadedMap] = useState<MapLibreMap | null>(null);
  // Kept here so that a closed legend stays closed for the next indicator.
  const [legendOpen, setLegendOpen] = useState(true);
  const satelliteOn = Boolean(visibility[SATELLITE_LAYER_ID]);
  const roadsOn = Boolean(visibility[ROAD_NETWORK_LAYER_ID]);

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

    const showPopup = (
      event: MapLayerMouseEvent,
      format: (properties: GeoJSON.GeoJsonProperties) => string,
    ): void => {
      const feature = event.features?.[0];
      if (!feature?.properties || businessAt(map, event.point)) {
        return;
      }

      popupRef.current?.remove();
      popupLayerIdRef.current = feature.source;
      const html = format(feature.properties);
      popupRef.current = new Popup({
        closeButton: true,
        maxWidth: `${Math.min(280, Math.floor(container.clientWidth * 0.6))}px`,
      })
        .setLngLat(event.lngLat)
        .setHTML(html)
        .addTo(map);
      keepPopupInView(map, popupRef.current);
    };
    const onPopulationClick = (event: MapLayerMouseEvent): void =>
      showPopup(event, formatPopulationPopupHtml);
    const onCommunityClick = (event: MapLayerMouseEvent): void => {
      event.preventDefault();
      showPopup(event, formatIndigenousCommunityPopupHtml);
    };
    const onFacilityClick = (event: MapLayerMouseEvent): void => {
      event.preventDefault();
      const layerId = event.features?.[0]?.layer.id ?? "";
      showPopup(event, (properties) => formatFacilityPopupHtml(layerId, properties));
    };

    map.on("load", () => {
      const labelLayerId = map.getLayer(BASEMAP_LABEL_LAYER_ID)
        ? BASEMAP_LABEL_LAYER_ID
        : undefined;

      try {
        addSatelliteRasterLayer(map, labelLayerId);
      } catch (error: unknown) {
        console.error(error);
      }

      const overlayLayers = MAP_LAYERS.filter(
        (layer) => !isRasterLayer(layer) && layer.kind !== "vector",
      );

      for (const layer of overlayLayers) {
        const existing = map.getSource(layer.id);
        if (!existing) {
          map.addSource(layer.id, {
            type: "geojson",
            data: EMPTY_COLLECTION,
          });
        } else {
          (existing as GeoJSONSource).setData(EMPTY_COLLECTION);
        }
      }

      const populationLayers = overlayLayers.filter((layer) =>
        isPopulationLayerId(layer.id),
      );
      const otherLayers = overlayLayers.filter(
        (layer) => !isPopulationLayerId(layer.id),
      );

      for (const layer of populationLayers) {
        if (!map.getLayer(`${layer.id}-fill`)) {
          addPopulationLayers(map, layer.id, labelLayerId);
        }
      }
      for (const layer of otherLayers) {
        if (!map.getLayer(layer.id)) {
          addSimpleOverlayLayer(map, layer, labelLayerId);
        }
      }
      try {
        addCartographyLayers(map, labelLayerId);
      } catch (error: unknown) {
        console.error(error);
      }
      if (map.getLayer(CITY_BOUNDARY_LAYER_ID)) {
        map.moveLayer(CITY_BOUNDARY_LAYER_ID, labelLayerId);
      }
      applyVisibility(map, visibilityRef.current);
      setLoadedMap(map);

      for (const layerId of POPULATION_CLICK_LAYER_IDS) {
        map.on("click", layerId, onPopulationClick);
        map.on("mouseenter", layerId, showPointerCursor);
        map.on("mouseleave", layerId, updateCursorOnLeave);
      }
      // Registered last, so a community wins over the population layer below it.
      map.on("click", INDIGENOUS_COMMUNITIES_FILL_ID, onCommunityClick);
      map.on("mouseenter", INDIGENOUS_COMMUNITIES_FILL_ID, showPointerCursor);
      map.on("mouseleave", INDIGENOUS_COMMUNITIES_FILL_ID, updateCursorOnLeave);
      // Points come after every area, for the same reason.
      map.on("click", FACILITY_LAYER_IDS, onFacilityClick);
      map.on("mouseenter", FACILITY_LAYER_IDS, showPointerCursor);
      map.on("mouseleave", FACILITY_LAYER_IDS, updateCursorOnLeave);

      void Promise.all(
        overlayLayers.map(async (layer) => {
          try {
            const data = await loadLayerData(layer);
            if (mapRef.current !== map) {
              return;
            }
            layerDataRef.current[layer.id] = data;
            const source = map.getSource(layer.id);
            if (source) {
              (source as GeoJSONSource).setData(data);
            }
          } catch (error: unknown) {
            console.error(error);
          }
        }),
      );

      void fetch(SATELLITE_META_URL)
        .then(async (response) => {
          if (!response.ok) {
            throw new Error(
              `Failed to load ${SATELLITE_META_URL}: ${response.status}`,
            );
          }
          return (await response.json()) as SatelliteMeta;
        })
        .then((meta) => {
          if (mapRef.current !== map) {
            return;
          }
          setSatelliteCaptureDate(captureDateFromMeta(meta));
        })
        .catch((error: unknown) => {
          console.error(error);
        });
    });

    return () => {
      for (const layerId of POPULATION_CLICK_LAYER_IDS) {
        map.off("click", layerId, onPopulationClick);
        map.off("mouseenter", layerId, showPointerCursor);
        map.off("mouseleave", layerId, updateCursorOnLeave);
      }
      map.off("click", INDIGENOUS_COMMUNITIES_FILL_ID, onCommunityClick);
      map.off("mouseenter", INDIGENOUS_COMMUNITIES_FILL_ID, showPointerCursor);
      map.off("mouseleave", INDIGENOUS_COMMUNITIES_FILL_ID, updateCursorOnLeave);
      map.off("click", FACILITY_LAYER_IDS, onFacilityClick);
      map.off("mouseenter", FACILITY_LAYER_IDS, showPointerCursor);
      map.off("mouseleave", FACILITY_LAYER_IDS, updateCursorOnLeave);
      popupRef.current?.remove();
      setLoadedMap(null);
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

    // Close the popup only when the layer it describes is turned off.
    const popupLayerId = popupLayerIdRef.current;
    if (popupLayerId && !visibility[popupLayerId]) {
      popupRef.current?.remove();
      popupRef.current = null;
      popupLayerIdRef.current = null;
    }
  }, [visibility]);

  // The neighborhoods tint would change the indicator colors, so keep only the
  // outline while an indicator is shown.
  const indicatorShown = activeIndicator !== null;
  useEffect(() => {
    loadedMap?.setPaintProperty(
      NEIGHBORHOODS_LAYER_ID,
      "fill-opacity",
      indicatorShown ? 0 : NEIGHBORHOODS_FILL_OPACITY,
    );
  }, [loadedMap, indicatorShown]);

  return (
    <div className="relative flex h-full w-full flex-col">
      <div className="relative min-h-0 flex-1">
        <div ref={containerRef} className="h-full w-full" />
        <RoadSurfaceLegend visibility={visibility} />
        <div
          className={`pointer-events-none absolute left-3 top-14 z-10 space-y-2 text-[11px] leading-snug text-zinc-800 md:top-3 ${
            roadsOn
              ? "max-w-[min(18rem,calc(100%-12.5rem))]"
              : "max-w-[min(18rem,calc(100%-4.5rem))]"
          }`}
        >
          {satelliteOn ? (
            <div className="rounded-md border border-zinc-200 bg-white/95 px-2 py-1.5 shadow-sm">
              <p>Capture date {satelliteCaptureDate}</p>
              <p>{SATELLITE_LICENSE_NOTICE}</p>
            </div>
          ) : null}
          {loadedMap
            ? POINT_LAYER_IDS.filter(
                (id) => visibility[id] && availablePoints.includes(id),
              ).map((id) => (
                <PointOverlay
                  key={id}
                  map={loadedMap}
                  layerId={id}
                  filter={businessFilter}
                  meta={pointsMeta}
                />
              ))
            : null}
        </div>
      </div>
      <PopulationLegend
        visibility={visibility}
        onShowAllParaguay={showAllParaguay}
      />
      {loadedMap && activeIndicator ? (
        <IndicatorOverlay
          key={activeIndicator.key}
          map={loadedMap}
          active={activeIndicator}
          beforeLayerId={FLOOD_LAYER_ID}
          legendOpen={legendOpen}
          onToggleLegend={() => setLegendOpen((open) => !open)}
          onClear={onClearIndicator}
          onBoundaryError={onIndicatorError}
        />
      ) : null}
    </div>
  );
}