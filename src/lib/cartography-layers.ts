import {
  addProtocol,
  type LayerSpecification,
  type Map as MapLibreMap,
} from "maplibre-gl";
import { PMTiles, Protocol } from "pmtiles";

import {
  INDIGENOUS_COMMUNITIES_ATTRIBUTION,
  INDIGENOUS_COMMUNITIES_FILL_ID,
  INDIGENOUS_COMMUNITIES_LAYER_ID,
} from "@/lib/indigenous-communities";
import {
  CARTOGRAPHY_LAYERS,
  type CartographyLayerId,
  type LayerVisibility,
} from "@/lib/layers";
import { SharedRangeSource } from "@/lib/pmtiles-source";
import {
  FACILITIES_ATTRIBUTION,
  facilityStyleLayers,
} from "@/lib/public-facilities";

const ATTRIBUTION =
  '<a href="https://www.ine.gov.py/microdatos/cartografia-digital-2022.php" target="_blank" rel="noreferrer">INE Cartografía Digital 2022</a>';

/** Property that identifies a feature, for joining indicators by official code. */
const JOIN_KEYS: Partial<Record<CartographyLayerId, string>> = {
  "ine-districts": "clave_dist",
  "ine-barrios": "clave_bar",
};

const LABEL_FONT = ["Noto Sans Regular"];
const LABEL_HALO = { "text-halo-color": "#ffffff", "text-halo-width": 1.5 };

type StyleLayer = Extract<
  LayerSpecification,
  { type: "fill" | "line" | "circle" | "symbol" }
>;

/** Fills and lines sit below the basemap labels. Points and names are drawn above them. */
const STYLE_LAYERS: Record<CartographyLayerId, readonly StyleLayer[]> = {
  "ine-census-blocks": [
    {
      id: "ine-census-blocks-line",
      type: "line",
      source: "ine-census-blocks",
      "source-layer": "census_blocks",
      paint: {
        "line-color": "#78716c",
        "line-width": ["interpolate", ["linear"], ["zoom"], 11, 0.3, 14, 0.9, 17, 1.6],
        "line-opacity": 0.85,
      },
    },
  ],
  "ine-main-roads": [
    {
      id: "ine-main-roads-line",
      type: "line",
      source: "ine-main-roads",
      "source-layer": "main_roads",
      layout: { "line-cap": "round", "line-join": "round" },
      paint: {
        "line-color": "#be185d",
        "line-width": [
          "interpolate",
          ["linear"],
          ["zoom"],
          6,
          ["match", ["get", "road_type"], "Ruta Nacional", 1.4, 0.6],
          14,
          ["match", ["get", "road_type"], "Ruta Nacional", 4, 2.4],
        ],
        "line-opacity": 0.85,
      },
    },
  ],
  "ine-barrios": [
    {
      id: "ine-barrios-line",
      type: "line",
      source: "ine-barrios",
      "source-layer": "barrios",
      paint: {
        "line-color": "#0f766e",
        "line-width": ["interpolate", ["linear"], ["zoom"], 6, 0.25, 11, 0.9, 15, 1.8],
        "line-opacity": ["interpolate", ["linear"], ["zoom"], 6, 0.35, 10, 1],
      },
    },
    {
      id: "ine-barrios-label",
      type: "symbol",
      source: "ine-barrios",
      "source-layer": "barrio_labels",
      minzoom: 11,
      layout: {
        "text-field": ["get", "name"],
        "text-font": LABEL_FONT,
        "text-size": 11,
        "text-max-width": 8,
      },
      paint: { "text-color": "#115e59", ...LABEL_HALO },
    },
  ],
  "ine-districts": [
    {
      id: "ine-districts-line",
      type: "line",
      source: "ine-districts",
      "source-layer": "districts",
      paint: {
        "line-color": "#0369a1",
        "line-width": ["interpolate", ["linear"], ["zoom"], 5, 0.6, 10, 1.8, 15, 3],
      },
    },
  ],
  "ine-indigenous-communities": [
    {
      // Invisible, but it lets a click anywhere inside the outline open the popup.
      id: INDIGENOUS_COMMUNITIES_FILL_ID,
      type: "fill",
      source: "ine-indigenous-communities",
      "source-layer": "indigenous_communities",
      paint: { "fill-opacity": 0 },
    },
    {
      id: "ine-indigenous-communities-line",
      type: "line",
      source: "ine-indigenous-communities",
      "source-layer": "indigenous_communities",
      paint: {
        "line-color": "#7c3aed",
        "line-width": ["interpolate", ["linear"], ["zoom"], 5, 0.8, 10, 1.6, 15, 2.6],
        // Dash-dot, because cobblestone roads are purple dashes.
        "line-dasharray": [5, 1.5, 1, 1.5],
      },
    },
    {
      id: "ine-indigenous-communities-label",
      type: "symbol",
      source: "ine-indigenous-communities",
      "source-layer": "indigenous_community_labels",
      minzoom: 9,
      layout: {
        "text-field": ["get", "name"],
        "text-font": LABEL_FONT,
        "text-size": 11,
        "text-max-width": 9,
      },
      paint: { "text-color": "#5b21b6", ...LABEL_HALO },
    },
  ],
  "ine-district-cities": [
    {
      id: "ine-district-cities-point",
      type: "circle",
      source: "ine-district-cities",
      paint: {
        "circle-color": "#0369a1",
        "circle-radius": ["interpolate", ["linear"], ["zoom"], 5, 2, 10, 5],
        "circle-stroke-color": "#ffffff",
        "circle-stroke-width": 1,
      },
    },
    {
      id: "ine-district-cities-label",
      type: "symbol",
      source: "ine-district-cities",
      minzoom: 7,
      layout: {
        "text-field": ["get", "name"],
        "text-font": LABEL_FONT,
        "text-size": 12,
        "text-anchor": "top",
        "text-offset": [0, 0.6],
      },
      paint: { "text-color": "#0c4a6e", ...LABEL_HALO },
    },
  ],
  "ine-health-2012": facilityStyleLayers("ine-health-2012"),
  "ine-schools-2012": facilityStyleLayers("ine-schools-2012"),
  "ine-police-2012": facilityStyleLayers("ine-police-2012"),
};

/** Sources that are not part of Cartografía Digital 2022. */
const OTHER_ATTRIBUTIONS: Partial<Record<CartographyLayerId, string>> = {
  [INDIGENOUS_COMMUNITIES_LAYER_ID]: INDIGENOUS_COMMUNITIES_ATTRIBUTION,
  "ine-health-2012": FACILITIES_ATTRIBUTION,
  "ine-schools-2012": FACILITIES_ATTRIBUTION,
  "ine-police-2012": FACILITIES_ATTRIBUTION,
};

/** From bottom to top. */
const DRAW_ORDER: readonly CartographyLayerId[] = [
  "ine-census-blocks",
  "ine-barrios",
  "ine-districts",
  "ine-indigenous-communities",
  "ine-main-roads",
  // Schools are the most numerous, so they go below the other places.
  "ine-schools-2012",
  "ine-health-2012",
  "ine-police-2012",
  "ine-district-cities",
];

let protocol: Protocol | undefined;

function pmtilesProtocol(): Protocol {
  if (!protocol) {
    protocol = new Protocol();
    addProtocol("pmtiles", protocol.tile);
  }
  return protocol;
}

/**
 * Add the national INE layers, all hidden. MapLibre requests tiles only while a
 * layer of that source is visible and in its zoom range, so nothing large loads
 * until someone turns a layer on.
 */
export function addCartographyLayers(map: MapLibreMap, beforeId?: string): void {
  for (const { id, dataUrl } of CARTOGRAPHY_LAYERS) {
    if (map.getSource(id)) {
      continue;
    }
    if (dataUrl.endsWith(".pmtiles")) {
      const url = `${window.location.origin}${dataUrl}`;
      pmtilesProtocol().add(new PMTiles(new SharedRangeSource(url)));
      map.addSource(id, {
        type: "vector",
        url: `pmtiles://${url}`,
        attribution: OTHER_ATTRIBUTIONS[id] ?? ATTRIBUTION,
        ...(JOIN_KEYS[id] ? { promoteId: JOIN_KEYS[id] } : {}),
      });
    } else {
      map.addSource(id, {
        type: "geojson",
        data: dataUrl,
        attribution: ATTRIBUTION,
      });
    }
  }

  for (const id of DRAW_ORDER) {
    for (const layer of STYLE_LAYERS[id]) {
      if (!map.getLayer(layer.id)) {
        map.addLayer(
          { ...layer, layout: { ...layer.layout, visibility: "none" } } as StyleLayer,
          layer.type === "line" || layer.type === "fill" ? beforeId : undefined,
        );
      }
    }
  }
}

export function applyCartographyVisibility(
  map: MapLibreMap,
  visibility: LayerVisibility,
): void {
  for (const id of DRAW_ORDER) {
    for (const layer of STYLE_LAYERS[id]) {
      if (map.getLayer(layer.id)) {
        map.setLayoutProperty(
          layer.id,
          "visibility",
          visibility[id] ? "visible" : "none",
        );
      }
    }
  }
}
