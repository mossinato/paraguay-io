import {
  addProtocol,
  type ExpressionSpecification,
  type FilterSpecification,
  type LayerSpecification,
  type Map as MapLibreMap,
  type PointLike,
} from "maplibre-gl";
import { Protocol } from "pmtiles";
import { z } from "zod";

/**
 * Single business and dwelling locations from INE. The tiles are not in the
 * public repository, so a server may lack them. See
 * scripts/export_asuncion_points.py.
 */
export const BUSINESSES_LAYER_ID = "poi-commercial";
export const DWELLINGS_LAYER_ID = "occupied-dwellings";
export const POINT_LAYER_IDS = [BUSINESSES_LAYER_ID, DWELLINGS_LAYER_ID] as const;
export type PointLayerId = (typeof POINT_LAYER_IDS)[number];

export const POINTS_META_URL = "/data/asuncion/points.meta.json";
export const DWELLINGS_MIN_ZOOM = 15;

const TILES: Record<PointLayerId, { url: string; sourceLayer: string }> = {
  [BUSINESSES_LAYER_ID]: {
    url: "/data/asuncion/points/businesses.pmtiles",
    sourceLayer: "businesses",
  },
  [DWELLINGS_LAYER_ID]: {
    url: "/data/asuncion/points/dwellings.pmtiles",
    sourceLayer: "dwellings",
  },
};

export const SECTOR_COLORS: Record<string, string> = {
  commerce: "#c2410c",
  services: "#7c3aed",
  industry: "#18181b",
};
const UNKNOWN_SECTOR_COLOR = "#71717a";

const labelSchema = z.object({ id: z.string(), label: z.string() });

export const pointsMetaSchema = z.object({
  year: z.number().int(),
  businesses: z.object({
    count: z.number().int(),
    sectors: z.array(labelSchema),
    groups: z.array(labelSchema),
    /** Businesses by sector, then by activity group. */
    counts: z.record(z.string(), z.record(z.string(), z.number().int())),
  }),
  dwellings: z.object({ count: z.number().int() }),
});

export type PointsMeta = z.infer<typeof pointsMetaSchema>;

/** `null` shows every sector or activity group. */
export type BusinessFilter = { sector: string | null; group: string | null };

export const ALL_BUSINESSES: BusinessFilter = { sector: null, group: null };

export function isPointLayerId(id: string): id is PointLayerId {
  return (POINT_LAYER_IDS as readonly string[]).includes(id);
}

export function pointTilesUrl(id: PointLayerId): string {
  return TILES[id].url;
}

export function countBusinesses(
  { businesses }: PointsMeta,
  { sector, group }: BusinessFilter,
): number {
  return Object.entries(businesses.counts)
    .filter(([id]) => sector === null || id === sector)
    .flatMap(([, groups]) => Object.entries(groups))
    .filter(([id]) => group === null || id === group)
    .reduce((total, [, count]) => total + count, 0);
}

export function businessFilterExpression({
  sector,
  group,
}: BusinessFilter): FilterSpecification {
  const conditions: ExpressionSpecification[] = [];
  if (sector !== null) {
    conditions.push(["==", ["get", "sector"], sector]);
  }
  if (group !== null) {
    conditions.push(["==", ["get", "group"], group]);
  }
  return ["all", ...conditions];
}

function styleLayer(id: PointLayerId, filter: BusinessFilter): LayerSpecification {
  const shared = {
    id,
    type: "circle" as const,
    source: id,
    "source-layer": TILES[id].sourceLayer,
  };
  if (id === DWELLINGS_LAYER_ID) {
    return {
      ...shared,
      minzoom: DWELLINGS_MIN_ZOOM,
      paint: {
        "circle-color": "#0369a1",
        "circle-opacity": 0.7,
        "circle-radius": ["interpolate", ["linear"], ["zoom"], 15, 2, 18, 5],
      },
    };
  }
  return {
    ...shared,
    filter: businessFilterExpression(filter),
    paint: {
      "circle-color": [
        "match",
        ["get", "sector"],
        ...Object.entries(SECTOR_COLORS).flat(),
        UNKNOWN_SECTOR_COLOR,
      ] as unknown as ExpressionSpecification,
      "circle-radius": ["interpolate", ["linear"], ["zoom"], 11, 1.5, 14, 3.5, 17, 7],
      "circle-stroke-color": "#ffffff",
      "circle-stroke-width": ["interpolate", ["linear"], ["zoom"], 12, 0, 14, 1],
    },
  };
}

let protocolRegistered = false;

export function addPointLayer(
  map: MapLibreMap,
  id: PointLayerId,
  filter: BusinessFilter,
): void {
  if (!protocolRegistered) {
    addProtocol("pmtiles", new Protocol().tile);
    protocolRegistered = true;
  }
  if (!map.getSource(id)) {
    map.addSource(id, {
      type: "vector",
      url: `pmtiles://${window.location.origin}${TILES[id].url}`,
      attribution:
        '<a href="https://portalgeoestad.ine.gov.py/" target="_blank" rel="noreferrer">INE, Portal Geoestadístico 2022</a>',
    });
  }
  // Businesses stay on top, because only they can be clicked.
  const before =
    id === DWELLINGS_LAYER_ID && map.getLayer(BUSINESSES_LAYER_ID)
      ? BUSINESSES_LAYER_ID
      : undefined;
  map.addLayer(styleLayer(id, filter), before);
}

export function removePointLayer(map: MapLibreMap, id: PointLayerId): void {
  // A removed map has no style left to clean up.
  if (!map.style) {
    return;
  }
  if (map.getLayer(id)) {
    map.removeLayer(id);
  }
  if (map.getSource(id)) {
    map.removeSource(id);
  }
}

/** A click on a business must not also open the popup of the area below it. */
export function businessAt(map: MapLibreMap, point: PointLike): boolean {
  return (
    map.getLayer(BUSINESSES_LAYER_ID) !== undefined &&
    map.queryRenderedFeatures(point, { layers: [BUSINESSES_LAYER_ID] }).length > 0
  );
}

const ACTIVITY_WITHHELD = "Not shown, because the text may name a person";

export type BusinessDetails = {
  sector: string;
  activity: string;
  group: string | null;
};

/** What the popup says about one business. */
export function businessDetails(
  properties: GeoJSON.GeoJsonProperties,
  meta: PointsMeta | null,
): BusinessDetails {
  const label = (items: { id: string; label: string }[] | undefined, id: unknown) =>
    items?.find((item) => item.id === id)?.label ?? String(id ?? "Unknown");
  const text = properties?.activity;
  const group = properties?.group;
  return {
    sector: label(meta?.businesses.sectors, properties?.sector),
    activity:
      typeof text === "string" && text
        ? text.charAt(0) + text.slice(1).toLocaleLowerCase("es")
        : ACTIVITY_WITHHELD,
    group: group === "other" ? null : label(meta?.businesses.groups, group),
  };
}
