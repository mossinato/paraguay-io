"use client";

import {
  ROAD_NETWORK_LAYER_ID,
  ROAD_SURFACE_LEGEND_ITEMS,
} from "@/lib/road-surface";
import type { LayerVisibility } from "@/lib/layers";

type RoadSurfaceLegendProps = {
  visibility: LayerVisibility;
};

function legendDashArray(
  dashArray: readonly [number, number] | null,
): string | undefined {
  if (!dashArray) {
    return undefined;
  }
  return `${dashArray[0] * 2} ${dashArray[1] * 2}`;
}

export function RoadSurfaceLegend({ visibility }: RoadSurfaceLegendProps) {
  if (!visibility[ROAD_NETWORK_LAYER_ID]) {
    return null;
  }

  return (
    // Sits under the zoom controls: the bottom corners hold the map attribution
    // and the choropleth legends.
    <div className="pointer-events-none absolute right-2.5 top-27 z-10 rounded-lg border border-zinc-200 bg-white/95 p-3 text-xs text-zinc-800 shadow-md backdrop-blur-sm">
      <p className="font-medium text-zinc-900">Road surface</p>
      <ul className="mt-2 space-y-1.5">
        {ROAD_SURFACE_LEGEND_ITEMS.map((item) => (
          <li key={item.label} className="flex items-center gap-2">
            <svg
              className="h-2 w-8 shrink-0"
              viewBox="0 0 32 8"
              aria-hidden
            >
              <line
                x1="0"
                y1="4"
                x2="32"
                y2="4"
                stroke={item.color}
                strokeWidth="2.5"
                strokeLinecap="butt"
                strokeDasharray={legendDashArray(item.dashArray)}
              />
            </svg>
            <span>{item.label}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
