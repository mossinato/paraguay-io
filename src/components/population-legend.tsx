"use client";

import {
  DENSITY_BREAKS,
  DENSITY_COLORS,
  POPULATION_DEPARTMENTS_LAYER_ID,
  POPULATION_DISTRICTS_LAYER_ID,
} from "@/lib/population-choropleth";
import type { LayerVisibility } from "@/lib/layers";

type PopulationLegendProps = {
  visibility: LayerVisibility;
  /** Leave room for the road surface legend in the opposite corner. */
  besideRoadLegend: boolean;
  onShowAllParaguay: () => void;
};

export function PopulationLegend({
  visibility,
  besideRoadLegend,
  onShowAllParaguay,
}: PopulationLegendProps) {
  const departmentsOn = Boolean(visibility[POPULATION_DEPARTMENTS_LAYER_ID]);
  const districtsOn = Boolean(visibility[POPULATION_DISTRICTS_LAYER_ID]);

  if (!departmentsOn && !districtsOn) {
    return null;
  }

  return (
    <div
      className={`pointer-events-auto absolute bottom-4 left-4 z-10 rounded-lg border border-zinc-200 bg-white/95 p-3 text-xs text-zinc-800 shadow-md backdrop-blur-sm ${
        besideRoadLegend
          ? "max-w-[min(20rem,calc(100%-12.5rem))]"
          : "max-w-xs"
      }`}
    >
      <p className="font-medium text-zinc-900">
        Residents per km² (2022 census)
      </p>
      <div
        className="mt-2 flex h-3 w-full overflow-hidden rounded-sm border border-zinc-200"
        aria-hidden
      >
        {DENSITY_COLORS.map((color) => (
          <span
            key={color}
            className="min-w-0 flex-1"
            style={{ backgroundColor: color }}
          />
        ))}
      </div>
      <div className="mt-1 flex justify-between text-[10px] text-zinc-500">
        <span>0</span>
        <span>{DENSITY_BREAKS[DENSITY_BREAKS.length - 1]}+ per km²</span>
      </div>
      {districtsOn ? (
        <p className="mt-2 text-[11px] leading-snug text-zinc-600">
          Six districts without INE polygons appear as circles sized by total
          population (density not shown).
        </p>
      ) : null}
      <button
        type="button"
        className="mt-3 w-full rounded-md border border-zinc-300 bg-white px-2 py-1.5 text-xs font-medium text-zinc-800 hover:bg-zinc-50"
        onClick={onShowAllParaguay}
      >
        Show all of Paraguay
      </button>
    </div>
  );
}