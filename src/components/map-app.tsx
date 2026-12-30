"use client";

import dynamic from "next/dynamic";
import { useCallback, useState } from "react";

import { LayerSidebar } from "@/components/layer-sidebar";
import {
  useIndicatorSelection,
  type IndicatorSelection,
} from "@/lib/indicators/use-indicator-selection";
import { defaultLayerVisibility } from "@/lib/layers";
import { ALL_BUSINESSES } from "@/lib/point-layers";
import { usePointLayers } from "@/lib/use-point-layers";
import {
  POPULATION_DEPARTMENTS_LAYER_ID,
  POPULATION_DISTRICTS_LAYER_ID,
  isPopulationLayerId,
} from "@/lib/population-choropleth";

const AsuncionMap = dynamic(
  () => import("@/components/asuncion-map").then((mod) => mod.AsuncionMap),
  {
    ssr: false,
    loading: () => (
      <div className="flex h-full items-center justify-center text-sm text-zinc-500">
        Loading map…
      </div>
    ),
  },
);

export function MapApp() {
  const [visibility, setVisibility] = useState(defaultLayerVisibility);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);

  const [businessFilter, setBusinessFilter] = useState(ALL_BUSINESSES);
  const points = usePointLayers(visibility);

  const selection = useIndicatorSelection();
  const { select } = selection;

  // The population layers are choropleths too, so only one kind shows at a time.
  const selectIndicator = useCallback(
    (key: string | null) => {
      select(key);
      if (key !== null) {
        setVisibility((current) => ({
          ...current,
          [POPULATION_DEPARTMENTS_LAYER_ID]: false,
          [POPULATION_DISTRICTS_LAYER_ID]: false,
        }));
      }
    },
    [select],
  );
  const indicators: IndicatorSelection = { ...selection, select: selectIndicator };

  const onToggle = (layerId: string) => {
    if (isPopulationLayerId(layerId) && !visibility[layerId]) {
      select(null);
    }
    setVisibility((current) => ({
      ...current,
      [layerId]: !current[layerId],
    }));
  };

  return (
    <div className="relative flex h-dvh w-screen overflow-hidden bg-zinc-100">
      <div
        className={`absolute inset-y-0 left-0 z-20 md:static md:block ${
          mobileSidebarOpen ? "block" : "hidden"
        }`}
      >
        <LayerSidebar
          visibility={visibility}
          indicators={indicators}
          points={points}
          businessFilter={businessFilter}
          onBusinessFilter={setBusinessFilter}
          onToggle={onToggle}
          onClose={() => setMobileSidebarOpen(false)}
        />
      </div>
      <main className="relative min-w-0 flex-1">
        {mobileSidebarOpen ? null : (
          <button
            type="button"
            className="absolute left-3 top-3 z-10 rounded-md border border-zinc-200 bg-white px-3 py-2 text-sm font-medium text-zinc-800 shadow-sm md:hidden"
            onClick={() => setMobileSidebarOpen(true)}
          >
            Show layers
          </button>
        )}
        <AsuncionMap
          visibility={visibility}
          activeIndicator={selection.active}
          onClearIndicator={() => select(null)}
          onIndicatorError={selection.fail}
          businessFilter={businessFilter}
          availablePoints={points.available}
          pointsMeta={points.meta}
        />
      </main>
    </div>
  );
}
