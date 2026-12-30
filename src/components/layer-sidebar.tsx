"use client";

import { PointLayerPanel } from "@/components/point-layer-panel";
import { IndicatorPicker } from "@/components/indicator-picker";
import type { IndicatorSelection } from "@/lib/indicators/use-indicator-selection";
import { MAP_LAYERS, type LayerVisibility } from "@/lib/layers";
import { isPointLayerId, type BusinessFilter } from "@/lib/point-layers";
import type { PointLayers } from "@/lib/use-point-layers";

type LayerSidebarProps = {
  visibility: LayerVisibility;
  indicators: IndicatorSelection;
  points: PointLayers;
  businessFilter: BusinessFilter;
  onBusinessFilter: (filter: BusinessFilter) => void;
  onToggle: (layerId: string) => void;
  onClose: () => void;
};

export function LayerSidebar({
  visibility,
  indicators,
  points,
  businessFilter,
  onBusinessFilter,
  onToggle,
  onClose,
}: LayerSidebarProps) {
  return (
    <aside className="flex h-full w-72 shrink-0 flex-col border-r border-zinc-200 bg-white shadow-lg md:shadow-none">
      <div className="border-b border-zinc-200 px-4 py-4">
        <div className="flex items-start justify-between gap-3">
          <div>
            <p className="text-xs font-semibold uppercase tracking-[0.16em] text-zinc-500">
              Paraguay-io
            </p>
            <h1 className="mt-1 text-lg font-semibold text-zinc-900">Asunción</h1>
          </div>
          <button
            type="button"
            className="rounded-md px-2 py-1 text-sm text-zinc-600 hover:bg-zinc-100 md:hidden"
            onClick={onClose}
          >
            Close
          </button>
        </div>
        <p className="mt-1 text-sm text-zinc-600">
          Toggle map layers for commercial location analysis.
        </p>
      </div>
      <nav className="flex-1 overflow-y-auto px-3 py-3" aria-label="Map layers">
        <h2 className="px-2 pb-1 text-xs font-semibold text-zinc-600">Layers</h2>
        <ul className="space-y-1">
          {MAP_LAYERS.map((layer) => {
            const checked = Boolean(visibility[layer.id]);
            return (
              <li key={layer.id}>
                <label className="flex cursor-pointer items-center gap-3 rounded-md px-2 py-2 text-sm text-zinc-800 hover:bg-zinc-50">
                  <input
                    type="checkbox"
                    className="h-4 w-4 shrink-0 rounded border-zinc-300"
                    checked={checked}
                    onChange={() => onToggle(layer.id)}
                  />
                  <span>
                    {layer.label}
                    {layer.swatch ? (
                      <span
                        className="ml-1.5 inline-block h-2.5 w-2.5 rounded-full"
                        style={{ backgroundColor: layer.swatch }}
                        aria-hidden
                      />
                    ) : null}
                    {layer.note ? (
                      <span className="block text-xs leading-snug text-zinc-500">
                        {layer.note}
                      </span>
                    ) : null}
                  </span>
                </label>
                {checked && isPointLayerId(layer.id) ? (
                  <PointLayerPanel
                    layerId={layer.id}
                    points={points}
                    filter={businessFilter}
                    onFilter={onBusinessFilter}
                  />
                ) : null}
              </li>
            );
          })}
        </ul>
        <h2 className="mt-4 border-t border-zinc-200 px-2 pb-2 pt-4 text-xs font-semibold text-zinc-600">
          Indicators
        </h2>
        <IndicatorPicker selection={indicators} />
      </nav>
    </aside>
  );
}
