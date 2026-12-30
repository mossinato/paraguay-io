/**
 * Placement shared by the choropleth legends. On narrow screens the legend is
 * docked under the map, so it cannot cover the attribution or a popup. On wide
 * screens it floats over the bottom left corner.
 */
export const LEGEND_PANEL_CLASS =
  "z-10 max-h-[45%] shrink-0 overflow-y-auto border-t border-zinc-200 bg-white/95 p-3 text-xs text-zinc-800 lg:absolute lg:bottom-4 lg:left-4 lg:max-h-[55%] lg:rounded-lg lg:border lg:shadow-md lg:backdrop-blur-sm";
