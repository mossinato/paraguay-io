import type { Map as MapLibreMap, Popup } from "maplibre-gl";

const MARGIN = 8;

/** How far to move a span so it fits, keeping its start visible if it cannot. */
function overflow(
  start: number,
  end: number,
  viewStart: number,
  viewEnd: number,
): number {
  const before = start - MARGIN - viewStart;
  const after = end + MARGIN - viewEnd;
  return before < 0 ? before : Math.max(0, Math.min(after, before));
}

/**
 * MapLibre picks the side of the clicked point with the most room, but on a
 * small map the popup can still be cut off. Move the map by what is missing.
 */
export function keepPopupInView(map: MapLibreMap, popup: Popup): void {
  const container = map.getContainer();
  const view = container.getBoundingClientRect();
  const box = popup.getElement().getBoundingClientRect();
  // Focusing the close button scrolls the container to a popup that is cut off.
  // MapLibre undoes that a moment later, so measure as if it had not happened.
  const { scrollLeft, scrollTop } = container;
  const x = overflow(
    box.left + scrollLeft,
    box.right + scrollLeft,
    view.left,
    view.right,
  );
  const y = overflow(
    box.top + scrollTop,
    box.bottom + scrollTop,
    view.top,
    view.bottom,
  );
  if (x !== 0 || y !== 0) {
    map.panBy([x, y], { duration: 250 });
  }
}
