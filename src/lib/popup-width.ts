/**
 * The widest a popup may be on this map. MapLibre moves a popup to the side of the point
 * that fits only if the popup is under two thirds of the map width.
 */
export function popupMaxWidth(container: HTMLElement): string {
  return `${Math.min(280, Math.floor(container.clientWidth * 0.6))}px`;
}
