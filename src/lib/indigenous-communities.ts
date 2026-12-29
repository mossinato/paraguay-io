export const INDIGENOUS_COMMUNITIES_LAYER_ID = "ine-indigenous-communities";
export const INDIGENOUS_COMMUNITIES_FILL_ID = `${INDIGENOUS_COMMUNITIES_LAYER_ID}-fill`;

const SOURCE_LINK =
  '<a href="https://geonode.ine.gov.py/catalogue/#/dataset/458" target="_blank" rel="noreferrer">INE Comunidades indígenas, Censo 2022</a>';

export const INDIGENOUS_COMMUNITIES_ATTRIBUTION = SOURCE_LINK;

function escapeHtml(value: string): string {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

/** Names, codes, source, and INE's terms only: no census or poverty figures. */
export function formatIndigenousCommunityPopupHtml(
  properties: GeoJSON.GeoJsonProperties,
): string {
  const text = (key: string): string => escapeHtml(String(properties?.[key] ?? "—"));
  const label = 'style="color:#71717a"';
  const row = 'style="margin:0.35rem 0;font-size:0.875rem;line-height:1.35"';
  const note = 'style="margin:0.35rem 0 0;font-size:0.75rem;line-height:1.35;color:#52525b"';

  return [
    `<p style="margin:0;padding-right:1rem;font-weight:600;font-size:0.9375rem">${text("name")}</p>`,
    `<p style="margin:0.15rem 0 0;font-size:0.875rem;color:#3f3f46">${text("district_name")}, ${text("department_name")}</p>`,
    `<p ${row}><span ${label}>Locality code:</span> ${text("clave_bar")}</p>`,
    `<p ${row}><span ${label}>District code:</span> ${text("clave_dist")}</p>`,
    `<p ${row}><span ${label}>Source:</span> ${SOURCE_LINK}</p>`,
    `<p ${note}>Approximate limits, no legal standing.</p>`,
    `<p ${note}>INE use note: for statistical use only (“su uso es exclusivo para fines estadísticos”).</p>`,
  ].join("");
}
