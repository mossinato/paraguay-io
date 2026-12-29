import type { ExpressionSpecification } from "maplibre-gl";

import type {
  Indicator,
  IndicatorBasis,
  IndicatorGeography,
  IndicatorPalette,
  IndicatorSummary,
} from "./schema";

/** Light to dark, seven stops each. The classes sample them evenly. */
const PALETTES: Record<IndicatorPalette, readonly string[]> = {
  blue: ["#eff6ff", "#cfe1f5", "#9ec7e6", "#64a6d3", "#3682bd", "#175c9c", "#08306b"],
  teal: ["#edf8f6", "#c8e9e2", "#93d2c6", "#58b3a5", "#2b8f84", "#0f6b63", "#043f3b"],
  purple: ["#fbf0f7", "#efcfe4", "#dea3cd", "#c66fb1", "#a53f95", "#7a1c78", "#48084f"],
  green: ["#f4faea", "#d7edbd", "#aedb8d", "#78c166", "#42a049", "#1c7a35", "#00441b"],
  orange: ["#fff6e5", "#fee0b0", "#fdc177", "#f89a43", "#e3701a", "#b34a08", "#6d2904"],
  brown: ["#faf4ec", "#ecdcc4", "#d9bd95", "#bf9667", "#9d7044", "#754d2b", "#472b15"],
};

export const NO_DATA_COLOR = "#a1a1aa";
export const NO_DATA_CLASS = -1;

export const BASIS_LABELS: Record<IndicatorBasis, string> = {
  census: "Census",
  model_estimate: "Estimate",
  survey_estimate: "Survey estimate",
  projection: "Projection",
  classification: "Classification",
  point_count: "Point count",
};

export type Area = { code: string; name: string; parent: string | null };

/** Area codes in each class, in legend order, and the codes without a value. */
export type IndicatorClasses = { byClass: string[][]; noData: string[] };

type NumberFormat = { decimals: number; unit_suffix: string };

export function classColors(
  palette: IndicatorPalette,
  classCount: number,
): string[] {
  const stops = PALETTES[palette];
  if (classCount <= 1) {
    return [stops[3]];
  }
  return Array.from(
    { length: classCount },
    (_, index) =>
      stops[Math.round((index * (stops.length - 1)) / (classCount - 1))],
  );
}

/** A value equal to a break belongs to the higher class. */
export function classIndexOf(value: number | null, breaks: number[]): number {
  if (value === null) {
    return NO_DATA_CLASS;
  }
  return breaks.filter((lowerBound) => value >= lowerBound).length;
}

export function formatValue(
  value: number,
  { decimals, unit_suffix: suffix }: NumberFormat,
): string {
  const smallest = 10 ** -decimals;
  if (value > 0 && value < smallest / 2) {
    return `<${smallest.toFixed(decimals)}${suffix}`;
  }
  const text = new Intl.NumberFormat("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  }).format(value);
  return `${text}${suffix}`;
}

export function classLabels(breaks: number[], suffix: string): string[] {
  const unit = suffix === "%" ? "%" : "";
  const text = (value: number) =>
    new Intl.NumberFormat("en-US", { maximumFractionDigits: 4 }).format(value);
  return [
    `Under ${text(breaks[0])}${unit}`,
    ...breaks
      .slice(1)
      .map((upper, index) => `${text(breaks[index])} to ${text(upper)}${unit}`),
    `${text(breaks[breaks.length - 1])}${unit} or more`,
  ];
}

export function legendLabels(indicator: Omit<IndicatorSummary, "path">): string[] {
  const { breaks, labels } = indicator.classification;
  return labels ?? classLabels(breaks, indicator.unit_suffix);
}

/** An ordered level has no meaningful number, so its class label is shown. */
export function formatIndicatorValue(
  value: number,
  indicator: Omit<IndicatorSummary, "path">,
): string {
  if (indicator.unit === "level") {
    const { breaks } = indicator.classification;
    return legendLabels(indicator)[classIndexOf(value, breaks)];
  }
  return formatValue(value, indicator);
}

export function classifyAreas(indicator: Indicator): IndicatorClasses {
  const { breaks } = indicator.classification;
  const byClass: string[][] = Array.from(
    { length: breaks.length + 1 },
    () => [],
  );
  const noData: string[] = [];
  for (const [code, value] of Object.entries(indicator.values)) {
    const index = classIndexOf(value, breaks);
    (index === NO_DATA_CLASS ? noData : byClass[index]).push(code);
  }
  return { byClass, noData };
}

/** Areas whose estimate is above the reliability limit the source sets. */
export function unreliableAreas({
  reliability,
  details,
  values,
}: Indicator): string[] {
  if (!reliability) {
    return [];
  }
  const measure = details?.find(({ id }) => id === reliability.detail)?.values;
  return Object.keys(values).filter(
    (code) =>
      values[code] !== null && (measure?.[code] ?? 0) > reliability.limit,
  );
}

/** Identify a clicked boundary feature by its official code. */
export function areaFromProperties(
  properties: GeoJSON.GeoJsonProperties,
  geography: IndicatorGeography,
): Area {
  const text = (key: string) => String(properties?.[key] ?? "");
  const code = geography.code_properties.map(text).join("");
  return {
    code,
    name:
      geography.area_names?.[code] ?? (text(geography.name_property) || code),
    parent: geography.parent_name_property
      ? text(geography.parent_name_property)
      : null,
  };
}

/*
 * The join runs in the map style: features carry only their official code, and
 * these expressions look the code up. That works the same for GeoJSON and for
 * vector tiles, where the page never holds the features.
 */
function codeExpression(geography: IndicatorGeography): ExpressionSpecification {
  return [
    "concat",
    ...geography.code_properties.map(
      (key): ExpressionSpecification => ["to-string", ["get", key]],
    ),
  ];
}

/** Areas the indicator does not list get the "No data" color. */
export function areaColorExpression(
  geography: IndicatorGeography,
  classes: IndicatorClasses,
  colors: string[],
): ExpressionSpecification | string {
  const branches = classes.byClass.flatMap((codes, index) =>
    codes.length > 0 ? [codes, colors[index]] : [],
  );
  if (branches.length === 0) {
    return NO_DATA_COLOR;
  }
  return [
    "match",
    codeExpression(geography),
    ...branches,
    NO_DATA_COLOR,
  ] as unknown as ExpressionSpecification;
}

/** Dim every area outside the class picked in the legend. */
export function areaOpacityExpression(
  geography: IndicatorGeography,
  classes: IndicatorClasses,
  selectedClass: number | null,
): ExpressionSpecification | number {
  const shown = 0.75;
  const dimmed = 0.08;
  if (selectedClass === null) {
    return shown;
  }
  const codes =
    selectedClass === NO_DATA_CLASS
      ? classes.noData
      : (classes.byClass[selectedClass] ?? []);
  if (codes.length === 0) {
    return dimmed;
  }
  return ["match", codeExpression(geography), codes, shown, dimmed];
}

export function escapeHtml(value: string): string {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

export function formatRange(
  [lower, upper]: [number, number],
  format: NumberFormat,
): string {
  return `${formatValue(lower, format)} to ${formatValue(upper, format)}`;
}

export function indicatorPopupHtml(
  area: Area,
  indicator: Indicator,
  missingReasons: Record<string, string>,
  codeNote?: string,
): string {
  const muted = 'style="color:#52525b"';
  const row = (label: string, text: string) =>
    `<p style="margin:0.25rem 0;font-size:0.8125rem;line-height:1.35"><span ${muted}>${escapeHtml(label)}:</span> ${escapeHtml(text)}</p>`;
  const rows = [
    `<p style="margin:0;padding-right:1rem;font-weight:600;font-size:0.9375rem">${escapeHtml(area.name)}</p>`,
  ];
  if (area.parent) {
    rows.push(
      `<p style="margin:0;font-size:0.8125rem;color:#52525b">${escapeHtml(area.parent)}</p>`,
    );
  }

  const value = indicator.values[area.code] ?? null;
  if (value === null) {
    const reason = missingReasons[indicator.missing[area.code]] ?? "Not available";
    rows.push(row(indicator.label, "No data"), row("Reason", reason));
  } else {
    const estimate =
      indicator.basis === "census"
        ? ""
        : ` <span ${muted}>${escapeHtml(BASIS_LABELS[indicator.basis])}</span>`;
    rows.push(
      `<p style="margin:0.35rem 0 0.25rem;font-size:0.8125rem;line-height:1.35"><span ${muted}>${escapeHtml(indicator.label)}</span><br /><strong style="font-size:1.125rem">${escapeHtml(formatIndicatorValue(value, indicator))}</strong>${estimate}</p>`,
    );
    if (indicator.reliability && unreliableAreas(indicator).includes(area.code)) {
      rows.push(
        `<p style="margin:0.25rem 0;font-size:0.8125rem;line-height:1.35;font-weight:600;color:#92400e">${escapeHtml(indicator.reliability.label)}</p>`,
      );
    }
    const interval = indicator.intervals?.[area.code];
    if (interval) {
      rows.push(
        row(
          indicator.interval_label ?? "Limits",
          formatRange(interval, indicator),
        ),
      );
    }
  }

  for (const detail of indicator.details ?? []) {
    const detailValue = detail.values[area.code];
    if (detailValue !== null && detailValue !== undefined) {
      // The label already says who is counted.
      const suffix = ["people", "dwellings"].includes(detail.unit)
        ? ""
        : detail.unit_suffix;
      rows.push(row(detail.label, formatValue(detailValue, { ...detail, unit_suffix: suffix })));
    }
  }
  if (indicator.reference) {
    rows.push(
      row(
        `${indicator.reference.label} overall`,
        formatIndicatorValue(indicator.reference.value, indicator),
      ),
    );
  }
  const small = (text: string) =>
    `<p style="margin:0.4rem 0 0;font-size:0.6875rem;line-height:1.35;color:#52525b">${escapeHtml(text)}</p>`;
  if (indicator.warning) {
    rows.push(small(indicator.warning));
  }
  rows.push(
    small(
      `${BASIS_LABELS[indicator.basis]}, ${indicator.year}. ${indicator.source.name}, ${indicator.source.table}.`,
    ),
  );
  if (codeNote) {
    rows.push(small(`${area.code} (${codeNote})`));
  }
  return rows.join("");
}
