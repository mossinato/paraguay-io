import {
  indicatorIndexSchema,
  indicatorSchema,
  type Indicator,
  type IndicatorGeography,
  type IndicatorSummary,
  type IndicatorTheme,
} from "./schema";

/** One generated index per region. See docs/INDICATOR_FORMAT.md. */
export const INDICATOR_INDEX_URLS = [
  "/data/asuncion/indicators/index.json",
  "/data/paraguay/indicators/index.json",
] as const;

export type CatalogEntry = IndicatorSummary & {
  /** Unique across regions and geography levels. */
  key: string;
  url: string;
};

export type IndicatorCatalog = {
  themes: IndicatorTheme[];
  geographies: Record<string, IndicatorGeography>;
  missingReasons: Record<string, string>;
  entries: CatalogEntry[];
  /** True when a published region index could not be read. */
  incomplete: boolean;
};

class NotFoundError extends Error {}

async function fetchJson(url: string): Promise<unknown> {
  const response = await fetch(url);
  if (response.status === 404) {
    throw new NotFoundError(`${url} is not published`);
  }
  if (!response.ok) {
    throw new Error(`Failed to load ${url}: ${response.status}`);
  }
  return response.json();
}

/** Load every region index. A failed region does not hide the others. */
export async function loadIndicatorCatalog(): Promise<IndicatorCatalog> {
  const results = await Promise.allSettled(
    INDICATOR_INDEX_URLS.map(async (url) => ({
      url,
      index: indicatorIndexSchema.parse(await fetchJson(url)),
    })),
  );
  const catalog: IndicatorCatalog = {
    themes: [],
    geographies: {},
    missingReasons: {},
    entries: [],
    incomplete: false,
  };
  for (const result of results) {
    if (result.status === "rejected") {
      // A region has no index until its first indicator is published.
      if (!(result.reason instanceof NotFoundError)) {
        console.error(result.reason);
        catalog.incomplete = true;
      }
      continue;
    }
    const { url, index } = result.value;
    const base = url.slice(0, url.lastIndexOf("/") + 1);
    for (const theme of index.themes) {
      if (!catalog.themes.some(({ id }) => id === theme.id)) {
        catalog.themes.push(theme);
      }
    }
    for (const geography of index.geographies) {
      catalog.geographies[geography.id] = geography;
    }
    Object.assign(catalog.missingReasons, index.missing_reasons);
    catalog.entries.push(
      ...index.indicators.map((summary) => ({
        ...summary,
        key: `${summary.geography}/${summary.id}`,
        url: `${base}${summary.path}`,
      })),
    );
  }
  if (catalog.entries.length === 0) {
    throw new Error("No indicator index could be loaded");
  }
  return catalog;
}

export async function loadIndicator(entry: CatalogEntry): Promise<Indicator> {
  return indicatorSchema.parse(await fetchJson(entry.url));
}
