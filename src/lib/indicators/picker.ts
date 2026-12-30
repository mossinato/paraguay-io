import type { CatalogEntry } from "./data";
import type { IndicatorTheme } from "./schema";

/** Longer themes start with their groups closed, so the list stays scannable. */
export const LONG_THEME = 12;

export type PickerGroup = {
  /** Unique across themes. */
  key: string;
  label: string | null;
  entries: CatalogEntry[];
  collapsible: boolean;
};

export type PickerTheme = {
  theme: IndicatorTheme;
  count: number;
  groups: PickerGroup[];
};

function words(text: string): string[] {
  return text
    .normalize("NFD")
    .replace(/\p{M}/gu, "")
    .toLowerCase()
    .split(/[^\p{L}\p{N}]+/u)
    .filter(Boolean);
}

/** One form for singular and plural: "cars" and "car", "pharmacies" and "pharmacy". */
function singular(word: string): string {
  if (word.length <= 3) {
    return word;
  }
  if (/(ies|y)$/.test(word)) {
    return word.replace(/(ies|y)$/, "i");
  }
  return word.endsWith("s") && !word.endsWith("ss") ? word.slice(0, -1) : word;
}

function entryWords(entry: CatalogEntry, themeLabel: string): string[] {
  return words(
    `${entry.label} ${entry.group ?? ""} ${themeLabel} ${entry.description}`,
  ).map(singular);
}

/**
 * Every query word must start a word of the entry. A word of up to three
 * letters that exists as a whole word must match it whole, so "car" does not
 * return "Self-care disability" while "int" still finds "internet".
 */
function queryMatcher(
  query: string,
  texts: string[][],
): (text: string[]) => boolean {
  const parts = words(query)
    .map(singular)
    .map((part) => ({
      part,
      whole: part.length <= 3 && texts.some((text) => text.includes(part)),
    }));
  return (text) =>
    parts.every(({ part, whole }) =>
      whole
        ? text.includes(part)
        : text.some((word) => word.startsWith(part)),
    );
}

export function groupKey(entry: Pick<CatalogEntry, "theme" | "group">): string {
  return `${entry.theme}/${entry.group ?? ""}`;
}

/** Themes in picker order with their groups, for one geography and query. */
export function pickerThemes(
  themes: IndicatorTheme[],
  entries: CatalogEntry[],
  geographyId: string,
  query: string,
): PickerTheme[] {
  const labels = new Map(themes.map(({ id, label }) => [id, label]));
  const texts = new Map(
    entries
      .filter((entry) => entry.geography === geographyId)
      .map((entry) => [entry, entryWords(entry, labels.get(entry.theme) ?? "")]),
  );
  const matches = queryMatcher(query, [...texts.values()]);
  return themes.flatMap((theme) => {
    const inTheme = [...texts].filter(([entry]) => entry.theme === theme.id);
    const visible = inTheme
      .filter(([, text]) => matches(text))
      .map(([entry]) => entry);
    if (visible.length === 0) {
      return [];
    }
    const groups = new Map<string, PickerGroup>();
    for (const entry of visible) {
      const key = groupKey(entry);
      const group = groups.get(key) ?? {
        key,
        label: entry.group,
        entries: [],
        collapsible: false,
      };
      group.entries.push(entry);
      groups.set(key, group);
    }
    for (const group of groups.values()) {
      group.collapsible =
        inTheme.length > LONG_THEME &&
        group.label !== null &&
        group.entries.length > 1;
    }
    return [{ theme, count: visible.length, groups: [...groups.values()] }];
  });
}
