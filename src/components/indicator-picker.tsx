"use client";

import { useState } from "react";

import { BASIS_LABELS } from "@/lib/indicators/choropleth";
import type { CatalogEntry } from "@/lib/indicators/data";
import type { IndicatorSelection } from "@/lib/indicators/use-indicator-selection";

type IndicatorPickerProps = {
  selection: IndicatorSelection;
};

function matchesQuery(entry: CatalogEntry, query: string): boolean {
  const text = `${entry.label} ${entry.group ?? ""} ${entry.description}`;
  return query
    .toLowerCase()
    .split(/\s+/)
    .every((word) => text.toLowerCase().includes(word));
}

function groupEntries(
  entries: CatalogEntry[],
): { group: string | null; entries: CatalogEntry[] }[] {
  const groups: { group: string | null; entries: CatalogEntry[] }[] = [];
  for (const entry of entries) {
    const existing = groups.find(({ group }) => group === entry.group);
    if (existing) {
      existing.entries.push(entry);
    } else {
      groups.push({ group: entry.group, entries: [entry] });
    }
  }
  return groups;
}

export function IndicatorPicker({ selection }: IndicatorPickerProps) {
  const { catalog, catalogFailed, selectedKey, status, select } = selection;
  const [query, setQuery] = useState("");
  const [chosenGeography, setChosenGeography] = useState<string | null>(null);
  const [openThemes, setOpenThemes] = useState<Record<string, boolean>>({});

  if (catalogFailed) {
    return (
      <p className="px-2 text-sm text-red-700" role="alert">
        Indicators could not be loaded. Reload the page to try again.
      </p>
    );
  }
  if (!catalog) {
    return <p className="px-2 text-sm text-zinc-600">Loading indicators…</p>;
  }

  const geographies = Object.values(catalog.geographies);
  const geographyId = chosenGeography ?? geographies[0].id;
  const searching = query.trim().length > 0;
  const visible = catalog.entries.filter(
    (entry) =>
      entry.geography === geographyId &&
      (!searching || matchesQuery(entry, query.trim())),
  );
  const selected = catalog.entries.find(({ key }) => key === selectedKey);
  const themes = catalog.themes
    .map((theme) => ({
      theme,
      entries: visible.filter((entry) => entry.theme === theme.id),
    }))
    .filter(({ entries }) => entries.length > 0);

  return (
    <div className="space-y-2">
      <div className="space-y-2 px-2">
        <input
          type="search"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="Search indicators"
          aria-label="Search indicators"
          className="w-full rounded-md border border-zinc-300 bg-white px-2 py-1.5 text-sm text-zinc-900 placeholder:text-zinc-500"
        />
        {geographies.length > 1 ? (
          <select
            aria-label="Area type"
            value={geographyId}
            onChange={(event) => setChosenGeography(event.target.value)}
            className="w-full rounded-md border border-zinc-300 bg-white px-2 py-1.5 text-sm text-zinc-900"
          >
            {geographies.map((geography) => (
              <option key={geography.id} value={geography.id}>
                {geography.label}
              </option>
            ))}
          </select>
        ) : (
          <p className="text-xs text-zinc-600">{geographies[0].label}</p>
        )}
        {selected ? (
          <div className="rounded-md border border-zinc-300 bg-zinc-50 p-2 text-sm text-zinc-900">
            <div className="flex items-start justify-between gap-2">
              <p className="min-w-0 font-medium">{selected.label}</p>
              <button
                type="button"
                className="shrink-0 rounded px-1 text-xs font-medium text-zinc-700 underline hover:text-zinc-900"
                onClick={() => select(null)}
              >
                Clear
              </button>
            </div>
            {status === "loading" ? (
              <p className="mt-1 text-xs text-zinc-600">Loading…</p>
            ) : null}
            {status === "error" ? (
              <p className="mt-1 text-xs text-red-700" role="alert">
                Could not be loaded.{" "}
                <button
                  type="button"
                  className="font-medium underline"
                  onClick={() => select(selected.key)}
                >
                  Try again
                </button>
              </p>
            ) : null}
          </div>
        ) : null}
      </div>
      {catalog.incomplete ? (
        <p className="px-2 text-xs text-red-700" role="alert">
          Some indicators could not be loaded. Reload the page to try again.
        </p>
      ) : null}
      {themes.length === 0 ? (
        <p className="px-2 text-sm text-zinc-600">No indicator matches.</p>
      ) : null}
      {themes.map(({ theme, entries }) => {
        const open = searching || Boolean(openThemes[theme.id]);
        return (
          <section key={theme.id}>
            <h3>
              <button
                type="button"
                aria-expanded={open}
                disabled={searching}
                className="flex w-full items-center justify-between rounded-md px-2 py-2 text-left text-sm font-medium text-zinc-800 enabled:hover:bg-zinc-50"
                onClick={() =>
                  setOpenThemes((current) => ({
                    ...current,
                    [theme.id]: !current[theme.id],
                  }))
                }
              >
                <span>{theme.label}</span>
                <span className="flex items-center gap-2 text-xs font-normal text-zinc-600">
                  {entries.length}
                  <svg
                    viewBox="0 0 12 12"
                    className={`h-3 w-3 transition-transform ${open ? "rotate-180" : ""}`}
                    aria-hidden
                  >
                    <path
                      d="M2 4l4 4 4-4"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="1.5"
                    />
                  </svg>
                </span>
              </button>
            </h3>
            {open
              ? groupEntries(entries).map(({ group, entries: members }) => (
                  <fieldset key={group ?? "ungrouped"} className="pb-1">
                    <legend
                      className={
                        group
                          ? "px-2 pb-0.5 pt-1.5 text-xs text-zinc-600"
                          : "sr-only"
                      }
                    >
                      {group ?? theme.label}
                    </legend>
                    {members.map((entry) => (
                      <label
                        key={entry.key}
                        className="flex cursor-pointer items-start gap-3 rounded-md px-2 py-1.5 text-sm text-zinc-800 hover:bg-zinc-50"
                      >
                        <input
                          type="radio"
                          name="active-indicator"
                          className="mt-0.5 h-4 w-4 shrink-0"
                          checked={entry.key === selectedKey}
                          onChange={() => select(entry.key)}
                        />
                        <span>
                          {entry.label}
                          {entry.basis === "census" ? null : (
                            <span className="ml-1.5 text-xs text-zinc-600">
                              {BASIS_LABELS[entry.basis]}
                            </span>
                          )}
                        </span>
                      </label>
                    ))}
                  </fieldset>
                ))
              : null}
          </section>
        );
      })}
    </div>
  );
}
