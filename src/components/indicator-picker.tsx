"use client";

import { useState } from "react";

import { BASIS_LABELS } from "@/lib/indicators/choropleth";
import type { CatalogEntry } from "@/lib/indicators/data";
import { groupKey, pickerThemes } from "@/lib/indicators/picker";
import type { IndicatorSelection } from "@/lib/indicators/use-indicator-selection";

type IndicatorPickerProps = {
  selection: IndicatorSelection;
};

function Chevron({ open }: { open: boolean }) {
  return (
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
  );
}

export function IndicatorPicker({ selection }: IndicatorPickerProps) {
  const { catalog, catalogFailed, selectedKey, status, select } = selection;
  const [query, setQuery] = useState("");
  const [chosenGeography, setChosenGeography] = useState<string | null>(null);
  const [openSections, setOpenSections] = useState<Record<string, boolean>>({});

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
  const selected = catalog.entries.find(({ key }) => key === selectedKey);
  const themes = pickerThemes(
    catalog.themes,
    catalog.entries,
    geographyId,
    query,
  );
  const matches = themes.reduce((total, { count }) => total + count, 0);

  const toggle = (section: string) =>
    setOpenSections((current) => ({ ...current, [section]: !current[section] }));
  const choose = (entry: CatalogEntry) => {
    // Keep related indicators in view after the search is cleared.
    setOpenSections((current) => ({
      ...current,
      [entry.theme]: true,
      [groupKey(entry)]: true,
    }));
    select(entry.key);
  };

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
      <p
        role="status"
        className={searching ? "px-2 text-xs text-zinc-600" : "sr-only"}
      >
        {!searching
          ? ""
          : matches === 0
            ? "No indicator matches."
            : `${matches} ${matches === 1 ? "indicator matches" : "indicators match"}`}
      </p>
      {themes.map(({ theme, count, groups }) => {
        const themeOpen = searching || Boolean(openSections[theme.id]);
        return (
          <section key={theme.id}>
            <h3>
              <button
                type="button"
                aria-expanded={themeOpen}
                disabled={searching}
                className="flex w-full items-center justify-between rounded-md px-2 py-2 text-left text-sm font-medium text-zinc-800 enabled:hover:bg-zinc-50"
                onClick={() => toggle(theme.id)}
              >
                <span>{theme.label}</span>
                <span className="flex items-center gap-2 text-xs font-normal text-zinc-600">
                  {count}
                  <Chevron open={themeOpen} />
                </span>
              </button>
            </h3>
            {themeOpen
              ? groups.map((group) => {
                  const collapsible = group.collapsible && !searching;
                  const groupOpen =
                    !collapsible || Boolean(openSections[group.key]);
                  return (
                    <div key={group.key} className="pb-1">
                      {collapsible ? (
                        <h4>
                          <button
                            type="button"
                            aria-expanded={groupOpen}
                            className="flex w-full items-center justify-between rounded-md py-1.5 pl-4 pr-2 text-left text-sm text-zinc-700 hover:bg-zinc-50"
                            onClick={() => toggle(group.key)}
                          >
                            <span>{group.label}</span>
                            <span className="flex items-center gap-2 text-xs text-zinc-600">
                              {group.entries.length}
                              <Chevron open={groupOpen} />
                            </span>
                          </button>
                        </h4>
                      ) : null}
                      {groupOpen ? (
                        <fieldset className={collapsible ? "pl-2" : undefined}>
                          <legend
                            className={
                              group.label && !collapsible
                                ? "px-2 pb-0.5 pt-1.5 text-xs text-zinc-600"
                                : "sr-only"
                            }
                          >
                            {group.label ?? theme.label}
                          </legend>
                          {group.entries.map((entry) => (
                            <label
                              key={entry.key}
                              className="flex cursor-pointer items-start gap-3 rounded-md px-2 py-1.5 text-sm text-zinc-800 hover:bg-zinc-50"
                            >
                              <input
                                type="radio"
                                name="active-indicator"
                                className="mt-0.5 h-4 w-4 shrink-0"
                                checked={entry.key === selectedKey}
                                onChange={() => choose(entry)}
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
                      ) : null}
                    </div>
                  );
                })
              : null}
          </section>
        );
      })}
    </div>
  );
}
