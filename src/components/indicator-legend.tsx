"use client";

import type { Ref } from "react";

import { LEGEND_PANEL_CLASS } from "@/components/legend-panel";
import {
  BASIS_LABELS,
  NO_DATA_CLASS,
  NO_DATA_COLOR,
  classLabels,
  formatRange,
  formatValue,
  hasWholeValues,
  unreliableAreas,
} from "@/lib/indicators/choropleth";
import type { ActiveIndicator } from "@/lib/indicators/use-indicator-selection";

type IndicatorLegendProps = {
  active: ActiveIndicator;
  ref?: Ref<HTMLElement>;
  open: boolean;
  onToggleOpen: () => void;
  /** The areas are not drawn at the current zoom. */
  tooFarOut: boolean;
  /** Codes on the visible part of the map, or null before the first drawing. */
  inView: Set<string> | null;
  selectedClass: number | null;
  onSelectClass: (classIndex: number | null) => void;
  onZoomToAreas: () => void;
  onClear: () => void;
};

export function IndicatorLegend({
  active,
  ref,
  open,
  onToggleOpen,
  tooFarOut,
  inView,
  selectedClass,
  onSelectClass,
  onZoomToAreas,
  onClear,
}: IndicatorLegendProps) {
  const { indicator, geography, classes, colors } = active;
  const { source, reference } = indicator;
  const unit = indicator.unit_suffix.trim();
  const countInView = (codes: string[]): number =>
    inView ? codes.filter((code) => inView.has(code)).length : codes.length;
  // A flag on one popup row says nothing about the colors on the map.
  const unreliable = indicator.reliability?.applies_to
    ? []
    : unreliableAreas(indicator);
  const valueCount = countInView(classes.byClass.flat());
  const rows = classLabels(
    indicator.classification.breaks,
    indicator.unit_suffix,
    hasWholeValues(indicator),
  ).map((label, index) => ({
    index,
    label,
    color: colors[index],
    count: classes.byClass[index].length,
  }));
  if (classes.noData.length > 0) {
    rows.push({
      index: NO_DATA_CLASS,
      label: "No data",
      color: NO_DATA_COLOR,
      count: classes.noData.length,
    });
  }

  const iconButton =
    "rounded p-1.5 text-zinc-600 hover:bg-zinc-100 hover:text-zinc-900";

  return (
    <section
      ref={ref}
      aria-label="Indicator legend"
      className={`${LEGEND_PANEL_CLASS} lg:w-72`}
    >
      <div className="flex items-start gap-1">
        <h2 className="min-w-0 flex-1 font-medium text-zinc-900">
          {indicator.label}
        </h2>
        <button
          type="button"
          aria-label="Legend details"
          aria-expanded={open}
          className={`-mt-1 shrink-0 ${iconButton}`}
          onClick={onToggleOpen}
        >
          <svg
            viewBox="0 0 12 12"
            className={`h-3 w-3 ${open ? "" : "rotate-180"}`}
            aria-hidden
          >
            <path
              d="M2 4l4 4 4-4"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.5"
            />
          </svg>
        </button>
        <button
          type="button"
          aria-label="Clear indicator"
          className={`-mr-1 -mt-1 shrink-0 ${iconButton}`}
          onClick={onClear}
        >
          <svg viewBox="0 0 12 12" className="h-3 w-3" aria-hidden>
            <path
              d="M2 2l8 8M10 2l-8 8"
              stroke="currentColor"
              strokeWidth="1.5"
            />
          </svg>
        </button>
      </div>
      {tooFarOut ? (
        <p className="mt-1 font-medium text-zinc-900" role="status">
          Zoom in to see the areas.
        </p>
      ) : null}
      {open ? (
        <>
          <p className="mt-0.5 text-zinc-600">
            {BASIS_LABELS[indicator.basis]}, {indicator.year}. {geography.label}
            {unit && unit !== "%" ? `, ${unit}` : ""}.
          </p>
          {/* Stays at zero too: on phones a new line would shrink the map under a popup. */}
          {indicator.reliability && unreliable.length > 0 && !tooFarOut ? (
            <p className="mt-1 font-medium text-amber-800">
              {indicator.reliability.label}:{" "}
              {countInView(unreliable).toLocaleString("en-US")}
              {" of "}
              {valueCount.toLocaleString("en-US")} areas{inView ? " in view" : ""}
            </p>
          ) : null}
          {indicator.warning ? (
            <p className="mt-1 font-medium text-amber-800">{indicator.warning}</p>
          ) : null}
          <ul className="mt-2" aria-label="Filter by class">
            {rows.map((row) => {
              const pressed = selectedClass === row.index;
              return (
                <li key={row.index}>
                  <button
                    type="button"
                    aria-pressed={pressed}
                    className={`flex w-full items-center gap-2 rounded px-1 py-0.5 text-left hover:bg-zinc-100 ${
                      pressed ? "bg-zinc-200 font-medium" : ""
                    } ${selectedClass !== null && !pressed ? "text-zinc-500" : ""}`}
                    onClick={() => onSelectClass(pressed ? null : row.index)}
                  >
                    <span
                      className="h-3 w-5 shrink-0 rounded-sm border border-zinc-400"
                      style={{ backgroundColor: row.color }}
                      aria-hidden
                    />
                    <span className="min-w-0 flex-1">{row.label}</span>
                    <span
                      className="tabular-nums text-zinc-600"
                      aria-label={`${row.count} areas`}
                    >
                      {row.count}
                    </span>
                  </button>
                </li>
              );
            })}
          </ul>
          {reference ? (
            <p className="mt-2">
              {reference.label} overall:{" "}
              <span className="font-medium">
                {formatValue(reference.value, indicator)}
              </span>
              {reference.interval
                ? ` (limits ${formatRange(reference.interval, indicator)})`
                : null}
            </p>
          ) : null}
          <p className="mt-1 text-[11px] leading-snug text-zinc-600">
            Source:{" "}
            <a
              href={source.publication_url}
              target="_blank"
              rel="noreferrer"
              className="underline hover:text-zinc-900"
            >
              {source.name}
            </a>
            , {source.table}
          </p>
          <details className="mt-1 text-[11px] leading-snug text-zinc-600">
            <summary className="cursor-pointer font-medium text-zinc-700">
              About this indicator
            </summary>
            <p className="mt-1">{indicator.description}</p>
            {indicator.notes.map((note) => (
              <p key={note} className="mt-1">
                {note}
              </p>
            ))}
            {reference?.note ? <p className="mt-1">{reference.note}</p> : null}
            <p className="mt-1">
              <a
                href={source.url}
                target="_blank"
                rel="noreferrer"
                className="underline hover:text-zinc-900"
              >
                Source file
              </a>
              {source.last_modified ? `, updated ${source.last_modified}` : ""}.{" "}
              <a
                href={indicator.license.url}
                target="_blank"
                rel="noreferrer"
                className="underline hover:text-zinc-900"
              >
                License
              </a>
              . Boundaries are referential.
            </p>
          </details>
          <button
            type="button"
            className="mt-2 w-full rounded-md border border-zinc-300 bg-white px-2 py-1.5 font-medium text-zinc-800 hover:bg-zinc-50"
            onClick={onZoomToAreas}
          >
            Zoom to all areas
          </button>
        </>
      ) : (
        <div className="mt-1.5 flex items-center gap-2 text-zinc-600">
          <span>{rows[0].label}</span>
          <span
            className="flex h-3 min-w-0 flex-1 overflow-hidden rounded-sm border border-zinc-400"
            aria-hidden
          >
            {colors.map((color) => (
              <span
                key={color}
                className="flex-1"
                style={{ backgroundColor: color }}
              />
            ))}
          </span>
          <span>{rows[colors.length - 1].label}</span>
        </div>
      )}
    </section>
  );
}
