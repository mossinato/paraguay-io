"use client";

import {
  ALL_BUSINESSES,
  BUSINESSES_LAYER_ID,
  SECTOR_COLORS,
  countBusinesses,
  type BusinessFilter,
  type PointLayerId,
  type PointsMeta,
} from "@/lib/point-layers";
import type { PointLayers } from "@/lib/use-point-layers";

type PointLayerPanelProps = {
  layerId: PointLayerId;
  points: PointLayers;
  filter: BusinessFilter;
  onFilter: (filter: BusinessFilter) => void;
};

const format = (value: number) => value.toLocaleString("en-US");

export function PointLayerPanel({
  layerId,
  points,
  filter,
  onFilter,
}: PointLayerPanelProps) {
  const status = points.status[layerId];
  if (status === undefined) {
    return <p className="px-2 pb-2 pl-9 text-xs text-zinc-600">Loading…</p>;
  }
  if (status !== "ready") {
    return (
      <p className="px-2 pb-2 pl-9 text-xs text-red-700" role="alert">
        {status === "missing"
          ? "The locations are not on this server. They are kept out of the public repository. Build them with scripts/export_asuncion_points.py."
          : "The locations could not be loaded. Turn the layer off and on to try again."}
      </p>
    );
  }
  const { meta, metaFailed } = points;
  return (
    <div className="space-y-2 px-2 pb-2 pl-9 text-xs text-zinc-700">
      {layerId === BUSINESSES_LAYER_ID ? (
        meta ? (
          <BusinessFilters meta={meta} filter={filter} onFilter={onFilter} />
        ) : metaFailed ? (
          <p className="text-red-700" role="alert">
            The filters could not be loaded. Turn the layer off and on to try again.
          </p>
        ) : (
          <p>Loading filters…</p>
        )
      ) : (
        <p>
          {meta ? `${format(meta.dwellings.count)} dwellings. ` : ""}Zoom in to
          street level to see them.
        </p>
      )}
    </div>
  );
}

function BusinessFilters({
  meta,
  filter,
  onFilter,
}: {
  meta: PointsMeta;
  filter: BusinessFilter;
  onFilter: (filter: BusinessFilter) => void;
}) {
  const { sectors, groups, count } = meta.businesses;
  const shown = countBusinesses(meta, filter);
  const filtered = filter.sector !== null || filter.group !== null;
  return (
    <>
      <fieldset className="space-y-1">
        <legend className="pb-1 font-medium">Sector</legend>
        {[{ id: null, label: "All sectors" }, ...sectors].map(({ id, label }) => (
          <label key={label} className="flex cursor-pointer items-center gap-2">
            <input
              type="radio"
              name="business-sector"
              className="h-3.5 w-3.5"
              checked={filter.sector === id}
              onChange={() => onFilter({ ...filter, sector: id })}
            />
            {id ? (
              <span
                className="h-2.5 w-2.5 rounded-full"
                style={{ backgroundColor: SECTOR_COLORS[id] }}
                aria-hidden
              />
            ) : null}
            <span className="flex-1">{label}</span>
            <span className="tabular-nums text-zinc-600">
              {format(countBusinesses(meta, { ...filter, sector: id }))}
            </span>
          </label>
        ))}
      </fieldset>
      <label className="block">
        <span className="font-medium">Activity</span>
        <select
          value={filter.group ?? ""}
          onChange={(event) =>
            onFilter({ ...filter, group: event.target.value || null })
          }
          className="mt-1 w-full rounded-md border border-zinc-300 bg-white px-2 py-1.5 text-xs text-zinc-900"
        >
          <option value="">All activities</option>
          {groups.map(({ id, label }) => (
            <option key={id} value={id}>
              {label} ({format(countBusinesses(meta, { ...filter, group: id }))})
            </option>
          ))}
        </select>
      </label>
      <p className="flex items-center justify-between gap-2">
        <span aria-live="polite">
          {format(shown)} of {format(count)} shown
        </span>
        {filtered ? (
          <button
            type="button"
            className="font-medium underline hover:text-zinc-900"
            onClick={() => onFilter(ALL_BUSINESSES)}
          >
            Clear filters
          </button>
        ) : null}
      </p>
    </>
  );
}
