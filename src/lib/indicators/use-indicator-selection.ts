import { useCallback, useEffect, useRef, useState } from "react";

import {
  classColors,
  classifyAreas,
  type IndicatorClasses,
} from "./choropleth";
import {
  loadIndicator,
  loadIndicatorCatalog,
  type IndicatorCatalog,
} from "./data";
import type { Indicator, IndicatorGeography } from "./schema";

export type ActiveIndicator = {
  key: string;
  indicator: Indicator;
  geography: IndicatorGeography;
  classes: IndicatorClasses;
  colors: string[];
  missingReasons: Record<string, string>;
};

export type IndicatorSelection = {
  catalog: IndicatorCatalog | null;
  catalogFailed: boolean;
  /** Key picked in the sidebar. It can still be loading. */
  selectedKey: string | null;
  status: "idle" | "loading" | "ready" | "error";
  /** Indicator drawn on the map. */
  active: ActiveIndicator | null;
  select: (key: string | null) => void;
  /** Report that the map could not load the boundaries. */
  fail: () => void;
};

export function useIndicatorSelection(): IndicatorSelection {
  const [catalog, setCatalog] = useState<IndicatorCatalog | null>(null);
  const [catalogFailed, setCatalogFailed] = useState(false);
  const [selectedKey, setSelectedKey] = useState<string | null>(null);
  const [status, setStatus] = useState<IndicatorSelection["status"]>("idle");
  const [active, setActive] = useState<ActiveIndicator | null>(null);
  const latestKey = useRef<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    loadIndicatorCatalog()
      .then((loaded) => {
        if (!cancelled) {
          setCatalog(loaded);
        }
      })
      .catch((error: unknown) => {
        console.error(error);
        if (!cancelled) {
          setCatalogFailed(true);
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const select = useCallback(
    (key: string | null) => {
      latestKey.current = key;
      setSelectedKey(key);
      const entry = catalog?.entries.find((item) => item.key === key);
      if (!catalog || !entry) {
        setStatus("idle");
        setActive(null);
        return;
      }

      const geography = catalog.geographies[entry.geography];
      const palette =
        catalog.themes.find(({ id }) => id === entry.theme)?.palette ?? "blue";
      setStatus("loading");
      loadIndicator(entry)
        .then((indicator) => {
          if (latestKey.current !== key) {
            return;
          }
          setActive({
            key: entry.key,
            indicator,
            geography,
            classes: classifyAreas(indicator),
            colors: classColors(
              palette,
              indicator.classification.breaks.length + 1,
            ),
            missingReasons: catalog.missingReasons,
          });
          setStatus("ready");
        })
        .catch((error: unknown) => {
          console.error(error);
          if (latestKey.current === key) {
            setActive(null);
            setStatus("error");
          }
        });
    },
    [catalog],
  );

  const fail = useCallback(() => {
    setActive(null);
    setStatus("error");
  }, []);

  return { catalog, catalogFailed, selectedKey, status, active, select, fail };
}
