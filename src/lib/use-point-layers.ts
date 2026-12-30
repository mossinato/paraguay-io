"use client";

import { useEffect, useState } from "react";

import type { LayerVisibility } from "@/lib/layers";
import {
  POINTS_META_URL,
  POINT_LAYER_IDS,
  pointTilesUrl,
  pointsMetaSchema,
  type PointLayerId,
  type PointsMeta,
} from "@/lib/point-layers";

type FileStatus = "ready" | "missing" | "error";

export type PointLayers = {
  meta: PointsMeta | null;
  metaFailed: boolean;
  /** Undefined until the layer is first turned on and its file is checked. */
  status: Partial<Record<PointLayerId, FileStatus>>;
  available: PointLayerId[];
};

async function checkFile(id: PointLayerId): Promise<FileStatus> {
  try {
    const response = await fetch(pointTilesUrl(id), { method: "HEAD" });
    if (response.ok) {
      return "ready";
    }
    return response.status === 404 ? "missing" : "error";
  } catch {
    return "error";
  }
}

/** Nothing is requested until someone turns a point layer on. */
export function usePointLayers(visibility: LayerVisibility): PointLayers {
  const [meta, setMeta] = useState<PointsMeta | null>(null);
  const [metaFailed, setMetaFailed] = useState(false);
  const [status, setStatus] = useState<PointLayers["status"]>({});
  const wanted = POINT_LAYER_IDS.filter((id) => visibility[id]);
  const wantedKey = wanted.join(",");
  const needsMeta = wanted.length > 0 && meta === null;

  useEffect(() => {
    let current = true;
    for (const id of POINT_LAYER_IDS) {
      if (wantedKey.split(",").includes(id)) {
        void checkFile(id).then((result) => {
          if (current) {
            setStatus((known) => ({ ...known, [id]: result }));
          }
        });
      }
    }
    return () => {
      current = false;
    };
  }, [wantedKey]);

  useEffect(() => {
    if (!needsMeta) {
      return;
    }
    let current = true;
    fetch(POINTS_META_URL)
      .then(async (response) => {
        if (!response.ok) {
          throw new Error(`Failed to load ${POINTS_META_URL}: ${response.status}`);
        }
        return pointsMetaSchema.parse(await response.json());
      })
      .then((loaded) => {
        if (current) {
          setMeta(loaded);
          setMetaFailed(false);
        }
      })
      .catch((error: unknown) => {
        console.error(error);
        if (current) {
          setMetaFailed(true);
        }
      });
    return () => {
      current = false;
    };
  }, [needsMeta]);

  return {
    meta,
    metaFailed,
    status,
    available: POINT_LAYER_IDS.filter((id) => status[id] === "ready"),
  };
}
