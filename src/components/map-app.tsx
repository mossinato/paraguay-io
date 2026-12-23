"use client";

import dynamic from "next/dynamic";
import { useCallback, useState } from "react";

import { LayerSidebar } from "@/components/layer-sidebar";
import { defaultLayerVisibility } from "@/lib/layers";

const AsuncionMap = dynamic(
  () => import("@/components/asuncion-map").then((mod) => mod.AsuncionMap),
  {
    ssr: false,
    loading: () => (
      <div className="flex h-full items-center justify-center text-sm text-zinc-500">
        Loading map…
      </div>
    ),
  },
);

export function MapApp() {
  const [visibility, setVisibility] = useState(defaultLayerVisibility);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);

  const onToggle = useCallback((layerId: string) => {
    setVisibility((current) => ({
      ...current,
      [layerId]: !current[layerId],
    }));
  }, []);

  return (
    <div className="relative flex h-dvh w-screen overflow-hidden bg-zinc-100">
      <div
        className={`absolute inset-y-0 left-0 z-20 md:static md:block ${
          mobileSidebarOpen ? "block" : "hidden"
        }`}
      >
        <LayerSidebar
          visibility={visibility}
          onToggle={onToggle}
          onClose={() => setMobileSidebarOpen(false)}
        />
      </div>
      <main className="relative min-w-0 flex-1">
        {mobileSidebarOpen ? null : (
          <button
            type="button"
            className="absolute left-3 top-3 z-30 rounded-md border border-zinc-200 bg-white px-3 py-2 text-sm font-medium text-zinc-800 shadow-sm md:hidden"
            onClick={() => setMobileSidebarOpen(true)}
          >
            Show layers
          </button>
        )}
        <AsuncionMap visibility={visibility} />
      </main>
    </div>
  );
}
