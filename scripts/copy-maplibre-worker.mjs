import { copyFileSync, mkdirSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const projectRoot = join(dirname(fileURLToPath(import.meta.url)), "..");
const workerSource = require.resolve("maplibre-gl/dist/maplibre-gl-worker.mjs");
const destinationDir = join(projectRoot, "public", "maplibre");
const destination = join(destinationDir, "maplibre-gl-worker.mjs");

mkdirSync(destinationDir, { recursive: true });
copyFileSync(workerSource, destination);
