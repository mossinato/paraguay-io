# Paraguay-io

Interactive geospatial intelligence web platform for choosing commercial locations in Paraguay, starting with Asunción.

Project architecture, stack, pipeline, layers, and conventions are defined in [`.cursor/rules/project.mdc`](.cursor/rules/project.mdc). Follow that rule for all repository work.

## Web app

The Next.js app lives at the repository root. The main page is a full-screen map of Asunción with a left sidebar for layer toggles. MapLibre GL JS loads only in the browser.

Layer toggles are wired for the planned overlays. Published city GeoJSON lives in `public/data/asuncion/`.

The Asunción city boundary is published at `public/data/asuncion/city-boundary.geojson`, with metadata in `city-boundary.meta.json` and an index in `manifest.json`. Rebuild it with `python scripts/export_asuncion_city_boundary.py`. The export reads INE *Cartografía Digital 2022* layer `Distrito_Asuncion` (not the `Ciudades_Asuncion` point), caches downloads under `data/interim/asuncion-city-boundary/`, and requires `unrar` on `PATH` (or `UNRAR_TOOL`) to extract the official RAR packages. Re-running that export merges the city-boundary entry into `manifest.json` and keeps any other published Asunción layers, including `road-network`. The map draws the outline by default, and the left sidebar **City boundary** checkbox turns it on or off. Each overlay loads independently, so one failed GeoJSON request does not blank the other layers.

Asunción neighborhood polygons are published at `public/data/asuncion/neighborhoods.geojson`, with metadata in `neighborhoods.meta.json`. Rebuild them with `python scripts/export_asuncion_neighborhoods.py`. The export reads INE *Cartografía Digital 2022* layer `Barrios Localidades_Asuncion` (68 polygons; not the district, city point, or city-block layers), caches downloads under `data/interim/asuncion-neighborhoods/`, and requires `unrar` on `PATH` (or `UNRAR_TOOL`) to extract the official RAR packages. Re-running that export keeps `road-network` in `manifest.json`. Neighborhoods start off. The left sidebar **Neighborhoods** checkbox turns the polygons on or off. The city outline stays visible above the neighborhood fill.

The Asunción road network is published at `public/data/asuncion/road-network.geojson`, with metadata in `road-network.meta.json`. Rebuild it with `python scripts/export_asuncion_road_network.py`. The export reads INE *Cartografía Digital 2022* layer `Vías_Asuncion` (14,791 street lines; not the 412-feature `Vías Principales_Asuncion` subset), caches downloads under `data/interim/asuncion-road-network/`, and requires `unrar` on `PATH` (or `UNRAR_TOOL`) to extract the official RAR packages. Street names may be null. Each published feature keeps INE surface values in the `surface` property (`Asfalto`, `Empedrado`, `Tierra`, and the other checked `DesRodaVia` labels). The published GeoJSON is compact so it stays under 10 MB. Re-running the city-boundary or neighborhoods export keeps `road-network` in `manifest.json`. Roads start off. The left sidebar **Road network** checkbox turns the street lines on or off. When roads are on, the map draws dirt (`Tierra`), cobblestone (`Empedrado`), and asphalt (`Asfalto`) with distinct line styles and shows a **Road surface** legend. The remaining surfaces (`Hormigón`, `Ripio`, `Vía Férrea`, and `Adoquinado`; 435 lines) are gray and appear in the legend as **Other surfaces**. Over satellite imagery the lines get a thin white casing. The city outline stays visible above the streets.

The December 2026 flood overlay is published at `public/data/flood_2026_12.geojson`. Rebuild it with `python scripts/export_flood_geojson.py`. The map draws that layer as translucent blue and the left sidebar can turn it on or off.

INE 2022 indicators for the 68 Asunción neighborhoods are published under `public/data/asuncion/indicators/`: monetary poverty, multidimensional poverty (IPM) with its 13 deprivation rates, sex and median age, school attendance by age group, and disability. Rebuild them with `python scripts/export_asuncion_indicators.py` after `uv pip install openpyxl requests`. The export reads five official INE workbooks, caches them under `data/interim/ine-indicators/downloads/`, joins their neighborhood names to official codes through the reviewed `scripts/crosswalks/asuncion_neighborhoods.json`, and stops if a name, header, or city total does not match. `reports/ine-asuncion-tables.json` records the join and every check. Ñu Guasú has no residents and shows as "No data". Monetary poverty is an INE model estimate, so the popup shows its confidence limits. School attendance is a share of the people whose attendance was reported. The popup shows the unreported share and flags neighborhoods where it is over 10%. The intensity of multidimensional poverty is flagged where it describes fewer than 50 poor residents, by our estimate.

Another 45 indicators for the same neighborhoods come from INE's geoportal layer *Barrios/Localidades con indicadores Censo 2022* (`barloc_absoluto_16_12_25`): broad age groups, household type and head, wall, floor, and roof materials, services, cooking fuel, lot tenure, technology, appliances, and vehicles. Rebuild them with `python scripts/export_ine_barrio_indicators.py`. The export downloads the layer with its public Download link (about 23 MB, built on request, so it can take minutes), caches it under `data/interim/ine-barrio-layer/`, and joins it by code. It stops if the license, the data dictionary, a code, or a city total changes. Ages are shares of residents, household indicators are shares of private households, and the rest are shares of occupied private dwellings. Materials and lot tenure leave out homes that did not answer. INE marks the layer as public domain. `reports/ine-barrio-layer.json` records the license and use note, the join, every check, and the variables left out with the reason.

The same 45 indicators are published for the country's 7,994 neighborhoods and localities. Rebuild them with `python scripts/export_ine_barrio_indicators.py --region paraguay`, after `export_district_indicators.py`, whose district counts it checks. Neighborhoods with fewer than 50 residents, households, or homes are hidden, with a few larger ones where a district total would give a hidden number away. The run also publishes district values for the 25 indicators that have no printed district table, from INE's district layer *Distritos con indicadores Censo 2022*. `public/data/paraguay/indicators/reports/ine-barrio-layer.json` records the hidden areas per indicator, the join, and every check. In 8 districts the neighborhoods do not add up to INE's district layer, because INE places some localities in another district there. The report lists them.

Another 40 census 2022 indicators for the same neighborhoods come from INE's public REDATAM service: detailed age groups, children, household size, education, employment, migration, languages, indigenous belonging, unmet basic needs, and households with a death. The same service gives 39 indicators for all 7,994 neighborhoods and localities of Paraguay and 30 for its districts, published with `--region paraguay`. The page loads one of those files only when someone opens the indicator. Rebuild them with the commands in [`scripts/redatam/publish.py`](scripts/redatam/publish.py) and the modules it follows (`extract`, `areas`, `tidy`, `validate`, `indicators`). Values that rest on very few people are hidden; see [Small numbers](docs/INDICATOR_FORMAT.md#small-numbers).

Where INE prints the same measure for Asunción, the city figures are equal, with these exceptions:

| Map | Here | INE | Reason |
| --- | --- | --- | --- |
| At least one unmet basic need | 17.40% | 17.44% | Unknown. REDATAM marks 60 fewer households |
| Unmet need: dwelling quality | 4.29% | 4.33% | The same 60 households |
| Labor force participation | 72.127% | 72.126% | INE keeps 6 people without an answer in the base |
| Born abroad | 4.65% | 4.61% | Residents only, see below |
| Born in another district | 22.34% | 23.31% | Residents only, see below |
| Lived elsewhere in 2017 | 9.52% | about 10% | Residents only, see below |

The three migration maps cover usual residents: people counted in the district where they usually live. INE's printed tables also include residents who were in another district on census day. Those people cannot be placed in a neighborhood.

The sidebar **Indicators** section lists every indicator by theme and shows one at a time. Search looks in names, groups, and descriptions. It reads one shared format for neighborhoods, districts, and departments. See [`docs/INDICATOR_FORMAT.md`](docs/INDICATOR_FORMAT.md) to add more.

INE 2022 indicators for the 263 districts are published under `public/data/paraguay/indicators/`: age groups, households, housing and services, education, labor force, migration, disability, unsatisfied basic needs (NBI), monetary poverty, multidimensional poverty (IPM), and the 2025 revision of the population projections. Rebuild them with `python scripts/export_district_indicators.py` after `uv pip install openpyxl requests`. The export reads eleven official INE workbooks, resolves each printed name to its official code through the reviewed `scripts/crosswalks/paraguay_districts.json`, and stops if a name, title, header, or total does not match. `reports/ine-district-tables.json` records the joins, every check, and the corrections of figures INE misprinted. Projections are a separate group and are not comparable with the census counts. The monetary poverty rates of Boquerón and Alto Paraguay are marked as synthetic, because the household survey did not cover those departments.

The district codes in `population_districts.geojson` are INE's official ones. `python scripts/export_population_geojson.py --codes-only` checks and corrects them against the crosswalk and the interim census tables without rebuilding the geometry.

Sentinel-2 true-color imagery for the December 2026 flood window is published as JPEG tiles under `public/data/asuncion/satellite/{z}/{x}/{y}.jpg` for zooms 10–14, with metadata in `satellite.meta.json`. Rebuild it with `python scripts/export_asuncion_satellite.py` after `uv pip install rasterio numpy requests pillow`. The export queries Earth Search, reads the public TCI and SCL Cloud Optimized GeoTIFFs, and writes only the clipped tile pyramid. The published scene is `S2C_21JVN_20261213_0_L2A`, acquired 2026-12-13, unless a later `21JVN` scene has flood-bbox SCL cloud or shadow of at most 5%. Raw COGs stay out of git. Re-running the city-boundary, neighborhoods, or road-network export keeps the satellite entry in `manifest.json`. Satellite imagery starts off. The left sidebar **Satellite imagery** checkbox draws the local tiles as a MapLibre raster below the GeoJSON overlays. While the layer is on, the map shows the capture date and `Contains modified Copernicus Sentinel data 2026`.

National INE 2022 population layers (department and district choropleths) are published under `public/data/paraguay/` with an index in `public/data/paraguay/manifest.json`. Regenerate GeoJSON, metadata, and the manifest with `python scripts/export_population_geojson.py` after refreshing interim census tables and cartography (see below).

Income, poverty, inequality, and labor indicators by department are published under `public/data/paraguay/indicators/` in the [shared indicator format](docs/INDICATOR_FORMAT.md). Rebuild them with `python scripts/export_department_survey_indicators.py`. The export reads tables INE publishes from its household survey (EPHC): 2025 with 2022 to 2024 where INE states the years are comparable, and 2019 for labor force, employment, and unemployment rates, the latest year INE publishes by department. The survey does not cover Boquerón or Alto Paraguay, so both stay without data.

National reference layers from INE *Cartografía Digital 2022* are published under `public/data/paraguay/cartography/`: district boundaries (263), district city points (263), barrios and localities (7,994), census blocks (106,535 source rows), and main roads (17,529 segments). They start off, and each has a sidebar checkbox. They do not replace the Asunción layers. See [National INE cartography](#national-ine-cartography).

The production geospatial pipeline is not scaffolded yet.

## National INE cartography

```bash
sudo apt install unrar tippecanoe
uv pip install geopandas pyogrio shapely requests rarfile pmtiles mapbox-vector-tile
python scripts/export_paraguay_cartography.py
```

The script downloads the country package (about 110 MB) into `data/interim/ine-national/` (gitignored), reprojects it from EPSG:4674 to EPSG:4326, and writes about 34 MB. Running it again on the same package produces identical tiles.

**Format.** Polygons and roads are vector tiles in [PMTiles](https://docs.protomaps.com/pmtiles/) files. The same layers are more than 280 MB as GeoJSON, too much for a browser to load at once. A PMTiles file holds every tile of one layer, and the browser reads only the tiles in view with HTTP range requests, so any static host that supports ranges works and no tile server is needed.

| Sidebar layer | File | Tile layer | Code property |
| --- | --- | --- | --- |
| District boundaries | `districts.pmtiles` | `districts` | `clave_dist` |
| Barrios and localities | `barrios.pmtiles` | `barrios`, `barrio_labels` | `clave_bar` |
| Census blocks | `census-blocks.pmtiles` | `census_blocks` | `clave_manz` (not unique) |
| Main roads | `main-roads.pmtiles` | `main_roads` | none in the source |
| District cities | `district-cities.geojson` | | `clave_dist` |

Codes are strings with leading zeros. `clave_dist` (department and district, 4 digits) is on every feature. `clave_bar` (department, district, area, and barrio, 8 digits) is on barrios and blocks, and is the same key as in the Asunción neighborhoods. `barrios.index.json` lists every barrio with its `clave_bar`, `name`, `clave_dist`, and `bounds` (west, south, east, north), so indicators can be joined without reading geometry.

Known limits of the source, all counted in `cartography.meta.json`:

- INE describes the boundaries as referential.
- Blocks have no census counts. Draw outlines only, never a demographic fill.
- 214 blocks and 2 road segments are not drawn, and are listed under `undrawn_features`. 75 of the blocks are empty rows in the source. The other 139 are slivers of at most 0.12 m², though some are hundreds of meters long. The road segments are about 1 m long.
- 546 drawn blocks lie in a different barrio from the one in their INE code, 105 of them in a different district. INE's code is kept, so `clave_bar` says how INE coded a block, not always where it is. Place blocks by geometry before counting them by barrio. The largest groups are 254 blocks coded 10011001 (11 A 13 Acaray) that lie in 10011049 (11 A 13 Acaray Fondo), and 95 coded in Horqueta (0103) that lie about 155 km away in Capitán Bado (1303). `blocks_outside_their_barrio` lists every pair of codes.
- 352 block codes appear more than once, on 733 rows. Most are exact copies; 49 codes are shared by different shapes. All rows are kept.
- Every block says area 1, even inside barrios coded as area 3. `clave_bar` on blocks therefore comes from the barrio layer, matched by department, district, and barrio number. San Joaquín's 103 CENTRO blocks use barrio number 001 where the barrio layer has 002, and are corrected.

## Indigenous communities

```bash
python scripts/export_indigenous_communities.py
```

The **Indigenous communities** checkbox draws 781 of the 782 outlines in INE's public dataset [Comunidades indígenas](https://geonode.ine.gov.py/catalogue/#/dataset/458), made for the 2022 census. The other one has no area. The layer starts off. Clicking an outline shows its name, codes, source, and INE's terms. It holds no personal, census, or poverty data, and the export stops if INE adds a column.

**Terms.** INE marks the dataset as public domain, but its description says: "Los límites son aproximados, no tienen alcance legal y su uso es exclusivo para fines estadísticos" (approximate limits, no legal standing, statistical use only). Keep that note with the layer, and use the layer only for statistics.

The file is `indigenous-communities.pmtiles`, with tile layers `indigenous_communities` and `indigenous_community_labels`. `clave_dist` and `clave_bar` are built like those of the barrios, but `clave_bar` is not unique: 3 codes cover 8 rows. Five codes are missing from the barrio layer. Some outlines carry the name of the barrio around them, and five names contain `?` where INE lost a character. `indigenous-communities.meta.json` lists these cases.

## INE Cartografía 2022 boundaries (interim GeoJSON)

Build national department and district polygons from INE *Cartografía Digital 2022* into `data/interim/ine-cartography/` (gitignored). Departments `00`–`09` use read-only archives under `data/raw/`; `10`–`17` are downloaded into `data/interim/ine-cartography/downloads/`.

```bash
uv pip install geopandas pyogrio shapely requests rarfile
python3 scripts/prepare_ine_boundaries.py
```

RAR departmental packages require an `unrar` binary on `PATH` or `UNRAR_TOOL` pointing to it.

## INE Censo 2022 population (interim tables)

Fetch official Cuadro A1 population by department and district into `data/interim/ine-census/` (gitignored):

```bash
uv pip install pandas pyarrow openpyxl requests
python scripts/fetch_ine_census_population.py
```

Optional: set `SIEPY_API_KEY` (free at [SIEPY Open API](https://siepy.ine.gov.py/portal/open-api)) to prefer the INE API when the census table is listed there.

## Docker

The website runs like production in Docker Compose: the Next.js standalone server (`web`), PostgreSQL with PostGIS (`db`), and an nginx reverse proxy (`proxy`). Each container has CPU and memory limits.

```bash
cp .env.example .env               # then set POSTGRES_PASSWORD
docker compose up -d --build       # start the website stack
docker compose ps                  # status and health
docker compose logs -f web         # follow logs
docker stats                       # live CPU and memory per container
docker compose down                # stop, keep the database volume
docker compose down -v             # stop and delete the database volume
```

Open [http://localhost:8080](http://localhost:8080). [`/api/health`](http://localhost:8080/api/health) reports database and PostGIS status.

## Agent loop

Product manager, engineer, and QA agents can build the site through GitHub issues and draft pull requests, with at most 4 iterations per PR and a human merge as the approval. They run as three more containers under the `agents` Compose profile. See [`docs/AGENT_LOOP.md`](docs/AGENT_LOOP.md).

## Earlier explorations

Historical notebooks and helpers live in [`analyses/`](analyses/). Those files are the earlier explorations, not the production pipeline. See [`analyses/README.md`](analyses/README.md).

## Canonical commands

```bash
uv sync --frozen
pnpm install --frozen-lockfile
pnpm dev
python scripts/export_flood_geojson.py
python scripts/export_asuncion_city_boundary.py
python scripts/export_asuncion_neighborhoods.py
python scripts/export_asuncion_road_network.py
python scripts/export_asuncion_satellite.py
python scripts/export_district_indicators.py
python scripts/export_asuncion_indicators.py
python scripts/export_ine_barrio_indicators.py
python scripts/export_ine_barrio_indicators.py --region paraguay
python scripts/export_population_geojson.py
python scripts/export_paraguay_cartography.py
python scripts/export_indigenous_communities.py
python scripts/export_department_survey_indicators.py
python3 scripts/prepare_ine_boundaries.py
python scripts/fetch_ine_census_population.py
uv run paraguay-geo all --city asuncion
```

Open [http://localhost:3000](http://localhost:3000) after `pnpm dev`.

## Verify

```bash
uv run ruff check .
uv run pyright
uv run pytest
pnpm test
pnpm exec tsc --noEmit
pnpm lint
```
