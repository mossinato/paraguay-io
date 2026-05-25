# Paraguay-IO Agent Context

## Project Vision

Paraguay-IO is intended to become a website that consolidates useful information about Paraguay in one place. The initial motivation is to support migration and relocation decisions by making geographic, statistical, civic, commercial, and practical living information easier to explore.

The first concrete focus is geospatial analysis using Paraguay data, especially information from the Instituto Nacional de Estadistica (INE). Future areas may include shopping, stores, neighborhoods, transportation, services, and other practical guides.

## Project Goals

Short-term goal:

- Build a basic website that runs locally on this computer inside a Docker container.
- Run a separate local PostgreSQL database inside its own Docker container.
- Connect the website container to the PostgreSQL container through a local Docker network, preferably managed with Docker Compose.
- Keep local setup simple enough that the project can be started with one documented command.

Medium-term goal:

- Use PostgreSQL as the main application database for structured data, derived geospatial metadata, and future website content.
- Keep raw geospatial/statistical source files separate from application data.
- Build repeatable import/processing scripts that transform raw INE/geospatial files into database tables or web-ready artifacts.

Long-term goal:

- Migrate the website and database infrastructure to AWS.
- Manage the AWS infrastructure with Pulumi so the cloud environment is reproducible, reviewable, and versioned.
- Preserve local Docker development as the fast feedback loop even after AWS deployment exists.

Infrastructure direction:

- Start with `docker-compose.yml` for local development.
- Prefer environment variables for configuration such as database host, port, name, user, and password.
- Avoid hard-coding local machine paths into the application.
- When adding AWS resources later, use Pulumi instead of manual console setup.
- Keep infrastructure code separate from application code, but in the same repository unless there is a clear reason to split it later.

## Current Repository State

This repository is currently an early-stage geospatial analysis workspace, not yet a production website.

Main contents:

- `README.md`: high-level project idea.
- `geo_utils/`: small reusable Python package for geographic data utilities.
- `geo_data/`: Jupyter notebooks exploring Paraguay geographic and statistical data.
- `geo_data/raw_data/`: expected local data folder, intentionally ignored by git.

There is currently no web application framework, build system, dependency file, test suite, database schema, or deployment configuration.

Expected future infrastructure files may include:

- `Dockerfile` for the website/application container.
- `docker-compose.yml` for local website and PostgreSQL orchestration.
- `.env.example` for local configuration documentation.
- Database migration files once a backend framework or migration tool is chosen.
- `infra/` or `pulumi/` for Pulumi-managed AWS infrastructure.

## Existing Python Package

The `geo_utils` package exposes `GeoUtils`, a helper class for loading and inspecting geospatial files.

Important file:

- `geo_utils/geo_utils.py`

Current functionality:

- `GeoUtils.load_kmz(path, layer=None, verbose=False)`: extracts `.kmz` files, loads embedded `.kml` files with GeoPandas, and returns a `GeoDataFrame`.
- `GeoUtils.load_kml(path)`: loads a `.kml` file into a `GeoDataFrame`.
- `GeoUtils.list_kmz_layers(path)`: lists available layers inside a `.kmz` file.
- `GeoUtils.get_column_info(gdf)`: returns column names, non-null counts, dtypes, and shape.
- `GeoUtils.filter_by_column(gdf, column, value=None)`: filters a `GeoDataFrame` by non-null column values or exact value.

The package is exposed from `geo_utils/__init__.py`.

## Existing Notebooks

The notebooks are exploratory and should be treated as research/prototyping material.

- `geo_data/GeoUtils_Demo.ipynb`: cleanest demo of the `GeoUtils` package. Loads KMZ/KML data, lists layers, inspects structure, and visualizes geometries with Folium and Matplotlib.
- `geo_data/INE_data.ipynb`: early exploration of district KMZ data and INE household income data. Includes a local `load_kmz()` function that was later generalized into `GeoUtils`.
- `geo_data/INGREM.ipynb`: explores household income CSV data from INE, including income fields such as `ingrem`, `ipcm`, and `decilai`.
- `geo_data/exploring_folium.ipynb`: Folium learning scratchpad with examples for maps, choropleths, layers, and GeoJSON rendering.

## Data Expectations

Raw data is expected to live locally under paths such as:

- `geo_data/raw_data/`
- `geo_data/raw_data/KMZ/`
- `geo_data/raw_data/pesquisa-permanente-lares/`

These raw files are ignored by git. Do not assume they are present in a fresh clone.

When adding code that depends on raw data:

- Make file paths configurable.
- Avoid hard-coded absolute paths.
- Document expected source files and directory layout.
- Fail with clear errors when local data is missing.
- Prefer generating reusable, versioned derived artifacts for the website when possible.

## Likely Website Direction

The website should eventually present Paraguay information in a usable, explorable way rather than as notebook-only analysis.

Potential product areas:

- Interactive maps of departments, districts, neighborhoods, streets, transport routes, and civic boundaries.
- INE indicators by region, such as population, income, housing, or demographics.
- Practical relocation guides.
- Searchable place/service/store information.
- Data-backed neighborhood comparisons.
- Pages explaining data sources, caveats, and update dates.

When building the website, prioritize useful tools and browsable data over marketing-style landing pages.

## Engineering Guidance

Prefer small, incremental steps that preserve the existing research workflow while moving toward a maintainable web product.

Good next steps may include:

- Add dependency management, such as `pyproject.toml`.
- Add tests for `geo_utils`.
- Convert repeated notebook logic into reusable Python modules.
- Create a data processing pipeline for raw geospatial/statistical data.
- Generate web-ready files such as GeoJSON, Parquet, or static JSON.
- Choose and scaffold a web framework only when the first concrete website feature is clear.
- Add a local Docker setup for the website.
- Add a local PostgreSQL service through Docker Compose.
- Add a minimal database connection health check before building complex features.

Code style guidance:

- Follow existing Python style unless introducing a clear project convention.
- Keep geospatial utilities independent from UI code.
- Keep raw-data loading separate from web-facing derived data.
- Use GeoPandas/Shapely/Fiona/pyogrio APIs instead of ad hoc geospatial parsing.
- Add concise comments only where the geospatial behavior is not obvious.

## Frontend Guidance

No frontend exists yet. When one is added, the first screen should be an actual useful experience, not a placeholder landing page.

For this project, a good UI should feel:

- Practical and information-dense.
- Map-first or data-first when appropriate.
- Clear about geographic scope and data source.
- Useful for repeated comparison and exploration.
- Lightweight enough to run comfortably with large geospatial datasets.

Avoid decorative dashboards with no real data. Favor search, filters, map layers, legends, region details, and source transparency.

## Backend and Database Guidance

No backend application exists yet. When one is added, it should be designed to run both locally in Docker and later in AWS with minimal configuration changes.

Database expectations:

- Use PostgreSQL for application data.
- Consider PostGIS if geospatial queries become part of the application, rather than only preprocessing data into static files.
- Keep credentials out of git.
- Provide `.env.example` with safe placeholder values.
- Use migrations once persistent application tables are introduced.
- Make seed/import scripts idempotent where practical.

Local Docker expectations:

- The website and database should run as separate containers.
- The app should connect to the database using service names, not host-specific addresses.
- Persistent PostgreSQL data should use a named Docker volume.
- Document startup, shutdown, logs, and reset commands in the README when Docker support is added.

AWS/Pulumi expectations:

- Use Pulumi for AWS infrastructure rather than manual setup.
- Infrastructure should be reproducible from code.
- Prefer managed AWS services where they reduce operational work.
- Keep secrets in an appropriate secret manager or Pulumi secret configuration, not in plain text files.
- Model local and cloud environments consistently where possible, but do not over-engineer cloud infrastructure before the local website and database are useful.

## Important Constraints

- Do not commit or expose raw private/local data unless explicitly requested.
- Do not remove exploratory notebooks unless asked.
- Do not rewrite notebooks into production code blindly; extract stable logic gradually.
- Be careful with geographic coordinate systems and geometry validity.
- Be careful with large KMZ/KML files and many-layer files; performance matters.
- When changing `GeoUtils`, consider backward compatibility with the existing notebooks.
- Do not add cloud infrastructure manually; represent AWS infrastructure in Pulumi when that phase begins.
- Do not commit real database passwords, AWS credentials, Pulumi secrets, or local `.env` files.

## Suggested Agent Workflow

When helping with this repository:

1. Inspect the current repo state before making changes.
2. Treat notebooks as context, not as the production source of truth.
3. Keep changes scoped and explain how they move the project toward the website.
4. If adding dependencies or a framework, document why.
5. If adding data-processing code, include a small example or test where possible.
6. If raw local data is required, make the missing-data behavior clear and friendly.
7. For local infrastructure work, prefer Docker Compose for the website and PostgreSQL services.
8. For cloud infrastructure work, use Pulumi and document the intended AWS architecture before implementing large changes.
