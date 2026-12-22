# Paraguay-io

Interactive geospatial intelligence web platform for choosing commercial locations in Paraguay, starting with Asunción.

Project architecture, stack, pipeline, layers, and conventions are defined in [`.cursor/rules/project.mdc`](.cursor/rules/project.mdc). Follow that rule for all repository work.

The application and production pipeline are not scaffolded in this repository yet.

## Earlier explorations

Historical notebooks and helpers live in [`analyses/`](analyses/). Those files are the earlier explorations, not the production pipeline. See [`analyses/README.md`](analyses/README.md).

## Canonical commands

```bash
uv sync --frozen
pnpm install --frozen-lockfile
pnpm dev
uv run paraguay-geo all --city asuncion
```

## Verify

```bash
uv run ruff check .
uv run pyright
uv run pytest
pnpm exec tsc --noEmit
pnpm lint
```
