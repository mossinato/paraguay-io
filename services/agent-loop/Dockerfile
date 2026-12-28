# syntax=docker/dockerfile:1.7

FROM ghcr.io/astral-sh/uv:latest AS uv

FROM node:24-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates curl git jq procps unzip python3 python3-venv build-essential \
      chromium fonts-liberation \
      libnss3 libatk-bridge2.0-0 libgtk-3-0 libgbm1 libasound2 \
      libxshmfence1 libx11-xcb1 libxcomposite1 libxdamage1 libxrandr2 \
      libdrm2 libxkbcommon0 libpango-1.0-0 libcairo2 libcups2 \
 && mkdir -p -m 755 /etc/apt/keyrings \
 && curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg \
      -o /etc/apt/keyrings/githubcli-archive-keyring.gpg \
 && chmod go+r /etc/apt/keyrings/githubcli-archive-keyring.gpg \
 && echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
      > /etc/apt/sources.list.d/github-cli.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends gh \
 && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /uvx /usr/local/bin/

ENV COREPACK_ENABLE_DOWNLOAD_PROMPT=0 \
    COREPACK_HOME=/usr/local/share/corepack
RUN corepack enable \
 && corepack prepare pnpm@10.33.4 --activate \
 && chmod -R a+rX "$COREPACK_HOME"

WORKDIR /app
COPY package.json pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile --prod
COPY src ./src

RUN mkdir -p /workspace && chown node:node /workspace
USER node
ENV HOME=/home/node \
    WORKSPACE_DIR=/workspace \
    RAW_DATA_MOUNT=/data/raw \
    CHROMIUM_PATH=/usr/bin/chromium

ENTRYPOINT ["node", "/app/src/main.ts"]
