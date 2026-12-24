FROM node:22-bookworm-slim@sha256:be979e5523c76fa4d5ca4ebd3099078f220aa47ec39c48ad5b5df9314debd6eb AS frontend-deps
WORKDIR /web
COPY frontend/package*.json ./
RUN --mount=type=cache,target=/root/.npm npm ci --no-audit --no-fund --fetch-retries=2 --fetch-timeout=30000

FROM frontend-deps AS frontend-build
WORKDIR /web
COPY frontend/index.html frontend/tsconfig.json frontend/vite.config.ts frontend/openapi.json ./
COPY frontend/src ./src
RUN npm run build

FROM frontend-build AS frontend-test
COPY frontend/tests/unit ./tests/unit
CMD ["npm", "test"]

FROM mcr.microsoft.com/playwright:v1.65.2-noble@sha256:d25b33f3d4d72b7cdc149823ebe8ced8df5d9cd2ceb543cfc92e1bfac071d2e5 AS frontend-e2e
WORKDIR /web
COPY --from=frontend-deps /web/node_modules ./node_modules
COPY frontend/package.json frontend/playwright.config.ts ./
COPY frontend/tests/e2e ./tests/e2e
CMD ["npm", "run", "test:e2e"]

FROM nginx:1.30.8-alpine@sha256:8eb04fe3b385090e9aa02961f77398ad09b6bf33ab07f6669a5bb7acce22c0d3

COPY deploy/nginx/nginx.conf /etc/nginx/nginx.conf
COPY --from=frontend-build /web/dist /usr/share/nginx/html
USER nginx
EXPOSE 8080
ENTRYPOINT ["nginx"]
CMD ["-g", "daemon off;"]
