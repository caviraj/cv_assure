# Agent 5 — CLI & Dashboard (Wave 3)

## Mission
Expose the engines built in Wave 2 through a headless CLI and a fully local analyst
dashboard. Nothing here may reach the network at runtime: the browser bundle is built once
and served from disk, and the API binds to localhost.

## Owned files
- `cv_assure/cli.py`
- `backend/main.py`
- `backend/routes.py`
- `frontend/package.json`
- `frontend/vite.config.ts`
- `frontend/tsconfig.json`
- `frontend/index.html`
- `frontend/src/types.ts`
- `frontend/src/api.ts`
- `frontend/src/main.tsx`
- `frontend/src/styles.css`
- `frontend/src/App.tsx`

## CLI (`cv-assure`)
Built with Typer. Exit codes are the contract the red-team gate and CI depend on:
`0 = ACCEPT`, `1 = REVIEW`, `2 = QUARANTINE` (and `2` for a tampered audit log).

- `scan --dataset <path> --format coco|yolo [--model ...] [--black-box]
  [--reference ...] [--metadata ...] [--logs ...] [--key ...] [--seed 0] [--out report.json]`
  - Loads the dataset, builds the `ModelWrapper`, runs `data_integrity`, `dist_shift`,
    `model_integrity`, signs the report with Ed25519, and appends to the hash-chained
    `.jsonl` audit log.
  - Generates `keys/ed25519.pem` / `keys/ed25519.pub` on first run if no key is supplied.
  - A single module failure must not abort the run: it becomes a `ModuleSummary` limitation.
- `verify-logs [--logs audit.jsonl] [--pubkey keys/ed25519.pub]`
  - Recomputes the hash chain and checks every signature; exits `2` on any finding.
- `serve [--report report.json] [--host 127.0.0.1] [--port 8000]`
  - Serves the built `frontend/dist` plus the JSON API from the same origin.
- `version`

## Backend
`backend/main.py::create_app()` mounts `routes.router` under `/api` and serves
`frontend/dist` as static files. The report path comes from `--report` or
`CV_ASSURE_REPORT`; it is read per request so a rescan is visible without a restart.

Endpoints:
- `GET /api/report` — the full signed report plus verification status.
- `GET /api/findings?severity=HIGH,CRITICAL&module=data_integrity` — filtered findings.
- `GET /api/sources` — source/contributor risk roll-up.
- `GET /api/image/{asset_id}` — the source image, served only from inside the dataset root
  (path traversal is rejected with 400/404).
- `POST /api/disposition` — analyst override, written back to the report.
- `GET /api/audit/verify` — audit-chain status for the header badge.
- `GET /api/health` — `{"status": "ok"}`.

## Frontend
Vite + React + TypeScript + Tailwind, built to `frontend/dist` and served offline.
- No CDN, no remote fonts, no telemetry. System fonts only (`Segoe UI Variable`,
  `Cascadia Mono`).
- Visual language: dark "evidence rail + verdict seal" — severity rail on the left, finding
  list in the centre, signed-verdict seal and module coverage on the right.
- The dashboard must render a report with zero findings and a report with
  `QUARANTINE` without layout breakage.

## Build constraint
Smart App Control on the target Windows host blocks Rollup's native `.node` binary, so
`frontend/package.json` overrides `rollup` with `npm:@rollup/wasm-node@^4.0.0`. Keep that
override or `npm run build` fails on this machine. `node_modules/` and `dist/` are build
outputs, not sources.

## Acceptance
- `python -m cv_assure.cli scan ...` writes a signed report and the expected exit code.
- `verify-logs` returns `0` on an intact chain and `2` after a line is removed.
- `npm run build` succeeds offline and `frontend/dist/index.html` references only local
  assets.
- `GET /api/report`, `/api/findings`, `/api/image/{id}`, `/api/health` respond from a
  `TestClient`; a traversal attempt is refused.
