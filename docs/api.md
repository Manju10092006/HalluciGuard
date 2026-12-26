# API reference

This is a route inventory, not a replacement for generated OpenAPI. Run the relevant FastAPI app and open `/docs` for current request/response schemas.

## Product API — `orchestration.api:app`

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/` | Service metadata |
| `GET` | `/health` | Runtime and dependency health |
| `POST` | `/verify` | Canonical end-to-end verification |
| `POST` | `/api/v1/verify` | Compatibility alias for verification |
| `POST` | `/auth/register` | Local account registration when enabled |
| `POST` | `/auth/login` | Credential login |
| `POST` | `/auth/google`, `/api/v1/auth/google` | Google identity login |
| `GET` | `/auth/me` | Current authenticated user |
| `POST` | `/auth/logout` | Session logout |
| `GET/POST/DELETE` | `/api/history` | User verification history |

Minimal query-only request:

```json
{
  "user_query": "Who founded Microsoft?",
  "generation_mode": "normal"
}
```

The response includes generation metadata, claim analysis, Detector, Verifier, Judge, optional correction/reverification, Memory, terminal status, trace and structured errors.

### Released answer boundary

`final_response` is a released-answer string only when the pipeline supplies a
nonempty explicit final string, terminal status `accepted`, verification
status `verified_and_accepted`, and an explicit Judge decision `ACCEPT`
with no conflicting canonical or legacy Judge record. It is never filled
from `draft_response` or `llm_response`.

Otherwise `final_response` is JSON null. An explicit, non-released pipeline
final string is preserved separately as `diagnostic_response` (string or
null); the existing draft field, claim evidence, Judge and trace remain
diagnostic and must not be displayed as a released answer. An inconsistent
acceptance assertion is returned as `human_review` /
`human_review_required` with `release_blocked_reason` equal to
`missing_final_response` or `acceptance_markers_inconsistent`. That means
release is withheld pending review, not that a human has actually reviewed
the case. Explicit rejection/fallback/review results retain their reported
status. Both verification routes use the same boundary.

Synthetic HTTP contract validation (no model, provider, authentication store,
network, or startup):

```sh
python -m unittest discover -s orchestration/tests -p test_api_release_boundary.py
```

The Gradio `/ui` callback and the seven-agent CLI's final display now use
the same release predicate. An unconfirmed answer is withheld; CLI earlier
agent outputs and optional raw state are diagnostic only, not released
answers. Tests execute the actual callback and CLI display functions with
synthetic graph state, without starting Gradio, GPU, graph, or providers:

```sh
python -m unittest discover -s orchestration/tests -p test_direct_release_boundary.py
```

These presentation-level gates do not independently establish factual
accuracy, model execution, or the safety of other direct graph clients;
those remain separate release checks.

## Development APIs

### Detector

- `GET /health`
- `POST /v1/detect` with `user_query`, `draft_answer` and non-empty `evidence`.

### Verifier

- `POST /verify`
- `GET /health`, `/domains`, `/pipeline`, `/metrics`.

### Corrector

- `POST /correct` with the canonical correction request.

### Memory

Includes `/store`, `/store/batch`, `/recall`, fact update/delete, cache controls, trust, patterns, knowledge-graph, vector search, health, stats, domains, save and metrics routes.

## Authentication and CORS

Production deployments must configure `JWT_SECRET`, permitted `CORS_ORIGINS`, and any Google client ID. SQLite auth/history paths belong under ignored runtime `data/`. Never expose backend provider credentials to the browser.

CORS response headers do not authorize requests or guarantee that a disallowed cross-origin POST never executes. Both product verification routes reject a supplied unauthorized, malformed, opaque (`null`) or duplicate `Origin` with HTTP 403 before invoking the graph. They allow the exact configured CORS origins, the configured full-match `CORS_ORIGIN_REGEX` if present, and same-origin browser calls whose Origin matches the ASGI server address and scheme. The guard does not trust client Host or forwarded-host headers. Behind a reverse proxy or for a DNS alias, explicitly allow the intended public backend origin when needed. Originless clients (e.g. CLI/service calls) are unchanged. This is browser-origin admission only: a non-browser client can omit or forge `Origin`; authentication, authorization, rate limits and abuse protection remain separate requirements. The synthetic route suite checks direct POST rejection, zero graph calls, and CORS preflight allow/deny behavior without running providers.

### Verification request admission

The two product POST verification aliases share one per-process resource budget before FastAPI parses the JSON. The engineering defaults are:

- **8 MiB complete request body** (8,388,608 bytes), including JSON framing. A declared length above cap returns generic HTTP 413 without reading the body; a streamed/chunked body is checked as chunks arrive and stopped at the ceiling. Invalid, duplicate, or inconsistent Content-Length returns HTTP 400.
- **30 seconds** to receive the complete body once admitted. An incomplete/slow upload beyond this deadline returns generic HTTP 408. A disconnect before completion never invokes the graph.
- **4 active admitted verification request coroutines per process**, shared by both aliases, covering upload, JSON validation, graph call and the awaited route response. When full, reject immediately with generic HTTP 503 and Retry-After: 1 (retry guidance, not guaranteed readiness). No unbounded queue or wait for capacity. CORS remains outermost; allowed-origin error responses retain CORS headers, ordinary schema/JSON errors still follow FastAPI validation, and other routes/OPTIONS are unchanged.

The body ceiling is derived from current field maxima (the synthetic maximum escaped-astral JSON request was 8,043,390 bytes and accepted by actual route fixture). It intentionally rejects arbitrary excess JSON whitespace/ignored fields. These limits are not measured production capacity, not per-user authentication/rate limiting, and not distributed concurrency control. A proxy/server may buffer data before the ASGI application; configure and test ingress limits separately. The upload deadline is not a graph execution deadline; an ASGI coroutine cancellation or browser timeout does not prove underlying provider threads or remote work stopped. Do not release an incomplete answer to recover from overload.

Run the existing synthetic API contract tests to exercise actual routes, declared/chunked oversized requests, malformed length/JSON, allowed CORS, deadline/disconnect, maximum schema, and concurrent overload/recovery. No real provider or data is used. A full authenticated, representative load test and measured worker/provider limits remain release gates.

### Supplied credentials and account recovery

The two verification aliases retain the existing anonymous path only when the Authorization header is absent. If any credential is explicitly supplied, resolve its identity before graph/provider work; malformed, invalid, expired, ambiguous duplicate, or missing-account tokens return HTTP 401 with the Bearer challenge and never become an anonymous verification request. An authenticated result is saved only for the already-resolved account; guest results are not automatically saved in account history.

A valid JWT is not an account recovery mechanism. Token lookup requires the subject to exist in the account database and does not recreate or replace rows using token claims. If an account database is lost/reset or the subject was removed, recover the authorized database or reauthenticate/register via the intended flow, rather than resurrect the account from an old token. This prevents a still-valid stale token from replacing a newer account with the same unique email. This does **not** implement per-token revocation, production OAuth verification, a database migration/backup, tenant-complete authorization, provider abuse prevention, or a mandatory login policy for guest verification; those remain distinct release gates.

Run the synthetic auth-admission tests with the existing Python/PyJWT runtime:

```sh
python -B -m unittest discover -s orchestration/tests -p test_auth_admission_boundary.py -v
```

The test exercises actual signed synthetic JWTs, disposable in-memory SQLite accounts/history and actual API routes using a graph stub. Google/network/provider access is deliberately forbidden, and no actual account database is opened.
