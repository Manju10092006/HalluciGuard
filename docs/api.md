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
