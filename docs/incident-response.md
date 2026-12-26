# Incident response and recovery

This is the product incident runbook, not the [Verifier development commands](runbook.md). Use it to explain and recover the system without treating an unavailable verification service as a successful answer.

## Read before operating

Source audit (2026-12-26): public main `27314a0`; frontend review PR #59 `6b87edb`; backend release-boundary review PR #61 `d04f546`. The review branches are separate candidates, not a deployed pair. This audit did **not** contact a hosted service, n8n, a tunnel, a model/provider, or production data. Existing local fixture test evidence is not an uptime, capacity, safety, or accuracy claim.

**Do not restart, probe, reconfigure, or route traffic into an existing n8n workflow/tunnel without its owner's separate authorization.** Any future staging must use an isolated environment, approved credentials and costs, disposable data, and explicit n8n disablement. Never execute a blueprint to provision resources blindly.

## 1. Know what runs where

| Boundary | Source-defined behavior | What is not established |
| --- | --- | --- |
| Browser / Next.js | Root `vercel.json` builds `frontend-v2`. Public main's routed `/chat` uses a heuristic/timer simulation in `HalluciGuardShell.jsx`; do not call it live verification. PR #59 replaces that route with a direct browser-to-FastAPI request, explicit withheld/error states, bounded response/render/history, and local-only report download. | Hosted revision, real backend origin/CORS, account and durable chat history flow. |
| Product API | `render.yaml` starts `orchestration.api:app` via Uvicorn. `Dockerfile` is another runtime definition and uses shallow health. `POST /verify` and `POST /api/v1/verify` invoke Base LLM → Detector/Claim Analyzer → Verifier → grounded Detector → Judge → conditional Corrector/ReVerifier → Memory. | Which hosting definition is deployed, model files actually available, cost/capacity or availability. The Render blueprint specifies `plan: standard` and a 1 GB disk; do not assume this is free or provision it without approval. |
| LLM / retrieval | Provider router selects configured Groq, Gemini, OpenRouter in blueprint order; Verifier uses Python retrieval adapters, ranking and NLI. `N8N_RETRIEVAL_ENABLED=false` in the checked blueprint; optional n8n is a separate broker, not a verdict authority. | Real provider reachability, limits, costs, model downloads, live retrieval, service latency, n8n settings or ownership. |
| Auth and saved history | `orchestration/auth.py` uses SQLite, password hashing, signed HS256 JWT and owner-scoped history reads/deletes. Blueprint maps `AUTH_DB_PATH` to `/var/data/halluciguard_users.db`. | Actual mount/database, encryption at rest, secure account lifecycle, backup/restore, and full tenant/auth tests. Hashing and signed JWT are not database encryption. |
| Memory | In-process MemoryAgent in graph; optional separate Memory API exists. Knowledge graph, SQLite cache/patterns/trust and FAISS files default to relative `data/` paths; independently configured properties are listed below. | Persistent Memory disk mapping, coordinated snapshot consistency, retention, tenant isolation, storage quotas, durable recovery. The auth disk does not itself prove Memory persistence. |

Sources: [deployment blueprint](../render.yaml), [container](../Dockerfile), [frontend config](../vercel.json), [API](../orchestration/api.py), [runtime validation](../orchestration/runtime_validation.py), [graph](../orchestration/graph.py), [Memory settings](../agents/memory_agent/config/settings.py). The candidate-specific behavior above is not asserted for public main.

## 2. If the app crashes: decision tree

1. Record UTC time, expected vs observed symptom, last known good frontend/backend commit IDs and environment, an opaque request/execution ID if available, and HTTP status. Do not include prompts, draft answers, evidence text, credentials, tokens, user rows, actual service origins or transient URLs in a ticket.
2. **Unsafe output (highest priority):** if a held, malformed, contradictory, incomplete, or simulated answer is presented as verified, or one user's data is visible to another, stop exposing that affected verification surface by an authorized maintenance mechanism. Do not retry until the release or access boundary is confirmed. Preserve redacted evidence and escalate to the owner; never switch to a mock to make the dashboard appear healthy.
3. **Browser fails / API unreachable:** confirm which revision actually serves the affected route. On a dedicated authorized staging deployment, check the explicit HTTPS frontend and backend origins, browser console/network status, request limits and exact CORS preflight. Never disable CORS or add a global wildcard to fix an error.
4. **API process down:** use the hosting dashboard's redacted process/build logs and resource counters, check recent deploy, memory/disk exhaustion, runtime/model provisioning, and environment names. Restart only the affected authorized process after checking ongoing writes and saving required data. Do not restart shared retrieval brokers or tunnels.
5. **API process up but verification unavailable:** inspect dependency status, configured provider/model choices, timeouts, quotas, retrieval/NLI errors and reported failed stage. Missing evidence is uncertainty, not refutation; reject/withhold rather than bypass the Judge or ReVerifier. A provider error is not permission to enable a fake result, another paid service or unapproved n8n.
6. **Memory/history failure:** distinguish failed Memory side effect, user history failure, and verification failure. A valid accepted answer need not become false because its audit write failed. Persisted history must not be claimed if the write failed. Do not delete/reset DB or vector data to make the app start; preserve original state and restore only into a separate isolated copy first.
7. **Recovery check:** validate the exact restored frontend/backend pair, expected release and withheld paths, CORS, and owner isolation. If not proven safe, keep affected functionality unavailable. Record the recovery evidence and outstanding risks.

### Health signals and their limits

| Check | Interpretation |
| --- | --- |
| Product `GET /health` | Shallow process response sets `status` and `backend_status` to `healthy`; it does not check models, providers, DB writes or verifier correctness. HTTP 200 is not readiness. |
| Product `GET /health?deep=true` | Calls `validate_orchestration_startup()` and `BaseLLMService.health(check_network=True)`. Inspect JSON `status`, `backend_status`, component metadata and four Base LLM readiness flags (provider, model, key, endpoint). This is **not** a passive probe: it may contact a provider, import heavy components and expose diagnostic details. Do not call against live or unapproved environments; do not run on every liveness tick. Even healthy does not prove model inference, verifier accuracy, storage health, or real release. |
| Optional Memory API `GET /health`, `GET /stats`, `GET /metrics` | Separate app, not product readiness. The health route returns healthy after inspecting initialized component counts; it does not establish disk recoverability. Metrics only if this separate app is configured and authorized. Do not expose Memory development endpoints publicly. |
| Product `POST /verify` or alias | End-to-end verification only with explicitly approved provider/retrieval configuration. Do not run a real smoke during a docs audit or via live service. For routine checks first use synthetic local route tests below. |

There is no separately verified production readiness endpoint, alerting service, load test or incident-response SLO. Do not claim a recovery time or 100-user capacity from shallow health, build output or synthetic tests.

## 3. Configuration and release gates

- Browser-visible `NEXT_PUBLIC_BACKEND_URL` is a public **origin**, not a secret. PR #59 requires a separate HTTPS origin, no userinfo/path/query/fragment; rebuild the frontend after changing this build-time value. A same-origin proxy has not been validated. Do not rely on the older `BACKEND_URL` documentation alone.
- Product API reads comma-separated `CORS_ORIGINS` and optional `CORS_ORIGIN_REGEX`; the code enables credentials and permits GET/POST/DELETE/OPTIONS and explicit Authorization/Content-Type/Accept/X-Request-ID headers. Allow only exact intended frontend origins; do not widen regex to accept unknown origins. CORS is not authentication.
- Provider keys (`GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`), `JWT_SECRET` (at least 32 characters), and any retrieval credentials belong only in protected backend configuration. Google public client IDs must match the authorized backend/browser configuration. Never publish credential values; secret rotation is a separate owner action and JWT rotation invalidates sessions.
- Retain strict verification settings; do not turn on detector-only acceptance, a mock fallback, or disable evidence checks to recover. The blueprint has `ALWAYS_VERIFY=true`, `ALLOW_DETECTOR_FAST_PATH=false`, `N8N_RETRIEVAL_ENABLED=false`, and permits model downloads; staging requires explicit approved model provisioning rather than uncontrolled downloads.
- PR #59 has an 180-second browser deadline, 8 MiB response limit and aggregate display/history limits. Oversized/malformed responses are rejected as a whole, not truncated into a successful result. Browser cancellation does **not** prove upstream graph execution stops. Rate/concurrency limits, server-side scheduling/cancellation and sustained load have not been demonstrated.
- PR #61 requires explicit nonblank final answer, terminal `accepted`, verification `verified_and_accepted` and unambiguous explicit Judge ACCEPT; otherwise no released answer. Corrected text must be the reviewed candidate and Memory cannot manufacture a final. Diagnostic draft and claims are not a verified answer. The frontend and backend must agree on this contract before release. Current public main still has draft fallback, so rolling back blindly to it can reintroduce unsafe behavior.
- Do not present an older fixture/demo as a released decision. Source URLs may be reported but are not independently authenticated by the presentation layer.

## 4. Data backup and restore

Identify actual effective paths on the authorized runtime (do not print environment values). Defaults from `orchestration/auth.py` and `agents/memory_agent/config/settings.py`:

| Data | Setting name / default | Recovery rule |
| --- | --- | --- |
| User accounts and history | `AUTH_DB_PATH`, local `data/halluciguard_users.db`; blueprint `/var/data/halluciguard_users.db` | SQLite uses WAL and foreign keys; contains sensitive user/profile/history and result JSON. Backup via SQLite online backup API or a quiesced consistent database snapshot, never copy a busy main DB file alone. |
| Verification cache | `CACHE_DB_PATH` → `data/verification_cache.db` | SQLite WAL, default TTL 86400 seconds. Cache is not canonical truth; recheck freshness after restore. |
| Patterns and source trust | `PATTERN_DB_PATH` → `data/patterns.db`; `TRUST_DB_PATH` → `data/source_trust.db` | SQLite stores. Include in the same consistent snapshot as other Memory components. |
| Knowledge graph | `KG_PERSISTENCE_PATH` → `data/knowledge_graph.json` | Save during coordinated quiescence. JSON integrity alone does not establish semantic consistency. |
| FAISS vectors | `VECTOR_STORE_PATH` → `data/vector_store/` (`entries.json`, `index.faiss`) | Preserve both files from the same snapshot along with embedding model identifier/dimension; mismatched index and metadata must not be silently treated as a valid store. |

Environment names above follow Pydantic Settings fields (case-insensitive defaults); no deployed path overrides were inspected. The Render blueprint only explicitly places the auth database under its disk; establish Memory persistence and access isolation before relying on it. Memory shutdown is best-effort; a save error may be logged without aborting the answer. Separate stores are not a distributed transaction.

**Proposed backup procedure (not configured or exercised):**

1. Establish storage ownership, encryption and ACLs, retention/deletion policy, and approved recovery-point/time objectives. The code does not establish encrypted-at-rest backups. Use encrypted, access-controlled backup destination, restricted restore operators, and a separate recovery copy; no public repositories or shared logs.
2. Quiesce verification/history/Memory writers through authorized maintenance and wait for in-flight operations. On controlled Memory shutdown, graph and vector save steps are attempted; confirm successful saves rather than assuming. Snapshot the account DB plus all Memory DB/JSON/index artifacts as one timestamped set. If a live SQLite backup is necessary, use its online backup API; a set assembled while other stores change is not an atomic cross-store snapshot.
3. Record manifest: timestamp/commit/schema version or unavailable, filenames, SHA-256 digests, size, model identifier/dimension, expected counts (non-sensitive aggregates), and backup result. Store the manifest privately and never include secrets, prompts, account names or contents. Keep secret recovery/version history in separate approved secret management.
4. Restore into **new isolated storage, not production paths**. With real credentials disabled and synthetic accounts only, check SQLite `PRAGMA integrity_check` and `PRAGMA foreign_key_check`; verify manifest checksums, JSON parseability, paired vector metadata/index compatibility, graph counts/integrity and that stale cache is not treated as verified knowledge. Exercise owner isolation, history read/delete and controlled write, Memory store/read/duplicate/failure with synthetic data. A real-data backup must be handled as sensitive and never used for fixture tests.
5. Record measured recovery time, recovered snapshot timestamp and any data gap. Only then consider an authorized cutover after approval of data-preservation and compatibility. Retain previous storage and independently verify restored data; do not discard originals or overwrite active WAL files.

No backup schedule, offsite/encrypted storage, automated recovery test, verified RPO/RTO or multi-instance Memory consistency has been established by this audit.

## 5. Safe regression and rollback

The following commands apply to the **review revisions containing those tests**, not arbitrary main. Run from an isolated checkout with already-provisioned dependencies, no real credentials or external network:

```sh
# PR #61: synthetic ASGI routes and direct/graph presentation boundary
python -B -m unittest discover -s orchestration/tests -p 'test_*release_boundary.py' -v

# PR #59: frontend contract, budget, evidence, export, and static deployment preflight tests
cd frontend-v2
node --test test/*.test.mjs
npm run build
```

The PR #59 static preflight script can validate **fictional** separate HTTPS origin settings and explicit n8n-disabled configuration, using placeholder values only. It does not check hosted CORS, credentials, health or costs. Its browser fixture uses local synthetic verifier responses; a successful build or fixture is not a live-provider result. Do not install dependencies or download models silently during an outage.

Before promoting an authorized isolated staging pair, record commit IDs, configuration version (names only), model/artifact manifest, reversible previous artifact, separate storage snapshot, and tests of a valid released answer, held/correction failure, timeout, bad response, oversized result, CORS and tenant isolation. Verify actual architecture, authentication/history persistence, memory storage, dependency readiness and representative bounded load. If any prerequisite remains unverified, keep the feature unpromoted.

Rollback only the affected verified compatible frontend/backend pair to an artifact known to enforce the release contract. Avoid reverting database schemas or overwriting data as part of a code rollback. If the last release itself can expose an unconfirmed draft or private records, use authorized maintenance/withholding rather than restore unsafe behavior. After rollback, repeat the same checks and document why it recovered or why a blocker remains.

## 6. Logs, monitoring, and incident record

Today the product API logs startup provider configuration and exceptions, and graph results contain execution/request IDs, trace, stage outcomes and errors. History-write failure is logged separately. The optional Memory API has request metrics; no evidence that alerts, production error aggregation or uptime monitors are configured. Raw exceptions and deep-health metadata may contain paths/provider context: redact before sharing; never log Authorization, cookies, JWTs, raw queries/drafts/answers, evidence text or DB rows. Keep operator-only logs on a least-privilege, retention-controlled system.

Recommended signals (future work): process restart/OOM, disk utilization and backup age, request rate and latency percentiles, HTTP error/timeout rates, verified/held/inconsistent-release counts, stage failure counts, history write error rate, Memory save/batch failure counts, and redacted request IDs for correlation. Separate product health from provider health and data durability. Define thresholds from measured baseline and obtain approval for alerts/hosting costs; no SLO, observability installation or alert routing has been verified.

Incident record template: UTC start/end; severity and user impact; component/commit/config version; first symptom; safe mitigation; redacted test evidence; data impact unknown/confirmed; rollback or recovery result; follow-up owner and release gate. Report uncertainty honestly.
