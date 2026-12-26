# HalluciGuard deployment

## Source-defined topology (not a hosted release receipt)

- Root `vercel.json` builds `frontend-v2`. Public main's routed `/chat` still uses a demonstration simulation; a healthy frontend is not evidence of live verification.
- Frontend review PR #59 replaces that route with direct browser requests to the FastAPI origin. A Next.js proxy or same-origin layout has not been validated.
- Root `render.yaml` defines a Uvicorn service for `orchestration.api:app`, a 1 GB disk and `AUTH_DB_PATH=/var/data/halluciguard_users.db`. This describes the blueprint, not an observed deployment or verified backup. Memory's separate relative storage defaults are not automatically on that disk.
- The blueprint explicitly sets `N8N_RETRIEVAL_ENABLED=false`; it does not establish the live workflow/tunnel state. Never start, reconfigure or probe a shared n8n service without separate authorization.
- Backend review PR #61 enforces an explicit final-answer release contract. The frontend and backend reviews need compatible staging and verification before promotion.

The blueprint specifies `plan: standard`; confirm hosting cost before provisioning anything. No paid services or live deployment are authorized by this document.

## Protected backend settings

At least one configured LLM provider key is required by the provider router (blueprint order: Groq, Gemini, OpenRouter). The server also requires a `JWT_SECRET` of at least 32 characters to issue/validate tokens. Configure `GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, and `JWT_SECRET` in approved backend secret storage as applicable. Do not publish values or expose provider credentials to the browser. Any Google client IDs must correspond to the authorized frontend/backend configuration.

For the separate-origin frontend review, explicitly supply `NEXT_PUBLIC_BACKEND_URL` as the intended HTTPS backend origin at frontend build time. Configure `CORS_ORIGINS` on the API with the exact permitted frontend origin; avoid broad origin regex and wildcards. The optional `CORS_ORIGIN_REGEX` is not a substitute for authentication.

## Local development

Use a disposable checkout and already-provisioned dependencies. If installation, model downloads or real provider/retrieval access are needed, arrange an isolated approved development environment first. Do not run the production blueprint or point a local frontend at the existing deployment. Local runtime definitions are `uvicorn orchestration.api:app --host 127.0.0.1 --port 8000` and `npm run dev` within `frontend-v2`; these are not offline smoke commands and may initialize real dependencies. Prefer the synthetic tests in the incident runbook before starting a runtime.

## Release and recovery checks

- Shallow `GET /health` is process liveness, not readiness.
- Deep `GET /health?deep=true` performs component checks and a provider network check; only use it in an authorized isolated environment. Even healthy is not proof of actual verification, auth, data durability, or capacity.
- Run the appropriate branch's synthetic route and frontend fixtures, build, inspect explicit release/withheld outcome, and verify real functionality in authorized staging before release. No unapproved live probe.
- For recovery, data backup/restore, rollback compatibility, alerts and outstanding release gates, see [Incident response and recovery](incident-response.md). Verifier-only development commands are in [runbook.md](runbook.md).
