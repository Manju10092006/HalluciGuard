# HalluciGuard frontend

The Next.js `/chat` workspace sends guest text queries to the canonical
HalluciGuard `POST /verify` API. It never substitutes a simulated verdict or
evidence on failure. Account actions, file ingestion and flow creation are not
wired on this route. Conversation recents are in memory for the current page;
individual requests do not send prior turns or account tokens.

## Local use

```sh
npm ci --ignore-scripts
NEXT_PUBLIC_BACKEND_URL=http://127.0.0.1:8000 npm run dev
```

Visit `http://localhost:3000/chat`. The backend must already be running and
must allow the app's origin in `CORS_ORIGINS` for cross-origin requests. Set
`NEXT_PUBLIC_BACKEND_URL` at build time in non-development environments. This
is a public origin, not a secret. If the production frontend is built without
it, the workspace does not send the query and reports missing configuration.
This change does not alter backend settings, deployment configuration, or any
n8n workflow.

## Verification contract

Only a nonempty `final_response` with terminal status `accepted`, verification
status `verified_and_accepted`, and Judge decision `ACCEPT` is displayed as a
released answer. Unknown/partial terminal data does not authorize release.
Rejected or escalated runs show no answer; any returned claims and passages are
diagnostics. Agent stages reflect `agent_outcomes`; an absent trace and an
explicit not-required stage are different states. The UI does not infer
progress percentages from elapsed time, or infer independent sources from a
passage count.

## Offline contract checks

```sh
node --test test/verify-chat.test.mjs
```

The check includes a loopback HTTP fixture and does not use a live
verification provider. It verifies response mapping, transport errors,
withheld answers, missing trace data, and source URL filtering.

## Optional browser smoke test

Build with the loopback fixture address:

```sh
NEXT_TELEMETRY_DISABLED=1 NEXT_PUBLIC_BACKEND_URL=http://127.0.0.1:18765 npm run build
```

With Playwright Core resolvable by Node, and a Chromium executable available
(either the installed Playwright browser or the `CHROMIUM_BIN` environment
variable), run `node test/verify-chat.browser.cjs`. The script binds ports
18765 and 18766 on `127.0.0.1`, runs the production standalone frontend, and
blocks external browser requests. It exercises the released, human-review
and transport-failure paths at desktop width and release at 390 px. These
synthetic tests do not certify model quality, provider health, authentication,
or performance at production load.
