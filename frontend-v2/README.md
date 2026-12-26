# HalluciGuard frontend

The Next.js `/chat` workspace sends guest text queries to the canonical
HalluciGuard `POST /verify` API. It never substitutes a simulated verdict or
evidence on failure. The client accepts JSON responses only, with an 8 MiB
ceiling on decoded response bytes. An oversized, malformed or unreadable
response is discarded in full rather than partially displayed or treated as a
release. A separate per-result display budget limits raw claim records to 64,
passages per claim to 32 and total passages to 128 (including empty records).
Input strings consumed by the display mapper are measured in UTF-16 code
units, at most 262,144 in aggregate: answer 32,768; each claim and excerpt
8,192; title 1,024; source 512; URL and stage reason 4,096; enum/status labels
128. No oversized answer, claim or evidence list is cut to fit; the workspace
shows a no-result notice and allows a narrower query. These are conservative
client-side review limits, not measured capacity or server-side quotas.
Account actions, file ingestion and flow creation are not
wired on this route. Conversation recents are in memory for the current page;
individual requests do not send prior turns or account tokens. Page-only history
admits at most six conversations, six submitted attempts in one conversation,
and eighteen attempts total. Failed or over-budget verifier requests count and
keep their submitted query with a no-result status. New submissions at a
limit are refused before contacting the service and keep the composer draft;
nothing is automatically evicted. Start another chat if only its own limit
was reached, or explicitly remove a selected chat using the confirmation
control to free page capacity. Removing a chat is irreversible within this
page; it does not affect server data. Refreshing the page still loses all
guest history. A synchronous per-page request gate admits only one request;
it cannot establish server concurrency or cancel backend work after HTTP
abort. The numbers cap retained records and per-chat result rows, not a
measured memory/DOM or production throughput guarantee.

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

Citation navigation is opt-in. A source name supplied by the verifier is
reported as such, not treated as a URL or confirmed host. Only explicit
absolute HTTP(S) citation URLs with an unambiguous authority and no embedded
credentials are eligible for a link; unsafe schemes, parser-repaired forms,
and malformed or absent URLs remain inspectable as reported passage text
without navigation. The drawer shows the normalized destination and opens it
in a separate tab with opener/referrer protection. This is a syntactic check,
not a fetch, authenticity check, safety endorsement, or validation of the
reported passage; user-selected destinations may redirect.
The evidence drawer is a modal with visible keyboard focus. Closing via
Escape, backdrop or either close control restores focus to the initiating
passage button, or the workspace if that button no longer exists.

Only a case whose displayed result is a confirmed backend-reported Judge
release offers **Download report (JSON)**. The explicit button creates one
local JSON file, `halluciguard-verification-report.json`, containing that
case's released answer, displayed claims and passages, and reported stage
outcomes. It does not add the original user query or read other chats, hidden drafts,
raw backend metadata, account tokens or browser history. Citation names,
relationships and excerpts remain reported evidence, not independently
verified provenance. For privacy the report includes only eligible reported
URL origins, never paths, query strings or fragments; the evidence drawer
retains its normalized on-screen URL. Unavailable citations have a status
and no destination. Held/unconfirmed cases and failed requests do not offer
a report. Download is user-initiated, uses a temporary local Blob URL and
does not contact the verifier or add persistence. The UI reports that a
download was requested, not that the browser saved it. Review the displayed
text for sensitive content before sharing.

## Offline contract checks

```sh
node --test test/verify-chat.test.mjs test/page-history.test.mjs test/evidence-focus.test.mjs test/verification-report.test.mjs
```

The check includes a loopback HTTP fixture and does not use a live
verification provider. It verifies response mapping, transport errors,
withheld answers, missing trace data, source URL filtering, split UTF-8
characters, malformed media/JSON, the inclusive decoded-byte boundary, stream
cancellation, and compressed HTTP output. The limit is a conservative review
candidate; measure actual legitimate report sizes with authorized staging data
before rollout. It does not cancel server-side inference or bound rendered
DOM cost for every valid JSON object.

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

## Isolated deployment configuration preflight

Run this with the intended public frontend and verifier origins and the
intended isolated backend settings (not secrets):

```sh
FRONTEND_ORIGIN=https://preview.example.test \
NEXT_PUBLIC_BACKEND_URL=https://verifier.example.test \
CORS_ORIGINS=https://preview.example.test \
N8N_RETRIEVAL_ENABLED=false \
node scripts/deployment-preflight.mjs

node --test test/deployment-preflight.test.mjs test/verify-chat.test.mjs
```

This validates a separate-origin configuration locally without making network
requests. It does not verify hosted settings, connectivity, credentials,
latency, or costs. Do not provision the checked-in Render blueprint for a
no-new-cost preview: it declares a Standard service, a disk, and model
downloads. An isolated frontend with a synthetic verifier is sufficient to
review the UI without a live backend, providers, or the existing n8n tunnel.
A real preview requires an authorized verifier at the intended HTTPS origin,
an exact matching CORS entry, and confirmation of provider and hosting terms.
