# Isolated paired release regression (synthetic only)

The exact PR59 frontend is exercised against the source-defined FastAPI verification routes at PR61 commit `baecd523bd826477eead83277d7fa9e112953451`. Both systems listen only on loopback; the fixture loads pinned API source and an injected synthetic graph, disables lifespan and refuses credentials, unrelated routes and external traffic. It does not load models, actual graph dependencies, providers, authentication storage, n8n or the live tunnel.

In the exact isolated frontend checkout with pinned dependencies:

```sh
NEXT_PUBLIC_BACKEND_URL=http://127.0.0.1:8766 NEXT_TELEMETRY_DISABLED=1 npm run build
PAIR_BACKEND_ROOT=/path/to/pinned-pr61 \
PAIR_PYTHON=/path/to/python CHROMIUM_BIN=/path/to/chromium \
NODE_PATH=/path/to/local/playwright/node_modules \
node test/paired-release.browser.cjs
```

The harness requires exclusive ports 8765, 8766, and 8767 and confirms its own processes before sending requests. Use only the supplied fictional cases. It checks real browser-to-HTTP accepted, held, missing final, contradictory, 500, display budget and 8 MiB response budget cases, CORS allowed/denied, and an explicit report download that excludes drafts and citation paths. A failed original cross-origin browser read still allowed the synthetic graph call; the supplied-Origin admission gate introduced in PR61 now rejects forbidden supplied origins before graph work. This is **not authentication**, and originless non-browser clients remain supported.

Root fresh Next production build, 24 isolated backend/direct/graph-presentation tests and seven actual paired Chromium cases passed. The backend now also bounds complete request bodies to 8 MiB, upload time to 30 seconds and active verification request coroutines to four per process; these are engineering admission defaults, not a provider throughput or cancellation guarantee. No actual provider, retrieval, real graph/Memory storage, deployed CORS, user account, real-world accuracy, capacity, or production rollout has been verified.
