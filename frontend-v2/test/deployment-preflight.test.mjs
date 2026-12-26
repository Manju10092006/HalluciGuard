import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { test } from "node:test";

const script = fileURLToPath(new URL("../scripts/deployment-preflight.mjs", import.meta.url));
const base = {
  FRONTEND_ORIGIN: "https://preview.example.test",
  NEXT_PUBLIC_BACKEND_URL: "https://verifier.example.test",
  CORS_ORIGINS: "http://localhost:3000, https://preview.example.test",
  N8N_RETRIEVAL_ENABLED: "false",
};
const run = (overrides = {}) => spawnSync(process.execPath, [script], {
  encoding: "utf8", env: { ...base, ...overrides },
});
test("valid separate HTTPS origins pass without claiming remote readiness", () => {
  const result = run();
  assert.equal(result.status, 0);
  assert.match(result.stdout, /Not verified/);
});
test("rejects wildcard, other preview origin and trailing slash", () => {
  for (const CORS_ORIGINS of ["*", "https://other.example.test", base.FRONTEND_ORIGIN + "/"]) {
    const result = run({ CORS_ORIGINS });
    assert.equal(result.status, 1);
    assert.match(result.stderr, /explicitly name/);
  }
});
test("blocks missing/enabled n8n, local backends and unvalidated shared origin", () => {
  for (const options of [
    { N8N_RETRIEVAL_ENABLED: "" }, { N8N_RETRIEVAL_ENABLED: "true" },
    { NEXT_PUBLIC_BACKEND_URL: "http://localhost:8000" },
    { NEXT_PUBLIC_BACKEND_URL: base.FRONTEND_ORIGIN },
  ]) assert.equal(run(options).status, 1);
});
test("does not print embedded credentials when supplied by mistake", () => {
  const result = run({ NEXT_PUBLIC_BACKEND_URL: "https://person:fixture-secret@verifier.example.test" });
  assert.equal(result.status, 1);
  assert.doesNotMatch(result.stdout + result.stderr, /fixture-secret|person/);
});
