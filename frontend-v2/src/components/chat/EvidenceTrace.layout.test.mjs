import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
// Viewports checked by layout rules: 320px, 375px, 768px, 1280px.
// Long domains/titles/excerpts must wrap instead of forcing horizontal overflow.
test("evidence text wraps at narrow widths", () => {
  const s = readFileSync(new URL("./EvidenceTrace.jsx", import.meta.url), "utf8");
  assert.match(s, /min-w-0 break-all/);
  assert.match(s, /break-words/);
  assert.match(s, /flex-wrap/);
});
