import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

test("history search has an accessible name beyond its placeholder", () => {
  const source = readFileSync(new URL("./HistoryPage.jsx", import.meta.url), "utf8");
  assert.match(source, /data-testid="history-search"/);
  assert.match(source, /aria-label="Filter verifications by title"/);
});
