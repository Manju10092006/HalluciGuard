import assert from "node:assert/strict";
import { test } from "node:test";
import { restoreEvidenceFocus } from "../src/lib/evidence-focus.mjs";

function fixture() {
  const document = { activeElement: null };
  const event = { defaultPrevented: false, preventDefault() { this.defaultPrevented = true; } };
  const node = (options = {}) => ({
    ownerDocument: document, isConnected: true, disabled: false, calls: [],
    focus(options) { this.calls.push(options); document.activeElement = this; },
    ...options,
  });
  return { document, event, node };
}

test("restores actual connected initiating button without scrolling or touching fallback", () => {
  const { document, event, node } = fixture();
  const opener = node(), fallback = node();
  assert.equal(restoreEvidenceFocus(event, opener, fallback), true);
  assert.equal(document.activeElement, opener);
  assert.deepEqual(opener.calls, [{ preventScroll: true }]);
  assert.deepEqual(fallback.calls, []);
  assert.equal(event.defaultPrevented, true);
});

test("fallback is used when original button was removed or disabled", () => {
  for (const options of [{ isConnected: false }, { disabled: true }]) {
    const { document, event, node } = fixture();
    const opener = node(options), fallback = node();
    assert.equal(restoreEvidenceFocus(event, opener, fallback), true);
    assert.equal(document.activeElement, fallback);
    assert.equal(opener.calls.length, 0);
    assert.equal(event.defaultPrevented, true);
  }
});

test("focus failure or exception on connected opener still tries stable workspace", () => {
  for (const focus of [() => {}, () => { throw new Error("Synthetic focus failure"); }]) {
    const { document, event, node } = fixture();
    const opener = node({ focus }), fallback = node();
    assert.equal(restoreEvidenceFocus(event, opener, fallback), true);
    assert.equal(document.activeElement, fallback);
    assert.equal(event.defaultPrevented, true);
  }
});

test("does not prevent library default when no focus target can be restored", () => {
  const { event, node } = fixture();
  assert.equal(restoreEvidenceFocus(event, null, node({ isConnected: false })), false);
  assert.equal(event.defaultPrevented, false);
});
