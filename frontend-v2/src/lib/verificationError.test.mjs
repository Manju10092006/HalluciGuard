import assert from "node:assert/strict";
import test from "node:test";
import { verificationErrorMessage } from "./verificationError.js";

test("timeout is explicit and produces no verdict", () => {
  assert.match(
    verificationErrorMessage({ code: "ECONNABORTED", message: "timeout of 180000ms exceeded" }),
    /timed out.*No verdict was produced/i,
  );
});

test("unavailable service is explicit and produces no verdict", () => {
  assert.match(
    verificationErrorMessage({ message: "Network Error" }),
    /unavailable.*No verdict was produced/i,
  );
});

test("structured API detail cannot leak an object into the UI", () => {
  const message = verificationErrorMessage({
    response: { data: { detail: [{ msg: "field required" }] } },
  });
  assert.equal(typeof message, "string");
  assert.match(message, /No verdict was produced/);
});
