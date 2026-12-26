// Radix's controlled drawer has no SheetTrigger. Restore focus to the actual
// initiating button after close; if it was removed, use the stable workspace.
export function restoreEvidenceFocus(event, opener, fallback) {
  for (const target of [opener, fallback]) {
    if (!target?.isConnected || target.disabled || typeof target.focus !== "function") continue;
    try {
      target.focus({ preventScroll: true });
      if (target.ownerDocument?.activeElement === target) {
        event.preventDefault();
        return true;
      }
    } catch {
      // A removed or unfocusable element must not prevent trying the fallback.
    }
  }
  return false;
}
