// Guest history is deliberately local to this page. Refuse new work when
// bounded rather than evicting an older verification without consent.
export const PAGE_HISTORY_LIMITS = Object.freeze({
  conversations: 6,
  attemptsPerConversation: 6,
  attemptsTotal: 18,
});

export const attemptCount = (session) =>
  (session?.messages || []).filter((message) => message.sender === "user").length;

export function sessionAdmission(sessions, activeSessionId) {
  const active = sessions.find((session) => session.id === activeSessionId);
  if (active && attemptCount(active) >= PAGE_HISTORY_LIMITS.attemptsPerConversation) {
    return "conversation_limit";
  }
  if (!active && sessions.length >= PAGE_HISTORY_LIMITS.conversations) {
    return "session_limit";
  }
  if (sessions.reduce((count, session) => count + attemptCount(session), 0) >= PAGE_HISTORY_LIMITS.attemptsTotal) {
    return "page_limit";
  }
  return null;
}

// One session per ID, most recent first; no truncation/implicit deletion.
export function replaceSession(sessions, session) {
  return [session, ...sessions.filter((previous) => previous.id !== session.id)];
}

export function removeSession(sessions, id) {
  return sessions.filter((session) => session.id !== id);
}

// A synchronous, page-scoped single-flight gate; the owner's exact token
// must match to settle/release, and cleanup invalidates any late completion.
export function createRequestGate() {
  let current = null;
  return {
    busy: () => current !== null,
    start() {
      if (current) return null;
      current = new AbortController();
      return current;
    },
    owns(controller) { return current === controller; },
    finish(controller) {
      if (current === controller) current = null;
    },
    dispose() {
      const pending = current;
      current = null;
      pending?.abort();
    },
  };
}
