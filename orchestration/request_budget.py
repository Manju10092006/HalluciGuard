"""Bound product verification admission before FastAPI reads/parses JSON."""
from __future__ import annotations

import asyncio
from threading import Lock

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

# The current request schema permits roughly 670,000 Unicode code points
# (query + supplied draft + 30 turns). Even JSON astral surrogate escapes
# at 12 ASCII bytes per point fit within this 8 MiB complete-body ceiling.
MAX_VERIFY_BODY_BYTES = 8 * 1024 * 1024
VERIFY_BODY_TIMEOUT_SECONDS = 30
MAX_VERIFY_INFLIGHT = 4


class _AdmissionError(Exception):
    def __init__(self, status: int, detail: str):
        self.status = status
        self.detail = detail


class VerificationRequestBudget:
    """Per-process active ASGI verification-request and body admission.

    This is not per-user rate limiting or a measured throughput guarantee.
    The slot is held until the awaited ASGI request returns. Cancellation of
    a request coroutine does not prove provider threads/remote work stopped.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        max_body_bytes: int = MAX_VERIFY_BODY_BYTES,
        body_timeout_seconds: float = VERIFY_BODY_TIMEOUT_SECONDS,
        max_inflight: int = MAX_VERIFY_INFLIGHT,
    ):
        self.app = app
        if max_body_bytes < 1 or body_timeout_seconds <= 0 or max_inflight < 1:
            raise ValueError("Invalid verification admission limits")
        self.max_body_bytes = max_body_bytes
        self.body_timeout_seconds = body_timeout_seconds
        self.max_inflight = max_inflight
        self._active = 0
        self._lock = Lock()

    def _acquire(self) -> bool:
        with self._lock:
            if self._active >= self.max_inflight:
                return False
            self._active += 1
            return True

    def _release(self) -> None:
        with self._lock:
            self._active -= 1

    def _declared_length(self, scope: Scope) -> int | None:
        headers = [value for key, value in scope["headers"] if key.lower() == b"content-length"]
        if not headers:
            return None
        if len(headers) != 1 or not headers[0].isdigit():
            raise _AdmissionError(400, "Invalid verification request length")
        digits = headers[0].lstrip(b"0") or b"0"
        limit = str(self.max_body_bytes).encode("ascii")
        if len(digits) > len(limit) or (len(digits) == len(limit) and digits > limit):
            raise _AdmissionError(413, "Verification request is too large")
        return int(digits)

    async def _read_body(self, receive: Receive, declared: int | None) -> bytes | None:
        body = bytearray()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.body_timeout_seconds
        async with asyncio.timeout_at(deadline):
            while True:
                # Bound even a server that repeatedly returns immediately
                # available (including empty) chunks without yielding.
                if loop.time() >= deadline:
                    raise TimeoutError
                message = await receive()
                if message["type"] == "http.disconnect":
                    return None
                if message["type"] != "http.request":
                    raise _AdmissionError(400, "Invalid verification request body")
                part = message.get("body", b"")
                if len(part) > self.max_body_bytes - len(body):
                    raise _AdmissionError(413, "Verification request is too large")
                body.extend(part)
                if declared is not None and len(body) > declared:
                    raise _AdmissionError(400, "Invalid verification request length")
                if not message.get("more_body", False):
                    break
        if declared is not None and len(body) != declared:
            raise _AdmissionError(400, "Invalid verification request length")
        return bytes(body)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = scope.get("path", "")
        root_path = scope.get("root_path", "")
        if root_path and path.startswith(root_path + "/"):
            path = path[len(root_path):]
        if (
            scope["type"] != "http" or scope.get("method") != "POST"
            or path not in {"/verify", "/api/v1/verify"}
        ):
            await self.app(scope, receive, send)
            return

        # Reject an oversized declaration without reading any request bytes.
        try:
            declared = self._declared_length(scope)
        except _AdmissionError as exc:
            await JSONResponse({"detail": exc.detail}, status_code=exc.status)(scope, receive, send)
            return
        if not self._acquire():
            await JSONResponse(
                {"detail": "Verification service is busy; retry later"},
                status_code=503, headers={"Retry-After": "1"},
            )(scope, receive, send)
            return

        try:
            try:
                body = await self._read_body(receive, declared)
            except _AdmissionError as exc:
                await JSONResponse({"detail": exc.detail}, status_code=exc.status)(scope, receive, send)
                return
            except TimeoutError:
                await JSONResponse(
                    {"detail": "Verification request upload timed out"}, status_code=408,
                )(scope, receive, send)
                return
            if body is None:
                return  # disconnected before request completed

            # Replay exactly one complete, bounded ASGI body to FastAPI. Later
            # disconnect checks still use the real receive channel.
            sent = False

            async def replay():
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": body, "more_body": False}
                return await receive()

            await self.app(scope, replay, send)
        finally:
            self._release()
