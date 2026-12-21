import json
import logging
import re
import time
from datetime import UTC, datetime
from threading import Lock
from uuid import uuid4

from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders, State
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.ask_timings import AskTimings
from app.core.config import PROJECT_ROOT


JOURNAL_PATH = PROJECT_ROOT / "data" / "logs" / "requests.jsonl"
ASK_ROUTE = "POST /collections/{collection_id}/ask"
_ASK_PATH = re.compile(r"/collections/[^/]+/ask")
_WRITE_LOCK = Lock()
_LOGGER = logging.getLogger(__name__)
_HTTP_OUTCOMES = {
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    422: "invalid_request",
    500: "internal_error",
    502: "upstream_error",
    503: "service_unavailable",
    504: "timeout",
}

def remember_ask_result(state: State, result: dict) -> None:
    metadata = {}
    status = result.get("answer_status")
    if status in ("answered", "insufficient_evidence"):
        metadata["answer_status"] = status

    reason = result.get("finish_reason")
    if reason in (
        "no_context", "needs_clarification", "stop", "length", "unknown",
        "threshold_checked", "threshold_unverified",
    ):
        metadata["finish_reason"] = reason

    metadata["route_mode"] = (
        reason if reason in ("no_context", "needs_clarification")
        else "duration_comparison" if result.get("answer_method") == "duration_comparison"
        else "threshold_check" if result.get("answer_method") == "threshold_check"
        else "standard"
    )

    route = result.get("question_route")
    if route in ("standard", "compare_durations", "check_threshold", "clarify"):
        metadata["question_route"] = route
    top_k = result.get("retrieval_top_k")
    if type(top_k) is int:
        metadata["retrieval_top_k"] = top_k
    for key in ("sources", "citations"):
        items = result.get(key)
        if isinstance(items, list):
            metadata[f"{key}_count"] = len(items)
    state.ask_journal = metadata


def _append_event(event: dict) -> None:
    line = json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n"
    try:
        with _WRITE_LOCK:
            JOURNAL_PATH.parent.mkdir(parents=True, exist_ok=True)
            with JOURNAL_PATH.open("a", encoding="utf-8") as file:
                file.write(line)
    except OSError as error:
        _LOGGER.warning("Не удалось записать локальный журнал /ask (%s).", type(error).__name__)


class AskJournalMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (scope["type"] != "http" or scope["method"] != "POST"
                or not _ASK_PATH.fullmatch(scope["path"])):
            await self.app(scope, receive, send)
            return

        request_id = uuid4().hex
        state = scope.setdefault("state", {})
        state["request_id"] = request_id
        timings = AskTimings()
        state["ask_timings"] = timings
        started = time.perf_counter()
        status_code: int | None = None
        unexpected_error = False

        async def send_with_id(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                MutableHeaders(scope=message)["X-Request-ID"] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        except Exception:
            unexpected_error = True
            if status_code is None:
                response = PlainTextResponse("Internal Server Error", status_code=500)
                await response(scope, receive, send_with_id)
            raise
        finally:
            if status_code is not None:
                metadata = state.get("ask_journal", {})
                if unexpected_error:
                    outcome = "internal_error"
                elif status_code >= 400:
                    outcome = _HTTP_OUTCOMES.get(status_code, "http_error")
                else:
                    outcome = metadata.get("answer_status", "ok")
                event = {
                    "schema_version": 1,
                    "event": "request_finished",
                    "timestamp_utc": datetime.now(UTC).isoformat(),
                    "request_id": request_id,
                    "route": ASK_ROUTE,
                    "http_status": status_code,
                    "outcome": outcome,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                    **timings.log_fields(),
                    **metadata,
                }
                await run_in_threadpool(_append_event, event)
