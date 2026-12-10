import time

from app.core.ask_timings import AskTimings
from app.core.config import load_config
from app.core.deadlines import Deadline
from app.services import indexing
from app.services.answer_graph import AnswerContext, run_answer_graph
from app.services.documents import DocumentError


def answer_collection(
    user: dict, collection_id: str, question: str, top_k: int = 1, *,
    timings: AskTimings | None = None,
) -> dict:
    started = time.monotonic()
    deadline = Deadline.after(load_config()["limits"]["request_deadline_seconds"])
    if not indexing.INDEX_LOCK.acquire(blocking=False):
        raise DocumentError(503, "Исполнитель занят.")
    try:
        context = AnswerContext(user, collection_id, deadline, timings=timings)
        state = run_answer_graph(question, top_k, context)
        deadline.check()
        retrieval = state.get("retrieval", {})
        return {"collection_id": collection_id, "question": retrieval.get("query", question.strip()),
                **state["reply"], "question_route": state["plan"].mode,
                "searched_chunks": retrieval.get("searched_chunks", 0),
                "retrieval_top_k": retrieval.get("top_k", 0),
                "duration_seconds": round(time.monotonic() - started, 3)}
    finally:
        indexing.INDEX_LOCK.release()
