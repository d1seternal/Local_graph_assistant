import time

from app.core.config import load_config
from app.core.deadlines import Deadline
from app.services import indexing
from app.services.answer_graph import AnswerContext, run_answer_graph
from app.services.documents import DocumentError


def answer_collection(user: dict, collection_id: str, question: str, top_k: int = 1) -> dict:
    started = time.monotonic()
    deadline = Deadline.after(load_config()["limits"]["request_deadline_seconds"])
    if not indexing.INDEX_LOCK.acquire(blocking=False):
        raise DocumentError(503, "Исполнитель занят.")
    try:
        state = run_answer_graph(question, top_k, AnswerContext(user, collection_id, deadline))
        deadline.check()
        retrieval = state["retrieval"]
        return {"collection_id": collection_id, "question": retrieval["query"],
                **state["reply"], "searched_chunks": retrieval["searched_chunks"],
                "retrieval_top_k": retrieval["top_k"],
                "duration_seconds": round(time.monotonic() - started, 3)}
    finally:
        indexing.INDEX_LOCK.release()
