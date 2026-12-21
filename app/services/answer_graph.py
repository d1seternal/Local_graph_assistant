from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langsmith import tracing_context

from app.core.ask_timings import AskTimings, measure_stage
from app.core.deadlines import Deadline, sqlite_budget
from app.services import search
from app.services.documents import DocumentError, require_collection_access
from app.services.generation import generate_answer
from app.services.question_routing import QuestionPlan, classify_question
from app.storage.database import database
from app.services.duration_comparison import threshold_clarification

DURATION_SEARCH_TOP_K = 3


class AnswerState(TypedDict):
    question: str
    top_k: int
    plan: NotRequired[QuestionPlan]
    retrieval: NotRequired[dict]
    reply: NotRequired[dict]


@dataclass(frozen=True)
class AnswerContext:
    user: dict
    collection_id: str
    deadline: Deadline
    timings: AskTimings | None = None


def _plan_question(state: AnswerState) -> dict:
    return {"plan": classify_question(state["question"])}


def _route_after_plan(state: AnswerState) -> Literal["retrieve", "clarify"]:
    plan = state["plan"]
    return "clarify" if plan.mode == "clarify" or threshold_clarification(plan) else "retrieve"


def _retrieve(state: AnswerState, runtime: Runtime[AnswerContext]) -> dict:
    context = runtime.context
    question = state["question"]
    top_k = state["top_k"]
 
    if type(top_k) is int and 1 <= top_k < DURATION_SEARCH_TOP_K and state["plan"].mode == "compare_durations":
        top_k = DURATION_SEARCH_TOP_K
    with measure_stage(context.timings, "search"):
        retrieval = search.search_collection(
            context.user, context.collection_id, question, top_k,
            deadline=context.deadline, _lock_held=True,
        )
        if context.timings is not None:
            context.timings.matches_count = len(retrieval["matches"])
        context.deadline.check()
    return {"retrieval": retrieval}


def _route_after_search(state: AnswerState) -> Literal["check_before", "no_context"]:
    return "check_before" if state["retrieval"]["matches"] else "no_context"


def _check_context(state: AnswerState, runtime: Runtime[AnswerContext]) -> dict:
    context = runtime.context
    matches = state["retrieval"]["matches"]
    with database() as connection, sqlite_budget(connection, context.deadline):
        connection.execute("BEGIN")
        require_collection_access(connection, context.user, context.collection_id, "read")
        indexes = {(match["document_id"], match["index_id"]) for match in matches}
        for document_id, index_id in indexes:
            row = connection.execute(
                """SELECT 1 FROM documents AS d
                   JOIN document_indexes AS i ON i.document_id = d.id
                   WHERE d.id = ? AND d.collection_id = ?
                     AND d.status = 'ready' AND i.id = ?""",
                (document_id, context.collection_id, index_id),
            ).fetchone()
            if row is None:
                raise DocumentError(409, "Документы контекста изменились. Повторите вопрос.")
    return {}


def _generate(state: AnswerState, runtime: Runtime[AnswerContext]) -> dict:
    retrieval = state["retrieval"]
    context = runtime.context
    context.deadline.check()
    reply = generate_answer(
        retrieval["query"], retrieval["matches"], deadline=context.deadline,
        timings=context.timings, plan=state["plan"],
    )
    context.deadline.check()
    return {"reply": reply}


def _no_context(state: AnswerState) -> dict:
    return {"reply": {
        "answer": "В коллекции нет проиндексированных фрагментов для ответа.",
        "answer_status": "insufficient_evidence",
        "sources": [],
        "citations": [],
        "model": None,
        "finish_reason": "no_context",
        "answer_truncated": False,
    }}


def _clarify(state: AnswerState, runtime: Runtime[AnswerContext]) -> dict:
    context = runtime.context
    with database() as connection, sqlite_budget(connection, context.deadline):
        require_collection_access(connection, context.user, context.collection_id, "read")
    return {"reply": {
        "answer": (threshold_clarification(state["plan"])
                   or "Уточните два объекта, сроки которых нужно сравнить."),
        "answer_status": "insufficient_evidence",
        "sources": [],
        "citations": [],
        "model": None,
        "finish_reason": "needs_clarification",
        "answer_truncated": False,
    }}

def _build_graph():
    builder = StateGraph(AnswerState, context_schema=AnswerContext)
    builder.add_node("plan_question", _plan_question)
    builder.add_node("retrieve", _retrieve)
    builder.add_node("check_before", _check_context)
    builder.add_node("generate", _generate)
    builder.add_node("check_after", _check_context)
    builder.add_node("no_context", _no_context)
    builder.add_node("clarify", _clarify)

    builder.add_edge(START, "plan_question")
    builder.add_conditional_edges("plan_question", _route_after_plan)
    builder.add_conditional_edges("retrieve", _route_after_search)
    builder.add_edge("check_before", "generate")
    builder.add_edge("generate", "check_after")
    builder.add_edge("check_after", END)
    builder.add_edge("no_context", END)
    builder.add_edge("clarify", END)
    return builder.compile()


_ANSWER_GRAPH = _build_graph()


def run_answer_graph(question: str, top_k: int, context: AnswerContext) -> AnswerState:
    with tracing_context(enabled=False):
        return _ANSWER_GRAPH.invoke({"question": question, "top_k": top_k}, context=context)
