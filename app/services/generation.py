import json
import re
import socket
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.request import Request, ProxyHandler, HTTPRedirectHandler, build_opener
from app.core.ask_timings import AskTimings, measure_stage
from app.core.config import PROJECT_ROOT, load_config
from app.core.deadlines import Deadline
from app.services.duration_comparison import calculate_comparison, check_threshold, fact_format
from app.services.question_routing import QuestionPlan, classify_question
from app.services.process_worker import ProcessWorker

from app.services.documents import DocumentError

config = load_config()
generation_config = config["generation"]
context_config = config["context"]

OLLAMA_URL = generation_config["url"]
MODEL = generation_config["model"]
NUM_CTX = generation_config["num_ctx"]
NUM_PREDICT = generation_config["num_predict"]
TIMEOUT_SECONDS = generation_config["socket_timeout_seconds"]
MAX_RESPONSE_BYTES = generation_config["max_response_bytes"]

MAX_PROMPT_BYTES = context_config["max_prompt_bytes"]
MIN_EXCERPT_BYTES = context_config["min_excerpt_bytes"]
NO_ANSWER = "В документе нет ответа на этот вопрос."
_INLINE_CITATION = re.compile(r"\[\s*[0-9]+(?:\s*,\s*[0-9]+)*\s*\]")

SYSTEM_MESSAGE = (
    PROJECT_ROOT / generation_config["system_prompt_path"]
).read_text(encoding="utf-8").strip()
DURATION_FACTS_MESSAGE = (PROJECT_ROOT / "config/prompts/duration-facts.txt").read_text(encoding="utf-8").strip()


def _fit_utf8(text: str, maximum: int) -> str:
    return text.encode("utf-8")[:maximum].decode("utf-8", errors="ignore")


def _build_messages(
    question: str, matches: list[dict], *, system_message: str | None = None, balanced: bool = False,
) -> tuple[list[dict], list[dict]]:
    system_message = SYSTEM_MESSAGE if system_message is None else system_message
    header = f"Вопрос:\n{question}\n\nФрагменты документа:\n"
    remaining = MAX_PROMPT_BYTES - len((system_message + header).encode("utf-8"))
    if remaining < MIN_EXCERPT_BYTES + 20:
        raise DocumentError(400, "Вопрос слишком длинный для текущего бюджета контекста.")
    parts = []
    sources = []
    if balanced:
        matches = [m for m in matches if m["text"].strip()]
        label_budget = len("\n[10]\n".encode("utf-8"))
        matches = matches[:remaining // (MIN_EXCERPT_BYTES + label_budget)]
    for position, match in enumerate(matches):
        label = f"\n[{len(sources) + 1}]\n"
        available = remaining - len(label.encode("utf-8"))
        if balanced:
            slots = len(matches) - position
            available = min(available, (remaining - slots * label_budget) // slots)
        if available < MIN_EXCERPT_BYTES:
            break
        excerpt = _fit_utf8(match["text"], available)
        if not excerpt.strip():
            continue
        parts.append(label + excerpt)
        remaining -= len((label + excerpt).encode("utf-8"))
        sources.append({**match, "citation_id": len(sources) + 1,
                        "text": excerpt, "truncated": excerpt != match["text"]})
    if not sources:
        raise DocumentError(409, "Не найдено текстового контекста для генерации.")
    messages = [{"role": "system", "content": system_message},
                {"role": "user", "content": header + "".join(parts)}]
    return messages, sources


def _answer_format(sources: list[dict]) -> dict:
    return {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["answered", "insufficient_evidence"]},
            "answer": {"type": "string"},
            "citation_ids": {
                "type": "array",
                "items": {"type": "integer", "enum": [source["citation_id"] for source in sources]},
            },
        },
        "required": ["status", "answer", "citation_ids"],
        "additionalProperties": False,
    }


def _parse_answer(content: str, sources: list[dict]) -> tuple[str, str, list[dict]]:
    try:
        result = json.loads(content)
    except ValueError:
        raise DocumentError(502, "Модель не вернула JSON ответа.") from None
    if not isinstance(result, dict) or set(result) != {"status", "answer", "citation_ids"}:
        raise DocumentError(502, "Модель вернула ответ неверного формата.")
    status = result["status"]
    answer = result["answer"]
    ids = result["citation_ids"]
    if not isinstance(answer, str) or not isinstance(ids, list):
        raise DocumentError(502, "Некорректный текст или список ссылок в ответе модели.")
    if status == "insufficient_evidence":
        return status, NO_ANSWER, []
    if status != "answered":
        raise DocumentError(502, "Модель вернула неизвестный статус ответа.")

    available = {source["citation_id"]: source for source in sources}
    if not ids or any(type(citation_id) is not int or citation_id not in available for citation_id in ids):
        raise DocumentError(502, "Модель не указала допустимые ссылки на фрагменты.")
    answer = _INLINE_CITATION.sub("", answer)
    answer = re.sub(r"[ \t]+([.,;:!?])", r"\1", answer).strip()
    if not any(character.isalnum() for character in answer):
        raise DocumentError(502, "Модель вернула ссылки без текста ответа.")
    return status, answer, [available[citation_id] for citation_id in dict.fromkeys(ids)]


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _post_ollama_direct(payload: dict, options: dict, deadline) -> dict:
    request = Request(options["url"], data=json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json"}, method="POST")
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    try:
        with opener.open(request, timeout=min(options["socket_timeout"], deadline.remaining())) as response:
            raw = response.read(options["max_response_bytes"] + 1)
            deadline.check()
    except HTTPError as error:
        code = error.code
        error.close()
        if code == 404:
            raise DocumentError(503, f"Ollama не нашла локальную модель {payload["model"]}.") from None
        if code in (429, 503):
            raise DocumentError(503, "Ollama занята. Повторите позже.") from None
        raise DocumentError(502, "Ollama вернула ошибку HTTP.") from None
    except (TimeoutError, socket.timeout):
        raise DocumentError(504, "Истекло время ожидания Ollama.") from None
    except URLError as error:
        if isinstance(error.reason, (TimeoutError, socket.timeout)):
            raise DocumentError(504, "Истекло время ожидания Ollama.") from None
        raise DocumentError(503, "Локальный сервис Ollama недоступен.") from None
    except OSError:
        raise DocumentError(503, "Ошибка соединения с локальным Ollama.") from None
    except HTTPException:
        raise DocumentError(502, "Соединение Ollama завершилось с ошибкой HTTP-протокола.") from None
    if len(raw) > options["max_response_bytes"]:
        raise DocumentError(502, "Ответ Ollama превышает допустимый размер.")
    try:
        result = json.loads(raw)
    except (ValueError, UnicodeError):
        raise DocumentError(502, "Ollama вернула некорректный JSON.") from None
    if not isinstance(result, dict):
        raise DocumentError(502, "Некорректный формат ответа Ollama.")
    return result


def _http_job(payload, options, expires_at):
    return _post_ollama_direct(payload, options, Deadline(expires_at))


HTTP_WORKER = ProcessWorker(_http_job)
_OLLAMA_UNCERTAIN = False


def generation_state() -> dict:
    return {"server_state": "unconfirmed_after_timeout" if _OLLAMA_UNCERTAIN else "available_for_request",
            "client": HTTP_WORKER.state()}


def acknowledge_ollama_stopped(*, confirmed_stopped: bool = False) -> None:
    if not confirmed_stopped:
        raise ValueError("Сначала подтвердите завершение генерации на сервере Ollama.")
    global _OLLAMA_UNCERTAIN
    _OLLAMA_UNCERTAIN = False


def _post_ollama(payload: dict, *, deadline=None) -> dict:
    global _OLLAMA_UNCERTAIN
    if _OLLAMA_UNCERTAIN:
        raise DocumentError(503, "Состояние Ollama после тайм-аута не подтверждено. Проверьте сервер перед повтором.")
    deadline = deadline or Deadline.after(config["limits"]["request_deadline_seconds"])
    options = {"url": OLLAMA_URL, "socket_timeout": TIMEOUT_SECONDS,
               "max_response_bytes": MAX_RESPONSE_BYTES}
    try:
        return HTTP_WORKER.call((payload, options, deadline.expires_at), deadline)
    except DocumentError as error:
        if error.status_code == 504 and HTTP_WORKER.last_dispatched:
            _OLLAMA_UNCERTAIN = True
            HTTP_WORKER.close()
        raise


def generate_answer(
    question: str, matches: list[dict], *, deadline=None, timings: AskTimings | None = None,
    plan: QuestionPlan | None = None,
) -> dict:
    deadline = deadline or Deadline.after(config["limits"]["request_deadline_seconds"])
    deadline.check()
    plan = plan if plan is not None else classify_question(question)
    if plan.mode == "clarify":
        raise ValueError("Для уточняющего маршрута генерация не предусмотрена.")
    duration_comparison = plan.mode == "compare_durations"
    with measure_stage(timings, "context"):
        messages, sources = _build_messages(
            question, matches,
            system_message=DURATION_FACTS_MESSAGE if duration_comparison else None,
            balanced=duration_comparison,
        )
        if timings is not None:
            timings.sources_count = len(sources)
            timings.truncated_sources_count = sum(bool(source.get("truncated")) for source in sources)
        deadline.check()
        if plan.mode == "check_threshold":
            reason, answer, citations = check_threshold(question, plan, sources)
            deadline.check()
            return {
                "answer": answer,
                "answer_status": "answered" if reason == "threshold_checked" else "insufficient_evidence",
                "answer_method": "threshold_check",
                "model": None,
                "sources": sources,
                "citations": citations,
                "finish_reason": reason,
                "answer_truncated": False,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }
    payload = {
        "model": MODEL, "messages": messages,
        "format": fact_format(sources) if duration_comparison else _answer_format(sources),
        "stream": generation_config["stream"], "keep_alive": generation_config["keep_alive"],
        "options": {"num_ctx": NUM_CTX, "num_predict": NUM_PREDICT,
                    "temperature": generation_config["temperature"]},
    }
    with measure_stage(timings, "ollama"):
        result = _post_ollama(payload, deadline=deadline)
        deadline.check()
    message = result.get("message")
    if result.get("done") is not True or not isinstance(message, dict):
        raise DocumentError(502, "Ollama не завершила формирование ответа.")
    content = message.get("content")
    if not isinstance(content, str) or not content.strip() or message.get("tool_calls"):
        raise DocumentError(502, "Ollama не вернула допустимый текстовый ответ.")
    if duration_comparison:
        if result.get("done_reason") == "length":
            raise DocumentError(502, "Модель не завершила извлечение сроков.")
        try:
            calculated = calculate_comparison(content, question, sources, subjects=plan.subjects)
        except ValueError:
            raise DocumentError(502, "Модель вернула неверный формат извлечения сроков.") from None
        if calculated is None:
            status = "insufficient_evidence"
            answer = "В переданных фрагментах не удалось подтвердить два сопоставимых срока."
            citations = []
        else:
            status = "answered"
            answer, citations = calculated
    else:
        status, answer, citations = _parse_answer(content, sources)
    deadline.check()
    prompt_tokens = result.get("prompt_eval_count")
    completion_tokens = result.get("eval_count")
    total_tokens = (prompt_tokens + completion_tokens
                    if type(prompt_tokens) is int and type(completion_tokens) is int else None)
    return {"answer": answer, "answer_status": status, "model": MODEL,
            **({"answer_method": "duration_comparison"} if duration_comparison else {}),
            "sources": sources, "citations": citations,
            "finish_reason": result.get("done_reason", "unknown"),
            "answer_truncated": result.get("done_reason") == "length",
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                      "total_tokens": total_tokens}}
