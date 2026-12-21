from dataclasses import dataclass
import re
from typing import Literal


Mode = Literal["standard", "compare_durations", "check_threshold", "clarify"]
Operator = Literal["lt", "le", "gt", "ge"]

@dataclass(frozen=True)
class Threshold:
    operator: Operator
    value: int
    unit: str | None

@dataclass(frozen=True)
class QuestionPlan:
    mode: Mode
    subjects: tuple[str, ...] = ()
    threshold: Threshold | None = None


_UNITS = r"д(?:ень|ня|ней)|сут(?:ки|ок)|недел\w*|час\w*|минут\w*"

_TIME = re.compile(
    rf"\b(?:срок\w*|длительност\w*|хран\w*|времен\w*|{_UNITS})\b", re.IGNORECASE,
)

_DATE = re.compile(r"\b(?:дата|дату|какого числа|до какого числа)\b", re.IGNORECASE)

_COMPARATIVE = r"дольше|короче|больше|меньше"

_COMPARE = re.compile(
    rf"\b(?:{_COMPARATIVE}|сравн\w*|разниц\w*|различа\w*|отлича\w*)\b",
    re.IGNORECASE,
)
_INFIX_COMPARISON = re.compile(
    rf"\b(?:{_COMPARATIVE})\b(?=\s+(?:срок(?:а|ов)?|длительност(?:ь|и|ей)|врем(?:я|ени))\b)",
    re.IGNORECASE,
)

_THRESHOLD = re.compile(
    rf"\b(?P<negated>не\s+)?(?P<operator>больше|более|дольше|меньше|менее|короче)"
    rf"\s+(?P<value>[0-9]{{1,6}})\b(?:\s+(?P<unit>(?:(?:календарн\w*|рабоч\w*)\s+)?"
    rf"(?:{_UNITS}|месяц\w*|год\w*|лет))\b|(?=\s*[?.!]*$))",
    re.IGNORECASE,
)

_INTRO = re.compile(
    rf"^(?:(?:на\s*сколько|во\s+сколько|как\s+долго)\b|(?:что|сколько|чем|"
    rf"как(?:ой|ая|ое|ие|ова|ов|ово|овы)|ли|для|у|между|укаж\w*|срок\w*|"
    rf"хранени\w*|хранится|хранятся|хранят|хранить|длительност\w*|время|времени|разниц\w*|"
    rf"сравн\w*|различа\w*|отлича\w*|{_COMPARATIVE}|"
    rf"календарн\w*|рабоч\w*|{_UNITS})\b)[\s,:—–-]*",
    re.IGNORECASE,
)
_COMPARATIVE_TAIL = re.compile(
    r"\s+(?:(?:хранится|хранятся|хранят|длится|длятся)\s+)?"
    rf"(?:{_COMPARATIVE})$", re.IGNORECASE,
)

_PREDICATE_TAIL = re.compile(
    r"\s+(?:хранится|хранятся|хранят|длится|длятся|составляет|составляют)$",
    re.IGNORECASE,
)

_FOLLOW_UP = re.compile(
    r"(?:\s+|[,:;—–]\s*)(?:и\s+)?(?:на\s*сколько|укаж\w*\s+разницу)\b.*$",
    re.IGNORECASE,
)
_PLACEHOLDER = re.compile(
    r"(?:один|одна|одного|одной|друг\w*|перв\w*|втор\w*|эт\w*|тот|того|срок\w*)",
    re.IGNORECASE,
)
_WORDS = re.compile(r"[^\W\d_]+", re.UNICODE)
_SUBJECT_EDGES = " \t\r\n,:;—–-?.!"


def _subject(text: str) -> str:
    text = text.strip(_SUBJECT_EDGES)
    while (intro := _INTRO.match(text)) is not None:
        text = text[intro.end():]
    words = _WORDS.findall(text)
    if not words or all(_PLACEHOLDER.fullmatch(word) for word in words):
        return ""
    return text


def _key(subject: str) -> str:
    return " ".join(subject.casefold().replace("ё", "е").split())


def _pair(question: str) -> tuple[str, ...]:
    text = _FOLLOW_UP.sub("", question)
    parts = re.split(r"\s+чем\s+", text, flags=re.IGNORECASE)
    if len(parts) == 1:
        head, *rest = re.split(r"\s+[—–-]\s+|:\s*", text, maxsplit=1)
        if rest and _COMPARE.search(head):
            text = rest[0]
        elif between := re.search(r"\bмежду\s+", text, flags=re.IGNORECASE):
            text = text[between.end():]
        parts = _INFIX_COMPARISON.split(text)
        if len(parts) == 1:
            parts = re.split(r"\s+(?:или|и)\s+", text, flags=re.IGNORECASE)
    if len(parts) != 2:
        return ()
    left = _subject(_COMPARATIVE_TAIL.sub("", parts[0].strip(_SUBJECT_EDGES)))
    right = _subject(parts[1])
    if not left or not right or _key(left) == _key(right):
        return ()
    return left, right


def classify_question(question: str) -> QuestionPlan:
    question = question.strip()
    if not _TIME.search(question) or _DATE.search(question):
        return QuestionPlan("standard")

    if bound := _THRESHOLD.search(question):
        larger = bound["operator"].casefold() in {"больше", "более", "дольше"}
        if larger:
            operator: Operator = "le" if bound["negated"] else "gt"
        else:
            operator = "ge" if bound["negated"] else "lt"
        prefix = question[:bound.start()].strip(_SUBJECT_EDGES)
        target = _subject(_PREDICATE_TAIL.sub("", prefix))
        unit = _key(bound["unit"]) if bound["unit"] else None
        threshold = Threshold(operator, int(bound["value"]), unit)
        return QuestionPlan("check_threshold", (target,) if target else (), threshold)

    if not _COMPARE.search(question):
        return QuestionPlan("standard")
    if subjects := _pair(question):
        return QuestionPlan("compare_durations", subjects)
    return QuestionPlan("clarify")
