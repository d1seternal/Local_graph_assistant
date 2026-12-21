import json
import re
import operator

from app.services.question_routing import QuestionPlan, Threshold, classify_question

_SHORTER = re.compile(r"\b(?:короче|меньше)\b", re.IGNORECASE)
_MEASURE = re.compile(
    r"(?<![\w.,+−-])(?P<value>[0-9]{1,6})\s+"
    r"(?:(?P<kind>календарн(?:ый|ых)|рабочи[йх])\s+)?"
    r"(?P<unit>день|дня|дней|сутки|суток|неделя|недели|недель|час|часа|часов|"
    r"минута|минуту|минуты|минут)\b"
)
_QUALIFIED = re.compile(
    r"\b(?:от|до|около|примерно|не|не\s+(?:менее|более|меньше|больше)|"
    r"менее|более|минимум|максимум)\s*$|"
    r"\d+\s*(?:[-–—/]|или|либо)\s*$|\d+\s+$"
)
_NEGATION = re.compile(r"\bне\s+(?:хран\w*|занима\w*|длит\w*|составля\w*|действ\w*)\b")
_CLAUSES = re.compile(r"[;!?\n]|\.(?=\s|$)|,(?!\d)")
_FORMS = {
    "days": ("день", "дня", "дней"),
    "calendar_days": ("календарный день", "календарных дня", "календарных дней"),
    "business_days": ("рабочий день", "рабочих дня", "рабочих дней"),
    "weeks": ("неделю", "недели", "недель"),
    "hours": ("час", "часа", "часов"),
    "minutes": ("минуту", "минуты", "минут"),
}

_THRESHOLD_OPERATORS = {
    "lt": operator.lt,
    "le": operator.le,
    "gt": operator.gt,
    "ge": operator.ge,
}
_STORAGE_QUESTION = re.compile(r"\bхран\w*\b")
_STORAGE_ASSERTION = (
    r"\b(?:хранятся|хранят|хранится|хранить)(?:\s+в\s+течение)?(?:\s+ровно)?\s*[:—–-]?\s*$|"
    r"\bсрок\s+хранения\b.+(?:\bсоставля(?:ет|ют)\b|[:—–-])\s*$"
)
_STORAGE_PREFIX = re.compile(_STORAGE_ASSERTION)
_DURATION_PREFIX = re.compile(
    _STORAGE_ASSERTION + r"|\b(?:длится|длятся|занимает|занимают|составляет|составляют)"
    r"(?:\s+ровно)?\s*[:—–-]?\s*$|\b(?:срок|длительность|время)\b.+[:—–-]\s*$"
)
_UNKNOWN_MEASURE = re.compile(
    r"(?<![\w.,+−-])[0-9]{1,6}(?:\s+(?:месяц\w*|год\w*|лет))?\s*$"
)
_OPEN_ENDED = re.compile(r"^\s*(?:или\b|либо\b|и\s+(?:более|менее)\b|[+—–-])")


def is_duration_comparison(question: str) -> bool:
    return classify_question(question).mode == "compare_durations"


def fact_format(sources: list[dict]) -> dict:
    properties = {
        "object": {"type": "string"},
        "value": {"type": "integer"},
        "unit": {"type": "string", "enum": list(_FORMS)},
        "citation_id": {"type": "integer", "enum": [source["citation_id"] for source in sources]},
        "quote": {"type": "string"},
    }
    return {
        "type": "object", "required": ["facts"], "additionalProperties": False,
        "properties": {"facts": {"type": "array", "maxItems": 2, "items": {
            "type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False,
        }}},
    }


def _clean(text: str) -> str:
    return " ".join(text.casefold().replace("ё", "е").split())


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", _clean(text))


def _same_word(left: str, right: str) -> bool:
    if left == right:
        return True
    prefix = min(len(left), len(right)) - 1
    return (prefix >= 4 and abs(len(left) - len(right)) <= 2
            and left.isalpha() and right.isalpha() and left[:prefix] == right[:prefix])


def _mentions(text: str, name: str) -> bool:
    text_words = _words(text)
    name_words = _words(name)
    size = len(name_words)
    return bool(size) and any(
        all(_same_word(a, b) for a, b in zip(text_words[i:i + size], name_words))
        for i in range(len(text_words) - size + 1)
    )


def _object_in_question(question: str, name: str) -> str | None:
    if _mentions(question, name):
        return name
    words = list(re.finditer(r"[^\W_]+", name))
    if len(words) < 3:
        return None
    candidates = (name[:words[-2].end()], name[words[1].start():])
    found = [candidate for candidate in candidates if _mentions(question, candidate)]
    return found[0] if len(found) == 1 else None


def _unit(hit: re.Match) -> str | None:
    unit = hit["unit"]
    kind = hit["kind"]
    if unit.startswith(("ден", "дня", "дней")):
        if kind:
            return "calendar_days" if kind.startswith("календарн") else "business_days"
        return "days"
    if kind:
        return None
    if unit.startswith("сут"):
        return "days"
    if unit.startswith("недел"):
        return "weeks"
    return "hours" if unit.startswith("час") else "minutes"


def _facts_in_clause(clause: str) -> set[tuple[int, str | None]]:
    return {
        (int(hit["value"]), None if (_NEGATION.search(clause) or _QUALIFIED.search(clause[:hit.start()]))
         else _unit(hit))
        for hit in _MEASURE.finditer(clause)
    }


def _source_clauses(source: dict) -> list[str]:
    clauses = _CLAUSES.split(source["text"].casefold().replace("ё", "е"))
    if source.get("truncated"):
        clauses.pop() 
    return [_clean(clause) for clause in clauses if clause.strip()]


def _verified_fact(fact: dict, question: str, available: dict, subjects: tuple[str, ...]) -> tuple | None:
    if not isinstance(fact, dict) or set(fact) != {"object", "value", "unit", "citation_id", "quote"}:
        return None
    name, value, unit, citation_id, quote = (fact[k] for k in ("object", "value", "unit", "citation_id", "quote"))
    if (not isinstance(name, str) or not 0 < len(name.strip()) <= 120
            or not isinstance(quote, str) or not 0 < len(quote.strip()) <= 350
            or type(value) is not int or not 0 <= value <= 999_999
            or not isinstance(unit, str) or unit not in _FORMS or type(citation_id) is not int
            or citation_id not in available):
        return None
    proposed_name = name.strip()
    name = _object_in_question(question, proposed_name)
    if name is None and any(_mentions(proposed_name, subject) for subject in subjects):
        name = proposed_name
    quote = _clean(quote)
    if name is None or not _mentions(quote, name) or (value, unit) not in _facts_in_clause(quote):
        return None
    candidates = [
        (source, clause)
        for source in available.values()
        for clause in _source_clauses(source)
        if _mentions(clause, name) and _facts_in_clause(clause) == {(value, unit)}
    ]
    if len({source.get("document_id") for source, _ in candidates}) != 1:
        return None
    source, clause = min(candidates, key=lambda candidate: (
        quote.rstrip(".!?;") not in candidate[1], candidate[0]["citation_id"] != citation_id,
    ))
    return name, value, unit, source, clause


def _duration(value: int, unit: str) -> str:
    last = value % 10
    form = (0 if last == 1 else 1 if 2 <= last <= 4 else 2) if value % 100 not in range(11, 15) else 2
    return f"{value} {_FORMS[unit][form]}"


def _threshold_unit(threshold: Threshold | None) -> str | None:
    if threshold is None or threshold.unit is None:
        return None
    hit = _MEASURE.fullmatch(f"{threshold.value} {threshold.unit}")
    return _unit(hit) if hit else None


def threshold_clarification(plan: QuestionPlan) -> str | None:
    if plan.mode != "check_threshold":
        return None
    if len(plan.subjects) != 1:
        return "Уточните, срок какого объекта нужно проверить."
    if _threshold_unit(plan.threshold) is None:
        return "Уточните единицу порога: например, календарные дни, рабочие дни, недели или часы."
    return None


def check_threshold(
    question: str, plan: QuestionPlan, sources: list[dict],
) -> tuple[str, str, list[dict]]:
    if clarification := threshold_clarification(plan):
        return "needs_clarification", clarification, []

    target, = plan.subjects
    threshold = plan.threshold
    assert threshold is not None
    expected_unit = _threshold_unit(threshold)
    prefix_pattern = (
        _STORAGE_PREFIX if _STORAGE_QUESTION.search(_clean(question))
        else _DURATION_PREFIX
    )
    found = {}
    unclear_unit = False

    def target_duration(prefix: str) -> bool:
        return bool(prefix_pattern.search(prefix) and _mentions(prefix, target))

    for source in sources:
        for clause in _source_clauses(source):
            hits = list(_MEASURE.finditer(clause))
            if not hits:
                if (bare := _UNKNOWN_MEASURE.search(clause)) and target_duration(clause[:bare.start()]):
                    unclear_unit = True
                continue
            if len(hits) != 1:
                continue
            hit, = hits
            if not target_duration(clause[:hit.start()]) or _OPEN_ENDED.match(clause[hit.end():]):
                continue
            value, unit = next(iter(_facts_in_clause(clause)))
            if unit is not None:
                found.setdefault((value, unit), source)
            elif _unit(hit) is None:
                unclear_unit = True

    if len(found) > 1:
        return (
            "threshold_unverified",
            "В доступных фрагментах указаны разные сроки. Однозначно сравнить их с порогом нельзя.",
            [],
        )
    if unclear_unit:
        return (
            "needs_clarification",
            "В источнике неясна единица срока. Уточните, в каких единицах его сравнивать.",
            [],
        )
    if not found:
        return "threshold_unverified", "В доступных фрагментах не удалось подтвердить точный срок.", []

    ((value, unit), source), = found.items()
    
    if unit != expected_unit and (expected_unit, unit) != ("days", "calendar_days"):
        return "needs_clarification", (
            f"В документе указан срок {_duration(value, unit)}. "
            "Уточните порог в той же единице, чтобы сравнить значения."
        ), []

    yes = _THRESHOLD_OPERATORS[threshold.operator](value, threshold.value)
    return (
        "threshold_checked",
        f"{'Да' if yes else 'Нет'}. По документу срок составляет {_duration(value, unit)}.",
        [source],
    )

def calculate_comparison(
    content: str, question: str, sources: list[dict], *, subjects: tuple[str, ...] = (),
) -> tuple[str, list[dict]] | None:
    payload = json.loads(content)
    if not isinstance(payload, dict) or set(payload) != {"facts"} or not isinstance(payload["facts"], list):
        raise ValueError("Ожидался JSON со списком facts.")
    if len(payload["facts"]) != 2:
        return None
    available = {source["citation_id"]: source for source in sources}
    checked = [_verified_fact(fact, question, available, subjects) for fact in payload["facts"]]
    if any(fact is None for fact in checked):
        return None
    (name_a, a, unit, source_a, clause_a), (name_b, b, unit_b, source_b, clause_b) = checked
    if (_mentions(name_a, name_b) or _mentions(name_b, name_a) or unit != unit_b
            or _mentions(clause_a, name_b) or _mentions(clause_b, name_a)
            or not source_a.get("document_id") or source_a["document_id"] != source_b.get("document_id")):
        return None
    if subjects:
        if len(subjects) != 2:
            return None
        left, right = subjects
        forward = _mentions(clause_a, left) and _mentions(clause_b, right)
        backward = _mentions(clause_a, right) and _mentions(clause_b, left)
        if forward == backward:
            return None
    for name, value in ((name_a, a), (name_b, b)):
        if any(
            len(measures) == 1 and measures != {(value, unit)}
            for source in sources if source.get("document_id") == source_a["document_id"]
            for clause in _source_clauses(source) if _mentions(clause, name)
            if (measures := _facts_in_clause(clause))
        ):
            return None
    citations = list({s["citation_id"]: s for s in (source_a, source_b)}.values())
    if a == b:
        return f"Сроки одинаковы: {_duration(a, unit)}.", citations
    shorter = bool(_SHORTER.search(question))
    winner = name_a if (a < b if shorter else a > b) else name_b
    direction = "короче" if shorter else "дольше"
    return f"{winner[0].upper() + winner[1:]} — на {_duration(abs(a - b), unit)} {direction}.", citations
