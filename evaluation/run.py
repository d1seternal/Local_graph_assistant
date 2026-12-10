import argparse
import csv
import getpass
import hashlib
import json
from datetime import datetime, timezone
from math import ceil, isfinite
from pathlib import Path
import re
from statistics import median
import time
import tomllib

import httpx


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
QUESTION_FIELDS = ["id", "answerable", "question", "expected", "evidence"]
CSV_DELIMITER = ","
FIELDS = QUESTION_FIELDS + [
    "http_status", "http_seconds", "service_seconds", "model", "answer_status", "answer",
    "sources", "citations", "finish_reason", "total_tokens", "error", "score", "note",
]
SUMMARY_FIELDS = {"id", "answerable", "http_status", "http_seconds", "error", "score"}


def read_questions():
    with (HERE / "questions.tsv").open(encoding="utf-8-sig", newline="") as file:
        questions = list(csv.DictReader(file, delimiter="\t"))
    if (len(questions) != 20 or len({row["id"] for row in questions}) != 20
            or sum(row["answerable"] == "да" for row in questions) != 14
            or sum(row["answerable"] == "нет" for row in questions) != 6):
        raise ValueError("Ожидались 20 уникальных вопросов: 14 с ответом и 6 без ответа.")
    return questions


def validate_evidence(questions):
    lines = (HERE / "corpus.txt").read_text(encoding="utf-8-sig").splitlines()
    for item in questions:
        evidence, _, _ = item["evidence"].partition(" | Примечание: ")
        if item["answerable"] == "нет" and not evidence.startswith("L"):
            continue
        for reference in evidence.split(" | "):
            match = re.fullmatch(r"L([1-9]\d*): (.+)", reference)
            if match is None:
                raise ValueError(f"{item['id']}: ожидается ссылка вида L2: цитата из корпуса.")
            line = int(match[1])
            if line > len(lines) or match[2] not in lines[line - 1]:
                raise ValueError(f"{item['id']}: цитата не найдена на строке {line} corpus.txt.")


def api(client, method, path, **kwargs):
    response = client.request(method, path, **kwargs)
    if not response.is_success:
        raise ValueError(f"{method} {path}: HTTP {response.status_code}; {response.text[:300]}")
    return response.json()


def prepare(client, collection_name=None):
    collections = api(client, "GET", "/collections")
    personal = [entry for entry in collections if entry["kind"] == "personal"]
    if collection_name is not None:
        personal = [entry for entry in personal if entry["name"] == collection_name]
        if not personal:
            raise ValueError("Личная коллекция с указанным названием не найдена.")
    if len(personal) != 1:
        raise ValueError("Выберите одну личную коллекцию с помощью --collection \"Название\".")
    base = f"/collections/{personal[0]['id']}"
    corpus = HERE / "corpus.txt"
    content = corpus.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    documents = api(client, "GET", f"{base}/documents?limit=2")
    if len(documents) > 1 or (documents and (
        documents[0]["original_name"], documents[0]["size_bytes"], documents[0]["sha256"]
    ) != (corpus.name, len(content), digest)):
        raise ValueError("Используйте отдельную личную коллекцию только для evaluation/corpus.txt.")

    uploaded = api(client, "POST", f"{base}/documents",
                   files={"file": (corpus.name, content, "text/plain")})
    if documents and uploaded["id"] != documents[0]["id"]:
        raise ValueError("Содержимое корпуса изменилось; создайте новую тестовую коллекцию.")
    doc = f"{base}/documents/{uploaded['id']}"
    if api(client, "GET", f"{doc}/index")["status"] != "ready":
        api(client, "POST", f"{doc}/index")
    index = api(client, "GET", f"{doc}/index")["index"]
    if index is None:
        raise ValueError("Индекс контрольного документа не готов.")
    return base, index, digest


def csv_text(value):
    text = str(value or "")
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text


def measure(client, base, item, top_k):
    started = time.perf_counter()
    status, body, error = "", {}, ""
    try:
        response = client.post(f"{base}/ask", json={"question": item["question"], "top_k": top_k})
        seconds = time.perf_counter() - started
        status = response.status_code
        try:
            body = response.json()
        except ValueError:
            error = f"Не JSON: {response.text[:300]}"
        if not isinstance(body, dict):
            body, error = {}, "Ответ API не является объектом JSON."
        if status != 200 and not error:
            error = body.get("detail", f"HTTP {status}")
        if status == 200 and not isinstance(body.get("answer"), str):
            error = error or "В ответе API нет текста ответа."
    except httpx.RequestError as exc:
        seconds = time.perf_counter() - started
        error = str(exc) or type(exc).__name__
    sources = body.get("sources") or []
    return {
        **item, "http_status": status, "http_seconds": f"{seconds:.6f}",
        "service_seconds": body.get("duration_seconds", ""), "model": body.get("model", ""),
        "answer_status": body.get("answer_status", ""),
        "answer": csv_text(body.get("answer")),
        "sources": json.dumps(sources, ensure_ascii=False, separators=(",", ":")),
        "citations": json.dumps(body.get("citations") or [], ensure_ascii=False, separators=(",", ":")),
        "finish_reason": body.get("finish_reason", ""),
        "total_tokens": (body.get("usage") or {}).get("total_tokens", ""),
        "error": csv_text(error), "score": "", "note": "",
    }


def run(args):
    questions = read_questions()
    validate_evidence(questions)
    config = tomllib.loads((ROOT / "config" / "app.toml").read_text(encoding="utf-8"))
    prompt = ROOT / config["generation"]["system_prompt_path"]
    prompt_sha256 = hashlib.sha256(prompt.read_bytes()).hexdigest()
    output = args.out
    meta = output.with_suffix(".json")
    if output.suffix != ".csv" or output.exists() or meta.exists():
        raise ValueError("Укажите новое имя CSV; старый результат не перезаписывается.")
    output.parent.mkdir(parents=True, exist_ok=True)
    timeout = config["limits"]["request_deadline_seconds"] + 30
    
    with httpx.Client(base_url=f"http://127.0.0.1:{config['server']['port']}",
                      timeout=timeout, trust_env=False) as client:
        session = api(client, "POST", "/auth/login", json={
            "username": args.user, "password": getpass.getpass("Пароль тестового аккаунта: "),
        })
        client.headers["Authorization"] = f"Bearer {session['access_token']}"
        try:
            base, index, digest = prepare(client, args.collection)
            warmup = api(client, "POST", f"{base}/ask",
                         json={"question": "Как называется проект?", "top_k": args.top_k})
            if not warmup.get("model") or not warmup.get("sources"):
                raise ValueError("Прогрев не вернул модель и источники; проверьте индекс.")
            with meta.open("x", encoding="utf-8") as file:
                json.dump({
                    "started_utc": datetime.now(timezone.utc).isoformat(),
                    "corpus_sha256": digest, "prompt_sha256": prompt_sha256,
                    "model": warmup["model"], "top_k": args.top_k,
                    "index": index, "generation": config["generation"],
                    "context": config["context"], "indexing": config["indexing"],
                    "request_deadline_seconds": config["limits"]["request_deadline_seconds"],
                }, file, ensure_ascii=False, indent=2)
            with output.open("x", encoding="utf-8-sig", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=FIELDS, delimiter=CSV_DELIMITER)
                writer.writeheader()
                for item in questions:
                    row = measure(client, base, item, args.top_k)
                    writer.writerow(row)
                    file.flush()
                    print(f'{item["id"]}: HTTP {row["http_status"] or "—"}, {row["http_seconds"]} с')
        finally:
            try:
                client.post("/auth/logout")
            except httpx.RequestError:
                pass
    print(f"Результаты: {output}; условия: {meta}")


def read_results(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        header = file.readline()
        if header.strip().lower() in {"sep=;", "sep=,"}:
            start = file.tell()
            header = file.readline()
        else:
            start = 0
        for delimiter in (CSV_DELIMITER, ";", "\t"):
            names = next(csv.reader([header], delimiter=delimiter), [])
            names = [name.strip() for name in names]
            if SUMMARY_FIELDS <= set(names) and len(set(names)) == len(names):
                file.seek(start)
                reader = csv.DictReader(file, delimiter=delimiter, strict=True)
                reader.fieldnames = [name.strip() for name in reader.fieldnames]
                rows = list(reader)
                break
        else:
            raise ValueError("Не распознан заголовок CSV: нужны id, answerable, http_status, "
                             "http_seconds, error и score. Сохраните таблицу как CSV UTF-8.")
    questions = {row["id"]: row["answerable"] for row in read_questions()}
    seen = set()
    for row in rows:
        if None in row or any(value is None for value in row.values()):
            raise ValueError("Строка CSV содержит другое число полей, чем заголовок.")
        for key in SUMMARY_FIELDS:
            row[key] = row[key].strip()
        qid = row["id"]
        if qid not in questions or qid in seen:
            raise ValueError(f"Неизвестный или повторный идентификатор вопроса: {qid!r}.")
        if row["answerable"] != questions[qid]:
            raise ValueError(f"{qid}: значение answerable не соответствует questions.tsv.")
        if row["score"] not in {"", "0", "1"}:
            raise ValueError(f"{qid}: score должен быть 0, 1 или пустым.")
        seen.add(qid)
    return rows


def summarize(path, inspect=None):
    rows = read_results(path)
    good = [r for r in rows if r["http_status"] == "200" and not r["error"]]
    print(f"Записано: {len(rows)}/20; ответов: {len(good)}; технических ошибок: {len(rows) - len(good)}")
    for label, key, total in (
        ("Верные и подтверждённые ответы", "да", 14),
        ("Корректные отказы", "нет", 6),
    ):
        group = [r for r in good if r["answerable"] == key]
        graded = [r for r in group if r["score"] in ("0", "1")]
        correct = sum(r["score"] == "1" for r in graded)
        progress = f"; оценено {len(graded)}/{total}"
        if len(graded) != total:
            progress += " (предварительно)"
        print(f"{label}: {correct}/{total}{progress}")
    if good:
        times = sorted(float(r["http_seconds"].replace(",", ".")) for r in good)
        if any(not isfinite(value) or value < 0 for value in times):
            raise ValueError("В CSV есть некорректное время ответа.")
        print(f"HTTP-время успешных ответов: медиана {median(times):.3f} с; "
              f"p95 {times[ceil(0.95 * len(times)) - 1]:.3f} с; n={len(times)}")
    if inspect:
        item = next((row for row in rows if row["id"] == inspect), None)
        if item is None:
            raise ValueError(f"В CSV нет {inspect}.")
        print(f"\n{inspect}: {item.get('question', '')}\nОтвет: {item.get('answer', '')}")
        if item["error"]:
            print(f"Ошибка: {item['error']}")
        for field in ("sources", "citations"):
            print(f"{field}:")
            for fragment in json.loads(item.get(field) or "[]"):
                source = fragment.get("source", {})
                print(f"  [{fragment['citation_id']}] строка {source.get('line_start', '?')}: "
                      f"{fragment['text']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", default="qa_eval", help="тестовый аккаунт с отдельной личной коллекцией")
    parser.add_argument("--collection", help="точное название личной коллекции для прогона")
    parser.add_argument("--top-k", type=int, choices=range(1, 11), default=3)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="путь к новому CSV")
    action.add_argument("--summary", type=Path, help="подвести итоги по CSV")
    action.add_argument("--check-evidence", action="store_true", help="сверить эталоны с корпусом без API")
    parser.add_argument("--inspect", help="показать ответ и источники вопроса вместе с --summary")
    args = parser.parse_args()
    try:
        if args.inspect and args.summary is None:
            parser.error("--inspect требует --summary ФАЙЛ.csv.")
        if args.summary is not None:
            summarize(args.summary, args.inspect)
        elif args.check_evidence:
            questions = read_questions()
            validate_evidence(questions)
            print(f"Эталоны сверены с corpus.txt: {len(questions)} вопросов.")
        else:
            run(args)
    except (OSError, ValueError, csv.Error, httpx.HTTPError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
