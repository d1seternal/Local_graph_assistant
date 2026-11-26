import argparse
import csv
import getpass
import hashlib
import json
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
from statistics import median
import time
import tomllib

import httpx


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
QUESTION_FIELDS = ["id", "answerable", "question", "expected", "evidence"]
FIELDS = QUESTION_FIELDS + [
    "http_status", "http_seconds", "service_seconds", "model",
    "answer_status", "answer", "sources", "citations", "finish_reason",
    "total_tokens", "error", "score", "note",
]

def api(client, method, path, **kwargs):
    response = client.request(method, path, **kwargs)
    if not response.is_success:
        raise ValueError(f"{method} {path}: HTTP {response.status_code}; {response.text[:300]}")
    return response.json()


def prepare(client):
    collections = api(client, "GET", "/collections")
    personal = [entry for entry in collections if entry["kind"] == "personal"]
    if len(personal) != 1:
        raise ValueError("Нужна ровно одна личная коллекция тестового аккаунта.")
    base = f"/collections/{personal[0]['id']}"
    corpus = HERE / "corpus.txt"
    content = corpus.read_bytes()
    documents = api(client, "GET", f"{base}/documents?limit=2")
    if len(documents) > 1 or (documents and (
        documents[0]["original_name"], documents[0]["size_bytes"]
    ) != (corpus.name, len(content))):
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
    return base, index, hashlib.sha256(content).hexdigest()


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
        "answer": csv_text(body.get("answer")),
        "answer_status": body.get("answer_status", ""),
        "citations": json.dumps(
            body.get("citations") or [], ensure_ascii=False, separators=(",", ":")
        ),
        "finish_reason": body.get("finish_reason", ""),
        "sources": json.dumps(sources, ensure_ascii=False, separators=(",", ":")),
        "total_tokens": (body.get("usage") or {}).get("total_tokens", ""),
        "error": csv_text(error), "score": "", "note": "",
    }


def run(args):
    with (HERE / "questions.tsv").open(encoding="utf-8", newline="") as file:
        questions = list(csv.DictReader(file, delimiter="\t"))
    if len(questions) != 20 or len({row["id"] for row in questions}) != 20:
        raise ValueError("Ожидались 20 вопросов с уникальными ID.")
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
            base, index, digest = prepare(client)
            warmup = api(client, "POST", f"{base}/ask",
                         json={"question": "Как называется проект?", "top_k": args.top_k})
            if not warmup.get("model") or not warmup.get("sources"):
                raise ValueError("Прогрев не вернул модель и источники; проверьте индекс.")
            with meta.open("x", encoding="utf-8") as file:
                json.dump({
                    "started_utc": datetime.now(timezone.utc).isoformat(),
                    "corpus_sha256": digest, "prompt_sha256": prompt_sha256, "model": warmup["model"], "top_k": args.top_k,
                    "index": index, "generation": config["generation"],
                    "context": config["context"], "indexing": config["indexing"],
                    "request_deadline_seconds": config["limits"]["request_deadline_seconds"],
                }, file, ensure_ascii=False, indent=2)
            with output.open("x", encoding="utf-8-sig", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=FIELDS)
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


def summarize(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file, delimiter=";"))
    good = [r for r in rows if r["http_status"] == "200" and not r["error"]]
    print(f"Записано: {len(rows)}/20; ответов: {len(good)}; технических ошибок: {len(rows) - len(good)}")
    for label, key in (("Вопросы с ответом", "да"), ("Вопросы без ответа", "нет")):
        group = [r for r in good if r["answerable"] == key]
        graded = [r for r in group if r["score"] in ("0", "1")]
        correct = sum(r["score"] == "1" for r in graded)
        print(f"{label}: {correct}/{len(graded)} верных по оценённым; "
              f"не оценено: {len(group) - len(graded)}")
    if good:
        times = sorted(float(r["http_seconds"]) for r in good)
        print(f"HTTP-время успешных ответов: медиана {median(times):.3f} с; "
              f"p95 {times[ceil(0.95 * len(times)) - 1]:.3f} с; n={len(times)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", default="qa_eval", help="тестовый аккаунт с отдельной личной коллекцией")
    parser.add_argument("--top-k", type=int, choices=range(1, 11), default=3)
    parser.add_argument("--out", type=Path, help="путь к новому CSV")
    parser.add_argument("--summary", type=Path, help="подвести итоги по заполненному CSV")
    args = parser.parse_args()
    try:
        if args.summary is not None:
            summarize(args.summary)
        elif args.out is not None:
            run(args)
        else:
            parser.error("Укажите --out ФАЙЛ.csv для прогона или --summary ФАЙЛ.csv для отчёта.")
    except (OSError, ValueError, httpx.HTTPError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
