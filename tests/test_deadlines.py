from functools import partial
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event, Lock, Thread
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.api.auth import current_user
from app.core import request_journal
from app.core.config import PROJECT_ROOT, load_config
from app.core.deadlines import Deadline
from app.main import app
from app.services import answer_graph, generation, indexing, parsing, search
from app.services.documents import DocumentError
from app.services.process_worker import ProcessWorker
from app.storage.database import database, SCHEMA_PATH
from tests.worker_support import fake_embedding_job, hanging_parser


class OllamaStub(BaseHTTPRequestHandler):
    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.last_payload = payload
        self.server.last_path = self.path
        if "MISSING_MODEL" in json.dumps(payload):
            self.send_error(404)
            return
        if "SLOW_HTTP" in json.dumps(payload):
            self.server.slow_started.set()
            self.server.slow_release.wait(timeout=5)
            self.server.slow_finished.set()
        question = payload["messages"][-1]["content"] if payload["messages"] else ""
        result = {"status": "answered", "answer": "30 дней. [1]", "citation_ids": [1, 1]}
        if "Где физически" in question:
            result = {"status": "insufficient_evidence", "answer": "30 дней [1]", "citation_ids": [1]}
        elif "BAD_CITATION" in question:
            result["citation_ids"] = [99]
        elif "CITATION_ONLY" in question:
            result["answer"] = "[1]"
        if payload.get("format", {}).get("required") == ["facts"]:
            result = {"facts": []}
            sections = re.split(r"\n\[(\d+)\]\n", question)
            for name, value, quote in (
                ("резервные копии", 30, "Резервные копии хранятся 30 календарных дней."),
                ("еженедельные отчёты", 90, "Еженедельные отчёты хранятся 90 календарных дней."),
            ):
                for citation_id, fragment in zip(sections[1::2], sections[2::2]):
                    if quote in fragment:
                        result["facts"].append({"object": name, "value": value, "unit": "calendar_days",
                                                "citation_id": int(citation_id), "quote": quote})
                        break
        body = json.dumps({"done": True, "done_reason": "stop",
                           "message": {"content": json.dumps(result, ensure_ascii=False)},
                           "prompt_eval_count": 40, "eval_count": 7}).encode()
        try:
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


class DeadlineTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.db_path = self.root / "test.sqlite"
        self.files = self.root / "documents"
        self.files.mkdir()
        self.path = self.files / "source.txt"
        self.path.write_text("Резервные копии хранятся 30 дней.", encoding="utf-8")
        self.user = {"id": "user", "token_hash": "synthetic-test-session"}
        with self.open_db() as connection:
            connection.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
            connection.execute("INSERT INTO users VALUES ('user','user','test-only','user',1)")
            connection.execute("INSERT INTO collections VALUES ('personal','Личная','personal','user')")
            connection.execute("INSERT INTO sessions VALUES (?,?,?,?)",
                               (self.user["token_hash"], "user", 0, int(time.time()) + 3600))
            connection.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?)",
                               ("doc", "personal", "user", "demo.txt", "source.txt", ".txt",
                                self.path.stat().st_size, hashlib.sha256(self.path.read_bytes()).hexdigest(),
                                "uploaded", 0))
        self.worker = ProcessWorker(partial(fake_embedding_job, marker_dir=str(self.root)))
        self.addCleanup(self.worker.close)
        for item in [
            patch.object(request_journal, "JOURNAL_PATH", self.root / "requests.jsonl"),
            patch.object(indexing, "database", self.open_db),
            patch.object(search, "database", self.open_db),
            patch.object(answer_graph, "database", self.open_db),
            patch.object(indexing, "DOCUMENT_DIRECTORY", self.files),
            patch.object(indexing, "INDEX_LOCK", Lock()),
            patch.object(indexing, "EMBEDDINGS", self.worker),
            patch.object(search, "EMBEDDINGS", self.worker),
            patch.object(indexing, "version", return_value="test-version"),
            patch.object(indexing, "parse_document", side_effect=lambda p, e, timeout: parsing._extract(p, e, {})),
            patch.object(generation, "_OLLAMA_UNCERTAIN", False),
        ]:
            item.start()
            self.addCleanup(item.stop)
        app.dependency_overrides[current_user] = lambda: self.user
        self.addCleanup(app.dependency_overrides.clear)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.worker.call(("query", {"query": "warmup"}, time.monotonic() + 10), Deadline.after(10))

    def open_db(self):
        return database(self.db_path)

    def make_ready(self):
        return indexing.index_document(self.user, "personal", "doc")

    def start_http(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), OllamaStub)
        server.slow_started, server.slow_finished = Event(), Event()
        server.slow_release = Event()
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        def stop():
            server.slow_release.set()
            server.shutdown()
            server.server_close()
            thread.join()
        self.addCleanup(stop)
        worker = ProcessWorker(generation._http_job)
        self.addCleanup(worker.close)
        for item in [patch.object(generation, "HTTP_WORKER", worker),
                     patch.object(generation, "OLLAMA_URL", f"http://127.0.0.1:{server.server_port}/api/chat")]:
            item.start()
            self.addCleanup(item.stop)
        generation._post_ollama({"model": generation.MODEL, "messages": []}, deadline=Deadline.after(10))
        return server, worker

    def test_16_slow_index_encode_is_killed_and_resource_reusable(self):
        old = self.make_ready()
        self.path.write_text("SLOW резервные копии", encoding="utf-8")
        with self.open_db() as connection:
            connection.execute("UPDATE documents SET size_bytes=?, sha256=? WHERE id='doc'",
                               (self.path.stat().st_size, hashlib.sha256(self.path.read_bytes()).hexdigest()))
        pid = self.worker.state()["pid"]
        started = time.monotonic()
        with patch.dict(indexing.indexing_config, {"timeout_seconds": 0.08}):
            response = self.client.post("/collections/personal/documents/doc/index")
        elapsed = time.monotonic() - started
        self.assertEqual(response.status_code, 504)
        self.assertLess(elapsed, 0.4)  
        self.assertTrue((self.root / "started").exists())
        self.assertFalse((self.root / "completed").exists())
        self.assertFalse(self.worker.state()["alive"])
        self.assertEqual(self.worker.last_stopped_pid, pid)
        self.assertFalse(indexing.INDEX_LOCK.locked())
        with self.open_db() as connection:
            self.assertEqual(connection.execute("SELECT status FROM documents").fetchone()[0], "failed")
            self.assertEqual(connection.execute("SELECT id FROM document_indexes").fetchone()[0], old["index_id"])
        result = self.worker.call(("query", {"query": "next"}, time.monotonic() + 10), Deadline.after(10))
        self.assertEqual(result["vector"].shape, (384,))
        self.assertNotEqual(self.worker.state()["pid"], pid)
        self.assertFalse((self.root / "completed").exists())
        print(f"index timeout={elapsed:.3f}s; worker {pid} stopped; next worker={self.worker.state()['pid']}")

    def test_17_total_answer_deadline_includes_slow_http(self):
        self.make_ready()
        server, http_worker = self.start_http()
        warm = self.client.post("/collections/personal/ask", json={"question": "warmup"})
        self.assertEqual(warm.status_code, 200)
        started = time.monotonic()
        with patch.dict(load_config()["limits"], {"request_deadline_seconds": 0.35}):
            response = self.client.post("/collections/personal/ask", json={"question": "SLOW_HTTP срок?"})
        elapsed = time.monotonic() - started
        self.assertEqual(response.status_code, 504)
        self.assertLess(elapsed, 1.5)
        self.assertFalse(http_worker.state()["alive"])
        self.assertFalse(indexing.INDEX_LOCK.locked())
        self.assertEqual(generation.generation_state()["server_state"], "unconfirmed_after_timeout")
        retry = self.client.post("/collections/personal/ask", json={"question": "повтор"})
        self.assertEqual(retry.status_code, 503)
        self.assertTrue(server.slow_started.is_set())
        self.assertFalse(server.slow_finished.is_set())
        server.slow_release.set()
        self.assertTrue(server.slow_finished.wait(timeout=2))
        generation.acknowledge_ollama_stopped(confirmed_stopped=True)
        success = self.client.post("/collections/personal/ask", json={"question": "срок?"})
        self.assertEqual(success.status_code, 200)
        self.assertEqual(success.json()["usage"]["total_tokens"], 47)
        print(f"answer timeout={elapsed:.3f}s; client stopped; unsafe retry rejected with 503")

    def test_missing_ollama_model_reports_unavailability(self):
        self.make_ready()
        self.start_http()
        response = self.client.post("/collections/personal/ask", json={"question": "MISSING_MODEL срок?"})
        self.assertEqual(response.status_code, 503)
        self.assertIn(generation.MODEL, response.json()["detail"])
        self.assertFalse(indexing.INDEX_LOCK.locked())
        self.assertEqual(self.client.post("/collections/personal/ask", json={"question": "срок?"}).status_code, 200)

    def test_slow_query_encode_stops_before_generation(self):
        self.make_ready()
        with patch.dict(load_config()["limits"], {"request_deadline_seconds": 0.08}):
            started = time.monotonic()
            response = self.client.post("/collections/personal/ask", json={"question": "SLOW question"})
        self.assertEqual(response.status_code, 504)
        self.assertLess(time.monotonic() - started, 0.4)
        self.assertFalse(self.worker.state()["alive"])
        self.assertFalse(indexing.INDEX_LOCK.locked())

    def test_23_supported_entrypoints_use_current_config(self):
        self.assertFalse((PROJECT_ROOT / "app" / "rag-demo.py").exists())
        config = load_config()
        self.assertFalse({"base_url", "context_tokens", "output_tokens"} & config["generation"].keys())
        self.assertEqual(self.client.get("/health").status_code, 200)
        self.make_ready()
        server, _ = self.start_http()
        response = self.client.post("/collections/personal/ask", json={"question": "срок?"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(server.last_path, "/api/chat")
        self.assertEqual(server.last_payload["model"], config["generation"]["model"])
        self.assertEqual(server.last_payload["options"]["num_ctx"], config["generation"]["num_ctx"])
        self.assertEqual(server.last_payload["options"]["num_predict"], config["generation"]["num_predict"])
        self.assertEqual(server.last_payload["format"]["properties"]["citation_ids"]["items"]["enum"], [1])
        cli = subprocess.run([sys.executable, "-m", "app.create_user", "--help"],
                             cwd=PROJECT_ROOT, capture_output=True, timeout=10)
        self.assertEqual(cli.returncode, 0, cli.stderr.decode())

    def test_ask_without_ready_index_skips_generation(self):
        with patch.object(answer_graph, "generate_answer", autospec=True) as generate:
            response = self.client.post("/collections/personal/ask", json={"question": "срок?"})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["finish_reason"], "no_context")
        self.assertEqual(body["answer_status"], "insufficient_evidence")
        self.assertIsNone(body["model"])
        self.assertEqual((body["sources"], body["citations"]), ([], []))
        generate.assert_not_called()
        self.assertFalse(indexing.INDEX_LOCK.locked())

    def test_ask_rejects_context_that_changed_during_generation(self):
        self.make_ready()

        def change_document(*args, **kwargs):
            with self.open_db() as connection:
                connection.execute("UPDATE documents SET status='uploaded' WHERE id='doc'")
            return {"answer": "Этот ответ нельзя вернуть."}

        with patch.object(answer_graph, "generate_answer", side_effect=change_document) as generate:
            response = self.client.post("/collections/personal/ask", json={"question": "срок?"})
        generate.assert_called_once()
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(set(response.json()), {"detail"})
        self.assertFalse(indexing.INDEX_LOCK.locked())

    def test_ask_separates_citations_and_normalizes_missing_evidence(self):
        self.path.write_text("Резервные копии хранятся 30 дней.\n\nРегламент проекта Маяк.", encoding="utf-8")
        content = self.path.read_bytes()
        with self.open_db() as connection:
            connection.execute("UPDATE documents SET size_bytes=?, sha256=? WHERE id='doc'",
                               (len(content), hashlib.sha256(content).hexdigest()))
        self.make_ready()
        self.start_http()
        path = "/collections/personal/ask"
        response = self.client.post(path, json={"question": "Сколько дней хранятся копии?", "top_k": 2})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual((body["answer_status"], body["answer"]), ("answered", "30 дней."))
        self.assertEqual(len(body["sources"]), 2)
        self.assertEqual([item["citation_id"] for item in body["citations"]], [1])
        self.assertEqual(body["citations"], body["sources"][:1])

        response = self.client.post(path, json={"question": "Где физически хранятся копии?"})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["answer_status"], "insufficient_evidence")
        self.assertEqual(body["answer"], "В документе нет ответа на этот вопрос.")
        self.assertEqual(body["citations"], [])
        self.assertTrue(body["sources"]) 

    def test_storage_duration_questions_use_the_right_route_and_sources(self):
        self.path.write_text(
            "Резервные копии хранятся 30 календарных дней.\n\n"
            "Еженедельные отчёты хранятся 90 календарных дней.",
            encoding="utf-8",
        )
        content = self.path.read_bytes()
        with self.open_db() as connection:
            connection.execute("UPDATE documents SET size_bytes=?, sha256=? WHERE id='doc'",
                               (len(content), hashlib.sha256(content).hexdigest()))
        self.make_ready()
        server, _ = self.start_http()
        path = "/collections/personal/ask"
        for question, expected_route in (
            ("Сколько календарных дней хранят резервные копии?", "standard"),
            ("На сколько дней хранят резервные копии?", "standard"),
            ("Копии хранят не больше 30 дней?", "check_threshold"),
        ):
            with self.subTest(question=question):
                response = self.client.post(path, json={"question": question})
                self.assertEqual(response.status_code, 200, response.text)
                body = response.json()
                self.assertEqual((body["answer_status"], body["answer"]), ("answered", "30 дней."))
                self.assertEqual(body["question_route"], expected_route)
                self.assertEqual(body["retrieval_top_k"], 1)
                self.assertEqual(len(body["sources"]), 1)
                self.assertEqual(body["citations"], body["sources"])
                self.assertNotIn("answer_method", body)
                self.assertEqual(server.last_payload["format"]["required"], ["status", "answer", "citation_ids"])

        for question in (
            "Что хранится дольше — еженедельные отчёты или резервные копии — и на сколько дней?",
            "На сколько различаются сроки хранения копий и отчётов?",
        ):
            with self.subTest(question=question):
                with patch.object(answer_graph, "classify_question", wraps=answer_graph.classify_question) as planner, \
                        patch.object(generation, "classify_question", side_effect=AssertionError("Повторный выбор маршрута")):
                    response = self.client.post(path, json={"question": question, "top_k": 1})
                planner.assert_called_once_with(question)
                self.assertEqual(response.status_code, 200, response.text)
                body = response.json()
                self.assertEqual(body["question_route"], "compare_durations")
                self.assertEqual(body["answer_method"], "duration_comparison")
                self.assertEqual(body["retrieval_top_k"], 3)
                self.assertEqual(body["answer"], "Еженедельные отчёты — на 60 календарных дней дольше.")
                self.assertEqual(len(body["citations"]), 2)

    def test_clarification_skips_search_and_ollama_but_checks_collection_access(self):
        question = {"question": "На сколько один срок дольше другого?"}
        with patch.object(search, "search_collection") as retrieve, \
                patch.object(generation, "_post_ollama") as ollama:
            response = self.client.post("/collections/personal/ask", json=question)
            forbidden = self.client.post("/collections/unknown/ask", json=question)
        retrieve.assert_not_called()
        ollama.assert_not_called()
        self.assertEqual(forbidden.status_code, 403, forbidden.text)
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["question_route"], "clarify")
        self.assertEqual(body["finish_reason"], "needs_clarification")
        self.assertEqual(body["retrieval_top_k"], 0)
        self.assertEqual(body["citations"], [])
        request_id = response.headers["X-Request-ID"]
        events = map(json.loads, (self.root / "requests.jsonl").read_text(encoding="utf-8").splitlines())
        event = next(event for event in events if event["request_id"] == request_id)
        self.assertEqual(event["route_mode"], "needs_clarification")
        self.assertEqual(event["question_route"], "clarify")
        self.assertNotIn("search_ms", event)

    def test_ask_rejects_unavailable_citations_and_citation_only_reply(self):
        self.make_ready()
        self.start_http()
        path = "/collections/personal/ask"
        for question in ("BAD_CITATION", "CITATION_ONLY"):
            with self.subTest(question=question):
                response = self.client.post(path, json={"question": question})
                self.assertEqual(response.status_code, 502, response.text)
                self.assertFalse(indexing.INDEX_LOCK.locked())

    def test_parser_hang_is_stopped(self):
        worker = ProcessWorker(hanging_parser)
        self.addCleanup(worker.close)
        worker._start(Deadline.after(10))
        with patch.object(parsing, "PARSER", worker):
            with self.assertRaises(TimeoutError):
                parsing.parse_document(self.path, ".txt", timeout=0.08)
        self.assertFalse(worker.state()["alive"])
        self.assertFalse((self.root / "completed").exists())

    def test_expired_request_cannot_return_success(self):
        self.make_ready()
        real_search = search.search_collection
        def delayed_search(*args, **kwargs):
            result = real_search(*args, **kwargs)
            time.sleep(0.06)
            return result
        with patch.object(search, "search_collection", side_effect=delayed_search):
            with patch.dict(load_config()["limits"], {"request_deadline_seconds": 0.04}):
                response = self.client.post("/collections/personal/ask", json={"question": "срок?"})
        self.assertEqual(response.status_code, 504)  

    def test_index_parser_uses_remaining_request_budget(self):
        worker = ProcessWorker(hanging_parser)
        self.addCleanup(worker.close)
        worker._start(Deadline.after(10))
        with patch.object(parsing, "PARSER", worker):
            with patch.object(indexing, "parse_document", parsing.parse_document):
                with patch.dict(load_config()["limits"], {"request_deadline_seconds": 0.08}):
                    started = time.monotonic()
                    response = self.client.post("/collections/personal/documents/doc/index")
        self.assertEqual(response.status_code, 504)
        self.assertLess(time.monotonic() - started, 0.4)
        self.assertFalse(worker.state()["alive"])
        self.assertFalse(indexing.INDEX_LOCK.locked())
        with self.open_db() as connection:
            self.assertEqual(connection.execute("SELECT status FROM documents").fetchone()[0], "failed")

    def test_worker_startup_is_included_in_deadline(self):
        worker = ProcessWorker(hanging_parser)
        self.addCleanup(worker.close)
        started = time.monotonic()
        with self.assertRaises(DocumentError) as error:
            worker.call((), Deadline.after(0.001))
        self.assertEqual(error.exception.status_code, 504)
        self.assertLess(time.monotonic() - started, 0.4)
        self.assertFalse(worker.state()["alive"])
        self.assertFalse(worker.last_dispatched)


if __name__ == "__main__":
    unittest.main()
