"""The web page's server: request checks, a full job with a fake model, and key handling."""
from __future__ import annotations

import base64
import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from evalharness.claimcheck import web
from tests.test_claimcheck import PAPER

SECRET = "sk-test-SECRET-KEY-123"


class AlwaysSupported:
    def __init__(self, spec: str) -> None:
        self.spec = spec

    def complete(self, system: str, user: str) -> str:
        return json.dumps({"verdict": "supported", "evidence": ""})


def _body(**over) -> dict:
    body = {"paper": {"text": PAPER}, "models": [{"provider": "gemini", "model": "m1"}],
            "keys": {"gemini": SECRET}, "pairs": 3, "runs": 2, "seed": 1}
    body.update(over)
    return body


def _fake_make_provider(seen: list):
    def make(spec, min_gap=None, api_key=None):
        seen.append((spec, api_key))
        return AlwaysSupported(spec)
    return make


@pytest.mark.parametrize("over, fragment", [
    ({"paper": {}}, "Add a paper"),
    ({"paper": {"name": "x.exe", "data_base64": "AAAA"}}, ".pdf, .txt or .md"),
    ({"paper": {"name": "x.txt", "data_base64": "!!not base64!!"}}, "could not be read"),
    ({"models": []}, "at least one model"),
    ({"models": [{"provider": "nope", "model": "m"}]}, "not valid"),
    ({"models": [{"provider": "gemini", "model": f"m{i}"} for i in range(4)]}, "At most 3 models"),
    ({"pairs": 0}, "1 to 10"),
    ({"runs": 9}, "1 to 10"),
    ({"pairs": "ten"}, "whole numbers"),
    ({"reword_with": "bad"}, "not valid"),
    ({"keys": {"gemini": "has a space"}}, "does not look like"),
])
def test_bad_requests_are_refused_with_a_safe_message(over, fragment):
    with pytest.raises(web.BadRequest) as exc:
        web.parse_request(_body(**over), hosted=False)
    assert fragment in str(exc.value)
    assert SECRET not in str(exc.value)


def test_call_limit_is_enforced():
    models = [{"provider": "gemini", "model": f"m{i}"} for i in range(3)]
    with pytest.raises(web.BadRequest, match="limit is 150"):
        web.parse_request(_body(models=models, pairs=10, runs=3), hosted=False)


def test_hosted_mode_never_falls_back_to_the_servers_own_keys():
    with pytest.raises(web.BadRequest, match="Paste your gemini API key"):
        web.parse_request(_body(keys={}), hosted=True)
    assert web.parse_request(_body(keys={}), hosted=False).keys == {}


def test_hosted_mode_needs_a_key_for_the_claim_writer_too():
    with pytest.raises(web.BadRequest, match="openai"):
        web.parse_request(_body(reword_with="openai:writer"), hosted=True)


def test_a_job_runs_and_the_key_reaches_only_the_provider(monkeypatch):
    seen: list = []
    monkeypatch.setattr(web, "make_provider", _fake_make_provider(seen))
    request = web.parse_request(_body(), hosted=True)
    job = web.Job(id="abc")
    web.run_job(job, request)
    assert job.phase == "done", job.error
    assert seen == [("gemini:m1", SECRET)]
    assert request.keys == {}  # cleared once the clients exist
    assert SECRET not in json.dumps(job.public()) and SECRET not in job.report
    model = job.results["models"][0]
    assert model["status"] == "completed" and model["calls_made"] == 6 * 2
    assert model["metrics"]["majority_accuracy"] == 0.5  # always "supported": right on the true half


def test_a_paper_with_no_usable_sentences_fails_cleanly(monkeypatch):
    monkeypatch.setattr(web, "make_provider", _fake_make_provider([]))
    request = web.parse_request(_body(paper={"text": "Short. " * 60}), hosted=False)
    job = web.Job(id="abc")
    web.run_job(job, request)
    assert job.phase == "failed" and "No usable claims" in job.error


def test_an_unexpected_failure_shows_only_the_exception_type(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError(f"secret {SECRET}")
    monkeypatch.setattr(web, "make_provider", boom)
    job = web.Job(id="abc")
    web.run_job(job, web.parse_request(_body(), hosted=False))
    assert job.phase == "failed" and SECRET not in job.error


def test_only_a_few_jobs_run_at_once():
    store = web.Store()
    release = threading.Event()
    request = web.parse_request(_body(), hosted=False)
    for _ in range(web.MAX_RUNNING_JOBS):
        store.start(request, lambda job, req: release.wait(5))
    with pytest.raises(web.BadRequest, match="busy"):
        store.start(request, lambda job, req: None)
    release.set()


@pytest.fixture
def server(monkeypatch):
    seen: list = []
    monkeypatch.setattr(web, "make_provider", _fake_make_provider(seen))
    httpd = web.serve("127.0.0.1", 0, hosted=False)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", seen
    httpd.shutdown()
    httpd.server_close()


def _call(url, data=None, headers=None):
    req = urllib.request.Request(url, data=None if data is None else json.dumps(data).encode(),
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def test_page_config_and_demos_are_served(server):
    base, _ = server
    status, page = _call(base + "/")
    assert status == 200 and b"EvalGuard Verify" in page
    status, cfg = _call(base + "/api/config")
    demos = json.loads(cfg)["demos"]
    assert status == 200 and demos
    status, demo = _call(base + f"/api/demos/{demos[0]['id']}")
    assert status == 200 and json.loads(demo)["models"]
    assert _call(base + "/api/demos/..%2Fsecret")[0] == 404


def test_run_over_http_end_to_end_without_leaking_the_key(server):
    base, seen = server
    status, raw = _call(base + "/api/jobs", _body())
    assert status == 202
    job_id = json.loads(raw)["id"]
    for _ in range(100):
        status, raw = _call(base + f"/api/jobs/{job_id}")
        if json.loads(raw)["phase"] in ("done", "failed"):
            break
        time.sleep(0.05)
    assert status == 200 and json.loads(raw)["phase"] == "done"
    assert SECRET.encode() not in raw
    assert seen == [("gemini:m1", SECRET)]


def test_uploads_as_base64_work(server):
    base, _ = server
    data = base64.b64encode(PAPER.encode()).decode()
    status, _raw = _call(base + "/api/jobs", _body(paper={"name": "p.txt", "data_base64": data}))
    assert status == 202


def test_other_sites_and_rebound_hosts_are_refused(server):
    base, _ = server
    assert _call(base + "/api/jobs", _body(), {"Origin": "http://evil.example"})[0] == 403
    assert _call(base + "/", headers={"Host": "evil.example"})[0] == 403
    assert _call(base + "/api/jobs/not-a-real-id")[0] == 404


def test_the_wrong_content_type_is_refused(server):
    base, _ = server
    req = urllib.request.Request(base + "/api/jobs", data=b"{}", headers={"Content-Type": "text/plain"})
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req, timeout=10)
    assert exc.value.code == 415
