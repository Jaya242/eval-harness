"""``evalharness serve``: a small local web page for the same comparison as ``verify``.

Standard library only. Two ways to use it:

* Run your own: upload a paper, pick models, paste an API key per provider. A key lives in memory for
  the length of that one job, goes straight to the provider's SDK, and is never written to disk,
  logged, or sent back to the browser.
* Demo: precomputed results shipped with the package, so a visitor sees the output with no key.

``--hosted`` is for a public deployment: keys must come from the visitor (the server's own
environment keys are never used on their behalf) and the limits below apply.
"""
from __future__ import annotations

import base64
import binascii
import json
import re
import secrets
import tempfile
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import urlsplit

from evalharness.claimcheck import report as report_mod
from evalharness.claimcheck.claims import generate_claims
from evalharness.claimcheck.providers import PROVIDERS, ProviderError, make_provider, parse_spec
from evalharness.claimcheck.reword import reword_claims
from evalharness.claimcheck.runner import build_results
from evalharness.claimcheck.source import PaperError, load_paper, strip_references, truncate_at_sentence
from evalharness.claimcheck.verify import error_label, run_model
from evalharness.experiment import new_seed, validate_seed

MAX_BODY_BYTES = 16 * 1024 * 1024
MAX_PAPER_BYTES = 10 * 1024 * 1024
MAX_PAPER_CHARS = 60000
MAX_MODELS = 3
MAX_PAIRS = 10
MAX_RUNS = 3
MAX_CALLS = 150
MAX_RUNNING_JOBS = 2
JOB_TTL_SECONDS = 3600
MAX_KEY_CHARS = 512
LIMITS = {"models": MAX_MODELS, "pairs": MAX_PAIRS, "runs": MAX_RUNS, "calls": MAX_CALLS,
          "paper_mb": MAX_PAPER_BYTES // (1024 * 1024)}
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
_SAFE_ID = re.compile(r"^[a-z0-9-]{1,60}$")
_JOB_ID = re.compile(r"^[A-Za-z0-9_-]{10,64}$")
_SUFFIXES = {".pdf", ".txt", ".md"}


class BadRequest(ValueError):
    """The request is wrong in a way the sender can fix. The message is safe to show."""


@dataclass
class Job:
    id: str
    created: float = field(default_factory=time.time)
    phase: str = "queued"  # queued | reading | rewording | testing | done | failed
    model: str = ""
    model_index: int = 0
    model_count: int = 0
    done: int = 0
    total: int = 0
    error: str = ""
    results: dict | None = None
    report: str = ""

    def public(self) -> dict:
        body = {"id": self.id, "phase": self.phase, "model": self.model, "model_index": self.model_index,
                "model_count": self.model_count, "done": self.done, "total": self.total}
        if self.error:
            body["error"] = self.error
        if self.results is not None:
            body["results"] = self.results
            body["report_markdown"] = self.report
        return body


@dataclass(frozen=True)
class JobRequest:
    paper_name: str
    paper_bytes: bytes
    specs: tuple[str, ...]
    pairs: int
    runs: int
    seed: int
    writer: str | None
    keys: dict  # provider name -> key; held only until the job has built its clients


class Store:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def _purge(self) -> None:
        cutoff = time.time() - JOB_TTL_SECONDS
        for key in [k for k, j in self._jobs.items() if j.created < cutoff]:
            del self._jobs[key]

    def start(self, request: JobRequest, runner) -> Job:
        with self._lock:
            self._purge()
            running = sum(j.phase not in ("done", "failed") for j in self._jobs.values())
            if running >= MAX_RUNNING_JOBS:
                raise BadRequest("The server is busy with other runs. Try again in a few minutes.")
            job = Job(id=secrets.token_urlsafe(12))
            self._jobs[job.id] = job
        threading.Thread(target=runner, args=(job, request), daemon=True).start()
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            self._purge()
            return self._jobs.get(job_id)


def _clean_name(raw: object) -> str:
    name = Path(str(raw or "paper").replace("\\", "/")).name
    name = re.sub(r"[^A-Za-z0-9._ -]", "", name)[:80].strip() or "paper.txt"
    if Path(name).suffix.lower() not in _SUFFIXES:
        raise BadRequest("The paper must be a .pdf, .txt or .md file.")
    return name


def parse_request(body: dict, hosted: bool) -> JobRequest:
    """Validate a run request. Raises BadRequest; every message is safe to show."""
    if not isinstance(body, dict):
        raise BadRequest("The request must be a JSON object.")
    paper = body.get("paper")
    if not isinstance(paper, dict):
        raise BadRequest("Add a paper.")
    if isinstance(paper.get("text"), str) and paper["text"].strip():
        name, data = "pasted-text.txt", paper["text"].encode("utf-8")
    else:
        if not paper.get("data_base64"):
            raise BadRequest("Add a paper.")
        name = _clean_name(paper.get("name"))
        try:
            data = base64.b64decode(str(paper.get("data_base64", "")), validate=True)
        except (binascii.Error, ValueError):
            raise BadRequest("The paper file could not be read.") from None
    if not data:
        raise BadRequest("Add a paper.")
    if len(data) > MAX_PAPER_BYTES:
        raise BadRequest(f"The paper is larger than {MAX_PAPER_BYTES // (1024 * 1024)} MB.")

    models = body.get("models")
    if not isinstance(models, list) or not models:
        raise BadRequest("Pick at least one model.")
    specs = []
    for item in models:
        if not isinstance(item, dict):
            raise BadRequest("Each model needs a provider and a model id.")
        spec = f"{item.get('provider')}:{str(item.get('model', '')).strip()}"
        try:
            parse_spec(spec)
        except ProviderError as exc:
            raise BadRequest(str(exc)) from None
        specs.append(spec)
    specs = list(dict.fromkeys(specs))
    if len(specs) > MAX_MODELS:
        raise BadRequest(f"At most {MAX_MODELS} models per run.")

    writer = body.get("reword_with") or None
    if writer is not None:
        if not isinstance(writer, str):
            raise BadRequest("The claim writer must be provider:model.")
        try:
            parse_spec(writer)
        except ProviderError as exc:
            raise BadRequest(str(exc)) from None

    try:
        pairs, runs = int(body.get("pairs", 10)), int(body.get("runs", 3))
        seed = validate_seed(new_seed() if body.get("seed") in (None, "") else int(body["seed"]))
    except (TypeError, ValueError):
        raise BadRequest("Claims, runs and seed must be whole numbers.") from None
    if not 1 <= pairs <= MAX_PAIRS or not 1 <= runs <= MAX_RUNS:
        raise BadRequest(f"Use 1 to {MAX_PAIRS} claim pairs and 1 to {MAX_RUNS} runs.")
    calls = len(specs) * 2 * pairs * runs + (2 * pairs if writer else 0)
    if calls > MAX_CALLS:
        raise BadRequest(f"That is {calls} calls; the limit is {MAX_CALLS}. Use fewer models, claims or runs.")

    raw_keys = body.get("keys") if isinstance(body.get("keys"), dict) else {}
    keys = {}
    for provider in {s.split(":")[0] for s in specs + ([writer] if writer else [])}:
        key = raw_keys.get(provider)
        if isinstance(key, str) and key.strip():
            key = key.strip()
            if len(key) > MAX_KEY_CHARS or re.search(r"\s", key):
                raise BadRequest(f"The {provider} key does not look like an API key.")
            keys[provider] = key
        elif hosted:
            raise BadRequest(f"Paste your {provider} API key. It is used for this run only and is never stored.")
    return JobRequest(name, data, tuple(specs), pairs, runs, seed, writer, keys)


def run_job(job: Job, request: JobRequest) -> None:
    """Read the paper, build claims, optionally reword them, test each model. Never raises."""
    keys = dict(request.keys)
    request.keys.clear()
    try:
        job.phase = "reading"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / request.paper_name
            path.write_bytes(request.paper_bytes)
            full = load_paper(path)
        text, truncated = truncate_at_sentence(strip_references(full), MAX_PAPER_CHARS)
        claims = generate_claims(text, request.pairs, request.seed)
        if len(claims) < 2:
            raise BadRequest("No usable claims could be built from this paper (it needs plain sentences "
                             "with a number, a negatable verb or a comparison word).")
        try:
            providers = [make_provider(spec, api_key=keys.get(spec.split(":")[0])) for spec in request.specs]
            writer = make_provider(request.writer, api_key=keys.get(request.writer.split(":")[0])) if request.writer else None
        except ProviderError as exc:
            raise BadRequest(str(exc)) from None
        except Exception as exc:  # an SDK refusing to start; its message may hold the key
            raise BadRequest(f"A model client could not be created ({type(exc).__name__}). Is the API key right?") from None
        finally:
            keys.clear()
        claim_style = None
        if writer is not None:
            job.phase, job.model, job.done, job.total = "rewording", writer.spec, 0, len(claims)
            try:
                claims, claim_style = reword_claims(writer, claims, progress=lambda d, t: setattr(job, "done", d))
            except Exception as exc:
                raise BadRequest(f"The claim-writer model failed ({error_label(exc)}); no model was tested.") from None
            if claim_style["reworded"] == 0:
                raise BadRequest("None of the rewrites passed the checks, so no model was tested.")
        job.phase, job.model_count = "testing", len(providers)
        runs = []
        for index, provider in enumerate(providers, 1):
            job.model, job.model_index, job.done, job.total = provider.spec, index, 0, len(claims)
            runs.append(run_model(provider, text, claims, request.runs,
                                  progress=lambda d, t: setattr(job, "done", d)))
        results = build_results(request.paper_name, text, truncated, request.seed, request.runs, claims, claim_style, runs)
        job.report = report_mod.render(results)
        job.results, job.phase = results, "done"
    except (BadRequest, PaperError, ValueError) as exc:
        job.error, job.phase = str(exc), "failed"
    except Exception as exc:  # never keep the message: it can hold model output or credentials
        job.error, job.phase = f"The run stopped unexpectedly ({type(exc).__name__}).", "failed"
    finally:
        keys.clear()


def _read_resource(name: str) -> bytes:
    return resources.files("evalharness.claimcheck").joinpath(name).read_bytes()


def list_demos() -> list[dict]:
    demos = []
    folder = resources.files("evalharness.claimcheck").joinpath("demos")
    for entry in sorted(folder.iterdir(), key=lambda e: e.name):
        if entry.name.endswith(".json"):
            data = json.loads(entry.read_text(encoding="utf-8"))
            models = ", ".join(m["spec"] for m in data["models"])
            styled = "reworded claims" if data.get("claim_style", {}).get("writer") else "plain claims"
            demos.append({"id": entry.name[:-5], "title": f"{data['paper']['name']} ({styled})", "models": models})
    return demos


def load_demo(demo_id: str) -> dict | None:
    if not _SAFE_ID.match(demo_id):
        return None
    try:
        return json.loads(_read_resource(f"demos/{demo_id}.json"))
    except (FileNotFoundError, OSError):
        return None


def make_handler(store: Store, hosted: bool, allowed_hosts: set[str] | None):
    class Handler(BaseHTTPRequestHandler):
        server_version = "EvalGuard"
        sys_version = ""

        def log_message(self, *args) -> None:  # the request line can carry ids; bodies hold keys: log nothing
            pass

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy",
                             "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                             "connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: dict) -> None:
            self._send(status, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

        def _host_ok(self) -> bool:
            if allowed_hosts is None:
                return True
            return (urlsplit("//" + (self.headers.get("Host") or "")).hostname or "").lower() in allowed_hosts

        def _origin_ok(self) -> bool:
            origin = self.headers.get("Origin")
            return origin is None or urlsplit(origin).netloc == self.headers.get("Host")

        def do_GET(self) -> None:
            if not self._host_ok():
                return self._json(403, {"error": "Unexpected host name."})
            path = urlsplit(self.path).path
            if path == "/":
                return self._send(200, _read_resource("web_page.html"), "text/html; charset=utf-8")
            if path == "/api/config":
                return self._json(200, {"hosted": hosted, "providers": list(PROVIDERS), "limits": LIMITS,
                                        "demos": list_demos()})
            if path.startswith("/api/demos/"):
                data = load_demo(path.rsplit("/", 1)[1])
                return self._json(200, data) if data else self._json(404, {"error": "No such demo."})
            if path.startswith("/api/jobs/"):
                job_id = path.rsplit("/", 1)[1]
                job = store.get(job_id) if _JOB_ID.match(job_id) else None
                return self._json(200, job.public()) if job else self._json(404, {"error": "No such run."})
            self._json(404, {"error": "Not found."})

        def do_POST(self) -> None:
            if not self._host_ok() or not self._origin_ok():
                return self._json(403, {"error": "Request refused."})
            if urlsplit(self.path).path != "/api/jobs":
                return self._json(404, {"error": "Not found."})
            if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
                return self._json(415, {"error": "Send JSON."})
            try:
                length = int(self.headers.get("Content-Length") or "")
            except ValueError:
                return self._json(411, {"error": "Content-Length is required."})
            if not 0 < length <= MAX_BODY_BYTES:
                return self._json(413, {"error": "The request is too large."})
            try:
                body = json.loads(self.rfile.read(length))
                request = parse_request(body, hosted)
                job = store.start(request, run_job)
            except (BadRequest, json.JSONDecodeError, UnicodeDecodeError) as exc:
                message = str(exc) if isinstance(exc, BadRequest) else "The request was not valid JSON."
                return self._json(400 if not message.startswith("The server is busy") else 429, {"error": message})
            self._json(202, {"id": job.id})

    return Handler


def serve(host: str, port: int, hosted: bool) -> ThreadingHTTPServer:
    loopback = host in ("127.0.0.1", "localhost", "::1")
    allowed = LOCAL_HOSTS if loopback and not hosted else None  # blocks DNS-rebinding against a local server
    return ThreadingHTTPServer((host, port), make_handler(Store(), hosted, allowed))
