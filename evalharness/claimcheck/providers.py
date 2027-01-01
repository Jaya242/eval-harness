"""One interface to the model providers: ``provider:model`` -> an object with ``complete``.

Keys come from the SDK's own environment variables (ANTHROPIC_API_KEY, OPENAI_API_KEY,
GEMINI_API_KEY); this module never reads, prints or stores one. SDK retries are off, so the
number of requests EvalGuard shows is the number made. Calls are spaced out (``min_gap``) so a
per-minute rate limit is not tripped.
"""
from __future__ import annotations

import re
import time
from typing import Protocol

PROVIDERS = ("anthropic", "openai", "gemini")
DEFAULT_MIN_GAP = {"anthropic": 0.0, "openai": 0.0, "gemini": 4.5}
MAX_TOKENS = 4096
GEMMA_MAX_TOKENS = 16384  # Gemma reasons first; the reasoning counts against the limit
TIMEOUT_SECONDS = 60.0
SLOW_MODEL_TIMEOUT_SECONDS = 240.0  # Gemma reasons before it answers and can take minutes
_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,99}$")


class ProviderError(ValueError):
    """A bad model spec or a missing SDK. The message is safe to show."""


class CallError(RuntimeError):
    """A model call that returned no usable reply. The message is a fixed string, safe to show."""


class Provider(Protocol):
    spec: str

    def complete(self, system: str, user: str) -> str: ...


def parse_spec(spec: str) -> tuple[str, str]:
    provider, sep, model = spec.partition(":")
    if not sep or provider not in PROVIDERS or not _MODEL_ID.match(model):
        raise ProviderError(
            f"Model '{spec[:60]}' is not valid. Use provider:model with provider one of "
            f"{', '.join(PROVIDERS)}, for example anthropic:<model id>."
        )
    return provider, model


class _Paced:
    spec: str

    def __init__(self, spec: str, min_gap: float) -> None:
        self.spec = spec
        self._min_gap = min_gap
        self._last = 0.0

    def _pace(self) -> None:
        wait = self._last + self._min_gap - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()


def _sdk(name: str, extra: str):
    try:
        return __import__(name, fromlist=["_"])
    except ImportError:
        raise ProviderError(f"This model needs the {name} package: pip install 'evalharness[{extra}]'") from None


class AnthropicProvider(_Paced):
    def __init__(self, spec: str, model: str, min_gap: float, api_key: str | None = None) -> None:
        super().__init__(spec, min_gap)
        self._model = model
        self._client = _sdk("anthropic", "anthropic").Anthropic(api_key=api_key, max_retries=0, timeout=TIMEOUT_SECONDS)

    def complete(self, system: str, user: str) -> str:
        self._pace()
        r = self._client.messages.create(
            model=self._model, max_tokens=MAX_TOKENS, system=system,
            messages=[{"role": "user", "content": user}],
        )
        if r.stop_reason == "refusal":
            raise CallError("The model declined (stop_reason: refusal).")
        if r.stop_reason == "max_tokens":
            raise CallError("The reply was cut off at max_tokens.")
        return "".join(b.text for b in r.content if b.type == "text").strip()


class OpenAIProvider(_Paced):
    def __init__(self, spec: str, model: str, min_gap: float, api_key: str | None = None) -> None:
        super().__init__(spec, min_gap)
        self._model = model
        self._client = _sdk("openai", "openai").OpenAI(api_key=api_key, max_retries=0, timeout=TIMEOUT_SECONDS)

    def complete(self, system: str, user: str) -> str:
        self._pace()
        r = self._client.responses.create(
            model=self._model, instructions=system, input=user, max_output_tokens=MAX_TOKENS,
        )
        if getattr(r, "status", "completed") == "incomplete":
            raise CallError("The reply was cut off before it was complete.")
        return (r.output_text or "").strip()


class GeminiProvider(_Paced):
    def __init__(self, spec: str, model: str, min_gap: float, api_key: str | None = None) -> None:
        super().__init__(spec, min_gap)
        self._model = model
        genai = _sdk("google.genai", "gemini")
        self._types = genai.types
        timeout = SLOW_MODEL_TIMEOUT_SECONDS if model.lower().startswith("gemma") else TIMEOUT_SECONDS
        self._client = genai.Client(api_key=api_key, http_options=self._types.HttpOptions(
            timeout=int(timeout * 1000),
            retry_options=self._types.HttpRetryOptions(attempts=1),
        ))

    def complete(self, system: str, user: str) -> str:
        self._pace()
        if self._model.lower().startswith("gemma"):
            # Gemma models do not take a separate system instruction: put it in the message.
            contents, config = f"{system}\n\n{user}", self._types.GenerateContentConfig(max_output_tokens=GEMMA_MAX_TOKENS)
        else:
            contents = user
            config = self._types.GenerateContentConfig(system_instruction=system, max_output_tokens=MAX_TOKENS)
        r = self._client.models.generate_content(model=self._model, contents=contents, config=config)
        candidates = r.candidates or []
        if not candidates:
            raise CallError("The model returned no candidate (the prompt may have been blocked).")
        reason = str(getattr(candidates[0].finish_reason, "name", candidates[0].finish_reason))
        if reason == "MAX_TOKENS":
            raise CallError("The reply was cut off at max_output_tokens.")
        if reason not in ("STOP", "None"):
            raise CallError(f"The model did not finish normally (finish_reason: {reason}).")
        return (r.text or "").strip()


_CLASSES = {"anthropic": AnthropicProvider, "openai": OpenAIProvider, "gemini": GeminiProvider}


def make_provider(spec: str, min_gap: float | None = None, api_key: str | None = None) -> Provider:
    """``api_key`` is for callers that hold a key in memory (the web page); ``None`` makes the SDK
    read its own environment variable. The key is handed to the SDK and never kept here."""
    provider, model = parse_spec(spec)
    gap = DEFAULT_MIN_GAP[provider] if min_gap is None else min_gap
    return _CLASSES[provider](spec, model, gap, api_key or None)
