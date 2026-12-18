"""Seed handling and experiment metadata for reproducible runs.

Every random choice in the harness (evaluator noise, perturbation randomness) is
derived from one user-visible seed. Derivation uses SHA-256, never ``hash()``,
which Python randomises per process.

``ExperimentConfig`` records what a calibration was measured on, so a later run can
check - without calling any evaluator - whether the saved noise floor still applies.
"""
from __future__ import annotations

import hashlib
import json
import platform
import re
import secrets
import unicodedata
from typing import Iterable

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from evalharness import __version__
from evalharness.protocols import Evaluator
from evalharness.types import ALL_CRITERIA, Answer

_SEED_VERSION = "evalharness-seed-v1"


def new_seed() -> int:
    """A fresh random seed, for runs where the user did not supply one."""
    return secrets.randbelow(2**32)


def validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    return seed


def derive_seed(seed: int, *parts: str) -> int:
    """Derive an independent 64-bit seed for one purpose from the base seed.

    ``parts`` name the purpose (e.g. ``"evaluator", "calibration"``). Different
    parts give unrelated seeds, so one random stream never leaks into another.
    Parts are length-prefixed, so ("ab", "c") and ("a", "bc") differ.
    """
    validate_seed(seed)
    payload = "".join(f"{len(p)}:{p}|" for p in (_SEED_VERSION, str(seed), *parts))
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")


# --- Fingerprints -----------------------------------------------------------

def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(obj: object) -> str:
    """Hash of a JSON-serialisable value, independent of key order."""
    return sha256_text(json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":")))


def dataset_fingerprint(answers: Iterable[Answer]) -> str:
    """Stable fingerprint of a reference set: ids and exact texts, not order or paths.

    Only the combined hash is returned, so no answer text or per-answer hash leaks.
    Any edit to a text, an id, or the set's membership changes it.

    Two versions, named by the prefix. ``v1`` covers ids and answer texts and is what every
    dataset without grading context gets, unchanged. ``v2`` is used when any answer carries
    a ``question`` or ``reference_answer`` and also covers those, so editing a question or a
    reference answer changes it (the grader sees them, so scores depend on them).
    """
    answer_list = list(answers)
    ids = [a.id for a in answer_list]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"Duplicate reference answer ids: {duplicates}")
    if not any(a.question is not None or a.reference_answer is not None for a in answer_list):
        entries = sorted((a.id, sha256_text(a.text)) for a in answer_list)
        return f"v1:{sha256_json(entries)}"

    def digest(value: str | None) -> str | None:
        return None if value is None else sha256_text(value)

    context_entries = sorted(
        ([a.id, sha256_text(a.text), digest(a.question), digest(a.reference_answer)] for a in answer_list),
        key=lambda entry: entry[0],
    )
    return f"v2:{sha256_json(context_entries)}"


# --- Evaluator provenance: what may be persisted -----------------------------
#
# ``evaluator_name`` and ``evaluator_identity`` are written to calibration.json and
# results.json. They are provenance labels - a model id, a version, a sampling
# setting, a digest - NOT a place to keep secrets, paths, endpoints or notes. Do not
# put anything sensitive in them: the rules below are shape checks plus heuristics,
# and cannot recognise every secret or every piece of personal data.
#
# The same holds for ``harness_version`` and ``python_version``: bounded version labels
# (see ``check_version_label``), not free text.
#
# Two levels of validation:
#   * STRICT - anything newly constructed or written: ``ExperimentConfig(...)``,
#     ``build_experiment_config``, ``Calibration.save``, and every ``RunResults``
#     (constructed, loaded or serialised). Defined by ``check_evaluator_name`` and
#     ``check_evaluator_identity`` below.
#   * STORED - a calibration file written earlier, loaded with
#     ``Calibration.load``. Only structure is checked (types, lengths, entry counts, no
#     control/format characters), so legitimate older files keep loading. Only
#     ``Calibration.load`` can ask for this: it passes a private sentinel (not a public
#     flag), so no ordinary ``context=`` argument selects it. A stored identity is
#     still compared exactly with the newly built, strictly validated one, so it can
#     only be used if it equals a value that passed STRICT; it is never copied into a
#     new file, and no stored name, key or value is ever printed in a diagnostic.
#
# What STRICT rejects: URLs and URL schemes (``://``, ``//``, ``file:``, ``data:``,
# ``s3:`` ...), ``@``, ``key=value`` pairs, query strings, drive-letter, absolute,
# home, hidden (``.ssh``) and parent paths, relative paths that start at an operating
# system directory (``Users/``, ``home/``, ``etc/``), key/certificate file names,
# ``host:port`` and ``user:password`` shapes (a ``:`` must be followed by a version or
# tag such as ``0``, ``8b-instruct-q4_K_M`` or a hex digest), credential-named keys,
# well-known secret prefixes, ``Bearer``/``Basic`` values, credential words in
# descriptive labels, and long opaque mixed-case tokens.
# What it cannot catch: a short opaque word, a hex-encoded secret, a bare hostname or
# IP address, a relative path whose first directory is not an operating-system one
# (``jane_laptop/x``), a person's name, or any ordinary-looking word that happens to be
# sensitive. Such values are accepted because they cannot be told apart from a
# legitimate label.

# The only value that selects STORED validation (see above). Private on purpose.
_STORED_LOAD = object()

MAX_IDENTITY_ENTRIES = 32
# \w is Unicode-aware: names may be in any script ("σ-judge"); control characters never match.
_NAME = re.compile(r"^[^\W_][\w.+ -]{0,63}$")
_KEY = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
# Letters, digits and ``. _ + - : / ,`` plus single inner spaces (see _check_label).
_LABEL_CHARS = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+\-:/, ]*$")
_NUMBER = re.compile(r"^-?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?$")
_MAX_LABEL = 128
_MAX_SPACED_LABEL = 48
_MAX_WORDS = 5
# Key words that make a key a credential wherever they appear in a snake_case key.
_SECRET_KEY_WORDS = frozenset({
    "secret", "secrets", "password", "passwd", "pwd", "credential", "credentials",
    "apikey", "authorization", "bearer", "cookie", "cookies", "oauth",
})
# "<qualifier>_key" is a credential; "rubric_key" or "cache_key" is not.
_KEY_QUALIFIERS = frozenset({
    "api", "secret", "access", "private", "signing", "auth", "encryption", "master",
    "session", "license", "client", "service", "ssh", "aws",
})
# Words that make a descriptive label a credential ("the password is ..."). "token" is
# not here (so "max tokens 200" is fine); a value that *starts* with "token" is still
# rejected by _CREDENTIAL_WORD.
_SECRET_LABEL_WORDS = frozenset({
    "password", "passwd", "passphrase", "secret", "secrets", "credential", "credentials",
    "apikey", "bearer", "authorization",
})
_SECRET_PREFIX = re.compile(
    r"^(sk[-_]|pk[-_]|rk[-_]|ghp_|gho_|ghs_|github_pat_|xox[a-z]-|eyj|aiza|akia[0-9a-z]{4}|asia[0-9a-z]{4})",
    re.IGNORECASE,
)
_CREDENTIAL_WORD = re.compile(r"^(bearer|basic|token|password|secret)\b", re.IGNORECASE)
_HEX_DIGEST = re.compile(r"^[0-9a-fA-F]{20,}$")
_ENV_SECRET = re.compile(r"^[A-Z][A-Z0-9]*(_[A-Z0-9]+)+$")
_ENV_SECRET_WORDS = frozenset({"KEY", "SECRET", "TOKEN", "PASSWORD", "PASSWD", "CREDENTIAL", "CREDENTIALS"})
_URL_SCHEMES = (
    "http https ftp ftps sftp ssh scp git file data s3 gs gcs az abfs hdfs smb nfs jdbc "
    "redis rediss mongodb postgres postgresql mysql amqp ws wss ldap ldaps mailto tel "
    "javascript vbscript blob"
).split()
_URL_SCHEME = re.compile(r"^(" + "|".join(_URL_SCHEMES) + r"):", re.IGNORECASE)
_DRIVE_PATH = re.compile(r"^[A-Za-z]:[/\\]")
_PARENT_SEGMENT = re.compile(r"(^|/)\.\.(/|$)")
# What may follow a ":" - a version, quantisation or tag, never a bare word such as a
# password: starts with a digit, "v<digit>", "q<digit>", "fp<digit>", or is "latest" or a
# short descriptive tag ("instruct", "chat", ...).
# A tag is either size/version-like (starts with a digit: "8b", "70b-instruct-q4_K_M", "0")
# or built only from a FINITE vocabulary: the words below and "<prefix><digits>" forms
# ("q4_K_M", "fp16", "int8", "float16", "v2"), joined by "-". There is deliberately no
# "any lowercase word" rule, so "jane:hunter2" stays rejected; the cost is that a tag
# outside this vocabulary is rejected until it is added (and "user:free" is accepted).
_TAG_WORDS = (
    "latest instruct chat text code base it raw "  # Ollama
    "free nitro floor online beta extended thinking "  # OpenRouter variants
    "low medium high mini small large tiny"  # effort and size words
).split()
_TAG_WORD = r"(?:" + "|".join(_TAG_WORDS) + r"|(?:bf|fp|f|int|uint|q|v|float|bfloat)[0-9][A-Za-z0-9._+]*)"
_TAG_NUMBER = r"[0-9][A-Za-z0-9._+]*"
_TAG = re.compile(
    r"^(?:[0-9][A-Za-z0-9._+-]*|" + _TAG_WORD + r"(?:-(?:" + _TAG_WORD + "|" + _TAG_NUMBER + r"))*)$"
)
_HASH_PREFIX = re.compile(
    r"^(sha1|sha224|sha256|sha384|sha512|md5|blake2b|blake2s):[0-9a-f]{8,}$", re.IGNORECASE
)
# First directory names that mean "a path on someone's machine".
_OS_DIRECTORIES = frozenset({
    "users", "user", "home", "root", "etc", "var", "tmp", "usr", "opt", "mnt", "media",
    "private", "volumes", "library", "windows", "programdata", "proc", "dev", "sys",
    "srv", "boot", "bin", "sbin", "lib", "applications", "system", "documents",
    "downloads", "desktop", "appdata",
})
_SECRET_FILE_EXTENSIONS = frozenset({"pem", "key", "p12", "pfx", "jks", "kdbx", "ovpn", "keystore"})
_SECRET_FILE_NAMES = frozenset({
    "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", "authorized_keys", "known_hosts",
    "shadow", "passwd", "credentials", "secrets", "netrc",
})


def _is_secret_key(key: str) -> bool:
    words = key.split("_")
    if set(words) & _SECRET_KEY_WORDS or key in ("token", "key", "auth"):
        return True
    if words[-1] in ("token", "auth"):
        return True
    return words[-1] == "key" and len(words) > 1 and words[-2] in _KEY_QUALIFIERS


def _mixed_case_digits(text: str) -> bool:
    return (
        any(c.islower() for c in text)
        and any(c.isupper() for c in text)
        and any(c.isdigit() for c in text)
    )


def _looks_secret(value: str) -> bool:
    if _SECRET_PREFIX.match(value) or _CREDENTIAL_WORD.match(value):
        return True
    for segment in re.split(r"[/: ]", value):
        if len(segment) < 20 or _HEX_DIGEST.fullmatch(segment):
            continue
        # A long run of mixed-case letters and digits is an opaque token; shorter ones
        # only count when they have no separators, so "Llama-3.1-8B-Instruct" is fine.
        if _mixed_case_digits(segment) and (len(segment) >= 32 or segment.isalnum()):
            return True
    # base64-style secrets are split by "/" and "+" into short pieces: judge them whole.
    compact = re.sub(r"[/+=]", "", value)
    return len(compact) >= 24 and compact.isalnum() and _mixed_case_digits(compact)


def _is_unsafe_path(value: str) -> bool:
    if _DRIVE_PATH.match(value) or _PARENT_SEGMENT.search(value):
        return True
    segments = value.split("/")
    if len(segments) > 1:
        if segments[0].lower() in _OS_DIRECTORIES:
            return True
        last = segments[-1].lower()
        if last in _SECRET_FILE_NAMES or last.rsplit(".", 1)[-1] in _SECRET_FILE_EXTENSIONS:
            return True
    return any(seg.startswith(".") for seg in segments)  # hidden: .ssh, .aws, .env


def _bad_colon(value: str) -> bool:
    """True for a ``:`` that is not a model tag, version, hash prefix or time."""
    if ":" not in value or _HASH_PREFIX.fullmatch(value):
        return False
    if _URL_SCHEME.match(value):
        return True
    parts = value.split(":")
    if re.fullmatch(r"[0-9]{2,5}", parts[-1]):  # host:port (a single digit is a version suffix)
        return True
    return not all(_TAG.fullmatch(part) for part in parts[1:])


def _check_label(value: str) -> bool:
    """Whether ``value`` is an acceptable identity value (STRICT)."""
    if len(value) > _MAX_LABEL:
        return False
    if value == "" or _NUMBER.fullmatch(value):
        return True
    if not _LABEL_CHARS.fullmatch(value) or _looks_secret(value):
        return False
    if "://" in value or "//" in value or _bad_colon(value) or _is_unsafe_path(value):
        return False
    if _ENV_SECRET.fullmatch(value) and _ENV_SECRET_WORDS & set(value.split("_")):
        return False
    if " " in value:
        words = value.split(" ")
        if len(value) > _MAX_SPACED_LABEL or len(words) > _MAX_WORDS or "" in words:
            return False
        if {w.lower() for w in words} & _SECRET_LABEL_WORDS:
            return False
    return not value.endswith((" ", "/", ":"))


def check_evaluator_name(name: object) -> str:
    """``name`` if it is a legitimate evaluator name (STRICT), else ValueError."""
    if (
        not isinstance(name, str)
        or not _NAME.fullmatch(name)
        or name.endswith(" ")
        or "  " in name
        or _looks_secret(name)
    ):
        raise ValueError(
            "evaluator_name must be a short label (letters, digits and . _ + - and single "
            "spaces, at most 64 characters, starting with a letter or digit): no URLs, "
            "paths or credentials."
        )
    return name


def check_evaluator_identity(identity: object) -> dict[str, str]:
    """``identity`` if every entry is a legitimate provenance label (STRICT), else ValueError.

    Keys are lower_snake_case words that do not name a credential. Values are short
    labels: model ids such as ``meta-llama/Llama-3.1-8B-Instruct`` or
    ``vendor.model-20241022-v2:0``, versions, numbers (including
    negative ones), hex digests of either case, relative file names and short
    descriptive phrases. This is metadata about the evaluator, not a secrets store, and
    the checks are heuristics (see the section comment for what they cannot catch).
    The message names the offending key only when the key itself is acceptable, and
    never repeats a value.
    """
    if not isinstance(identity, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in identity.items()
    ):
        raise ValueError("evaluator_identity must be a dict of str to str.")
    if len(identity) > MAX_IDENTITY_ENTRIES:
        raise ValueError(f"evaluator_identity has more than {MAX_IDENTITY_ENTRIES} entries.")
    for index, (key, value) in enumerate(identity.items(), start=1):
        if not _KEY.fullmatch(key) or _is_secret_key(key):
            raise ValueError(
                f"evaluator_identity entry #{index}: keys must be lower_snake_case words "
                "that do not name a credential (secret, password, api_key, token, ...)."
            )
        if not _check_label(value):
            raise ValueError(
                f"evaluator_identity key '{key}': the value must be a short label "
                "(letters, digits and . _ + - : / , and single spaces, at most 128 "
                "characters): no URLs, paths, key=value pairs or credentials."
            )
    return dict(identity)


_VERSION_LABEL = re.compile(r"^[0-9][A-Za-z0-9.+_-]{0,31}$")


def check_version_label(value: object) -> str:
    """``value`` if it is a version label (STRICT): a digit, then letters, digits and
    ``. + _ -``, at most 32 characters (``0.1.0``, ``3.14.0``, ``1.2.3rc1``, ``0.1.0+g1a2b3c``).
    Used for ``harness_version`` and ``python_version``; a label, not free text."""
    if not isinstance(value, str) or not _VERSION_LABEL.fullmatch(value):
        raise ValueError(
            "harness_version and python_version must be version labels: a digit, then "
            "letters, digits and . + _ -, at most 32 characters (for example 3.14.0)."
        )
    return value


# STORED limits: generous, structural only.
_STORED_MAX_NAME = 256
_STORED_MAX_ENTRIES = 128
_STORED_MAX_KEY = 128
_STORED_MAX_VALUE = 512
_STORED_MAX_VERSION = 64


def has_unsafe_character(text: str) -> bool:
    """True if ``text`` has a control, format (bidi, zero-width), surrogate, private-use,
    unassigned or line/paragraph-separator character: anything a terminal might act on."""
    return any(
        unicodedata.category(c).startswith("C") or unicodedata.category(c) in ("Zl", "Zp")
        for c in text
    )


def printable(text: object) -> str:
    """``text`` with every unsafe character shown as a ``\\uXXXX`` escape, for display.

    Anything that is not a string (a malformed object) is replaced by a fixed
    placeholder, never shown."""
    if not isinstance(text, str):
        return "<invalid text withheld>"
    return "".join(
        f"\\u{ord(c):04x}" if has_unsafe_character(c) else c for c in text
    )


def check_stored_version(value: object) -> str:
    """Structural check of a version read from a stored file: bounded and printable."""
    if not isinstance(value, str) or len(value) > _STORED_MAX_VERSION or has_unsafe_character(value):
        raise ValueError(
            f"stored harness_version and python_version must be printable strings of at "
            f"most {_STORED_MAX_VERSION} characters."
        )
    return value


def check_stored_name(name: object) -> str:
    """Structural check of a name read from a stored file: non-empty, bounded, printable."""
    if (
        not isinstance(name, str)
        or not name.strip()
        or len(name) > _STORED_MAX_NAME
        or has_unsafe_character(name)
    ):
        raise ValueError(
            f"stored evaluator_name must be a non-empty printable string of at most "
            f"{_STORED_MAX_NAME} characters."
        )
    return name


def check_stored_identity(identity: object) -> dict[str, str]:
    """Structural check of an identity read from a stored file (no style rules)."""
    if not isinstance(identity, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in identity.items()
    ):
        raise ValueError("stored evaluator_identity must be a dict of str to str.")
    if len(identity) > _STORED_MAX_ENTRIES:
        raise ValueError(f"stored evaluator_identity has more than {_STORED_MAX_ENTRIES} entries.")
    for k, v in identity.items():
        if (
            not k
            or len(k) > _STORED_MAX_KEY
            or len(v) > _STORED_MAX_VALUE
            or has_unsafe_character(k + v)
        ):
            raise ValueError(
                "stored evaluator_identity entries must be printable, with keys of 1-"
                f"{_STORED_MAX_KEY} and values of at most {_STORED_MAX_VALUE} characters."
            )
    return dict(identity)


def evaluator_name(evaluator: Evaluator) -> str:
    name = getattr(evaluator, "name", None)
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Evaluator must have a non-empty string 'name' attribute.")
    return check_evaluator_name(name)


def evaluator_identity(evaluator: Evaluator) -> dict[str, str]:
    """What makes this evaluator's scores comparable: model, prompt, rubric, settings.

    Optional: evaluators without an ``identity`` mapping are compared by name only.
    Entries must pass ``check_evaluator_identity``; nothing is stored silently.
    """
    identity = getattr(evaluator, "identity", None)
    if identity is None:
        return {}
    try:
        return check_evaluator_identity(identity)
    except ValueError as exc:
        raise ValueError(f"Evaluator '{evaluator_name(evaluator)}': {exc}") from None


# --- Experiment metadata -----------------------------------------------------

SCHEMA_VERSION = 1


class ExperimentConfig(BaseModel):
    """What a calibration was measured on. Stored inside the calibration file.

    Every string in it is provenance, not a secrets store: the evaluator name and
    identity follow the label rules above, and the two versions are bounded labels.
    """

    # Validation errors must not echo the offending input: it may be a credential.
    model_config = ConfigDict(hide_input_in_errors=True)

    schema_version: int = Field(ge=1, strict=True)  # required: a file must say what it is
    # Provenance only; never compared.
    harness_version: str
    python_version: str
    # Compared.
    evaluator_name: str
    evaluator_identity: dict[str, str] = Field(default_factory=dict)
    k_runs_per_answer: int = Field(ge=2, strict=True)
    n_reference_answers: int = Field(ge=1, strict=True)
    # "v<N>:" + lowercase SHA-256 hex; the version tag names the fingerprint algorithm.
    dataset_fingerprint: str = Field(pattern=r"^v[0-9]+:[0-9a-f]{64}$")
    criteria: list[str]
    # Base --seed. None when not applicable (unseedable evaluator) or not supplied.
    # Compared only when the caller asks for exact reproduction.
    # strict: JSON `true` must not load as seed 1.
    seed: int | None = Field(default=None, ge=0, strict=True)

    @model_validator(mode="after")
    def _check(self, info: ValidationInfo) -> "ExperimentConfig":
        if self.schema_version > SCHEMA_VERSION:
            raise ValueError(
                f"experiment schema_version {self.schema_version} was written by a newer "
                f"harness (this one supports up to {SCHEMA_VERSION})."
            )
        if info.context is _STORED_LOAD:
            check_stored_name(self.evaluator_name)  # an earlier file: structure only
            check_stored_identity(self.evaluator_identity)
            check_stored_version(self.harness_version)
            check_stored_version(self.python_version)
        else:
            validate_experiment_strict(self)
        return self


class CalibrationIncompatible(ValueError):
    """The saved calibration does not match the requested experiment."""

    def __init__(self, mismatches: list[str]) -> None:
        self.mismatches = mismatches
        super().__init__(
            "Calibration is incompatible with this run:\n"
            + "\n".join(f"  - {m}" for m in mismatches)
        )


def build_experiment_config(
    evaluator: Evaluator,
    answers: Iterable[Answer],
    k_runs: int,
    seed: int | None = None,
) -> ExperimentConfig:
    """The config a calibration of ``evaluator`` on ``answers`` would have.

    Makes no evaluator calls. The seed is kept only for evaluators that declare
    ``seedable = True`` (the live evaluator cannot be seeded).
    """
    answer_list = list(answers)
    if seed is not None:
        validate_seed(seed)
    return ExperimentConfig(
        schema_version=SCHEMA_VERSION,
        harness_version=__version__,
        python_version=platform.python_version(),
        evaluator_name=evaluator_name(evaluator),
        evaluator_identity=evaluator_identity(evaluator),
        k_runs_per_answer=k_runs,
        n_reference_answers=len(answer_list),
        dataset_fingerprint=dataset_fingerprint(answer_list),
        criteria=list(ALL_CRITERIA),
        seed=seed if getattr(evaluator, "seedable", False) is True else None,
    )


def validate_experiment_strict(experiment: "ExperimentConfig") -> None:
    """Raise ValueError unless ``experiment`` passes the STRICT rules (for writes).

    A config loaded from an earlier file may pass load but not this; it must be
    rebuilt (recalibrated) before it can be written again.
    """
    check_evaluator_name(experiment.evaluator_name)
    check_evaluator_identity(experiment.evaluator_identity)
    check_version_label(experiment.harness_version)
    check_version_label(experiment.python_version)


def _malformed_fields(config: ExperimentConfig) -> list[str]:
    """Names of fields whose type is wrong, for a config that bypassed validation."""

    def is_int(v: object) -> bool:
        return isinstance(v, int) and not isinstance(v, bool)

    identity = getattr(config, "evaluator_identity", None)
    criteria = getattr(config, "criteria", None)
    seed = getattr(config, "seed", None)
    checks = {
        "evaluator_name": isinstance(getattr(config, "evaluator_name", None), str),
        "evaluator_identity": isinstance(identity, dict)
        and all(isinstance(k, str) and isinstance(v, str) for k, v in identity.items()),
        "criteria": isinstance(criteria, list) and all(isinstance(c, str) for c in criteria),
        "k_runs_per_answer": is_int(getattr(config, "k_runs_per_answer", None)),
        "n_reference_answers": is_int(getattr(config, "n_reference_answers", None)),
        "dataset_fingerprint": isinstance(getattr(config, "dataset_fingerprint", None), str),
        "seed": seed is None or is_int(seed),
    }
    return [name for name, ok in checks.items() if not ok]


def check_compatibility(
    stored: ExperimentConfig | None,
    requested: ExperimentConfig,
    *,
    compare_seed: bool = False,
) -> list[str]:
    """Every way ``stored`` differs from ``requested``; empty means compatible.

    ``stored`` is None for a legacy calibration file, which cannot be verified.
    Versions are not compared. The seed is compared only if ``compare_seed`` and the
    requested config has one (i.e. the user asked for exact reproduction).
    """
    if stored is None:
        return [
            "calibration file has no experiment metadata (written by an older version), "
            "so its evaluator, K, N and dataset cannot be verified"
        ]
    malformed = _malformed_fields(stored)
    if malformed:
        # An object built without validation: name the broken fields (fixed vocabulary),
        # never their contents.
        return [
            "calibration experiment metadata is malformed (" + ", ".join(malformed)
            + ") and cannot be verified"
        ]

    def show(value: object) -> str:
        return "<absent>" if value is None else repr(value)

    def withheld(value: object) -> str:
        # Stored text is never printed, even if it would pass today's rules: a name,
        # key or value read from a file is arbitrary. Only the requested side (built by
        # this run) and structurally typed fields (numbers, hashes, criteria) are shown.
        return "<absent>" if value is None else "<withheld>"

    mismatches: list[str] = []

    def compare(field: str, saved: object, wanted: object, show_saved=show) -> None:
        if saved != wanted:
            mismatches.append(f"{field}: calibration has {show_saved(saved)}, this run has {show(wanted)}")

    compare("evaluator_name", stored.evaluator_name, requested.evaluator_name, withheld)
    stored_only = 0
    for key in sorted(set(stored.evaluator_identity) | set(requested.evaluator_identity)):
        if key in requested.evaluator_identity:
            label = key  # this run's own key
        else:
            stored_only += 1
            label = f"<stored key #{stored_only} withheld>"
        compare(
            f"evaluator_identity.{label}",
            stored.evaluator_identity.get(key),
            requested.evaluator_identity.get(key),
            withheld,
        )
    compare("k_runs_per_answer", stored.k_runs_per_answer, requested.k_runs_per_answer)
    compare("n_reference_answers", stored.n_reference_answers, requested.n_reference_answers)
    compare("dataset_fingerprint", stored.dataset_fingerprint, requested.dataset_fingerprint)
    compare(
        "criteria", stored.criteria, requested.criteria,
        lambda v: repr(v) if all(c in ALL_CRITERIA for c in v) else "<criteria withheld>",
    )
    if compare_seed and requested.seed is not None:
        compare("seed", stored.seed, requested.seed)
    return mismatches
