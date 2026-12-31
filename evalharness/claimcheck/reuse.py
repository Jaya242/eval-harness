"""Reuse the claim set from an earlier run, so a new model is compared on identical claims.

Rewording is not deterministic, so two separate runs would otherwise use different claims.
The file is read as untrusted input: size, structure and every field are checked.
"""
from __future__ import annotations

import json
from pathlib import Path

from evalharness.claimcheck.claims import CONTRADICTED, SUPPORTED, Claim

MAX_BYTES = 5 * 1024 * 1024
MAX_CLAIMS = 200
MAX_TEXT = 2000


class ReuseError(ValueError):
    """The results file cannot supply claims. The message is safe to show."""


def _text(entry: dict, key: str, required: bool = True) -> str | None:
    value = entry.get(key)
    if value is None and not required:
        return None
    if not isinstance(value, str) or not value.strip() or len(value) > MAX_TEXT:
        raise ReuseError(f"A claim in the file has a missing or invalid '{key}'.")
    return value


def load_claims(path: Path, expected_fingerprint: str) -> tuple[list[Claim], dict | None]:
    """(claims, claim_style) from an earlier verify_results.json made from the same paper text."""
    if not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ReuseError("The claims file was not found or is too large.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ReuseError("The claims file is not valid JSON.") from None
    if not isinstance(data, dict) or data.get("tool") != "evalguard-claimcheck":
        raise ReuseError("That is not a verify_results.json file.")
    paper = data.get("paper")
    if not isinstance(paper, dict) or paper.get("fingerprint") != expected_fingerprint:
        raise ReuseError("That results file was made from a different paper (or a different --max-chars).")
    raw = data.get("claims")
    if not isinstance(raw, list) or not raw or len(raw) > MAX_CLAIMS:
        raise ReuseError("The claims file has no usable claim list.")
    claims, seen = [], set()
    for entry in raw:
        if not isinstance(entry, dict):
            raise ReuseError("A claim in the file is malformed.")
        claim = Claim(
            id=_text(entry, "id"), pair_id=_text(entry, "pair_id"), text=_text(entry, "text"),
            label=_text(entry, "label"), kind=_text(entry, "kind"), plain=_text(entry, "plain", required=False),
        )
        if claim.label not in (SUPPORTED, CONTRADICTED) or claim.id in seen:
            raise ReuseError("A claim in the file has an unknown label or a repeated id.")
        seen.add(claim.id)
        claims.append(claim)
    style = data.get("claim_style")
    return claims, style if isinstance(style, dict) else None
