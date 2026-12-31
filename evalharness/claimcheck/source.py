"""Read a paper (PDF or plain text) into one normalised string."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

MAX_FILE_BYTES = 25 * 1024 * 1024


class PaperError(ValueError):
    """The paper could not be read. The message is safe to show."""


def normalise(text: str) -> str:
    """Join words hyphenated across lines, then collapse all whitespace to single spaces."""
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()


def load_paper(path: Path) -> str:
    if not path.is_file():
        raise PaperError(f"Paper not found: {path.name}")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise PaperError(f"{path.name} is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.")
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            raise PaperError("Reading PDFs needs pypdf: pip install 'evalharness[claims]'") from None
        try:
            reader = PdfReader(str(path))
            if reader.is_encrypted:
                raise PaperError(f"{path.name} is password-protected.")
            raw = "\n".join((page.extract_text() or "") for page in reader.pages)
        except PaperError:
            raise
        except Exception as exc:
            raise PaperError(f"{path.name} could not be read as a PDF ({type(exc).__name__}).") from None
    elif suffix in (".txt", ".md"):
        try:
            raw = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            raise PaperError(f"{path.name} is not valid UTF-8 text.") from None
    else:
        raise PaperError("The paper must be a .pdf, .txt or .md file.")
    text = normalise(raw)
    if len(text) < 200:
        raise PaperError(
            f"Almost no text could be read from {path.name} (a scanned PDF has no text layer)."
        )
    return text


def strip_references(text: str) -> str:
    """Drop the reference list: everything from the last "References" heading in the second half.

    Bibliography entries make poor claims, and the models do not need them."""
    cut = text.rfind(" References ")
    return text[:cut].rstrip() if cut > len(text) // 2 else text


def truncate_at_sentence(text: str, max_chars: int) -> tuple[str, bool]:
    """Cut ``text`` to at most ``max_chars``, at the last sentence end if there is one."""
    if len(text) <= max_chars:
        return text, False
    cut = text[:max_chars]
    end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
    if end > max_chars // 2:
        cut = cut[: end + 1]
    return cut, True


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
