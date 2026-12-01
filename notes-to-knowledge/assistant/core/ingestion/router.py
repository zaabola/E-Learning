"""Upload router: detects a file's kind from its content and applies the upload limits.

`detect()` only says what the file is. `route()` also enforces `upload.max_file_mb` and
`upload.allowed_kinds`, and gives a message for the student when the file is refused.
"""

import codecs
import logging
import unicodedata
from pathlib import PurePath
from typing import Literal

import filetype
from charset_normalizer import from_bytes
from pydantic import BaseModel

from assistant.core.config import get_settings

log = logging.getLogger(__name__)

Kind = Literal["pdf", "image", "audio", "text", "markdown", "docx", "pptx"]

MARKDOWN_EXTS = {".md", ".markdown"}
OFFICE_EXTS: dict[str, Kind] = {".docx": "docx", ".pptx": "pptx"}
# filetype may report a zip-based Office file as plain zip or as one of its own Office types.
ZIP_LIKE = {"zip", "docx", "pptx", "xlsx", "odt", "odp", "ods", "epub"}
# Longest BOM first: the UTF-32 LE BOM starts with the UTF-16 LE BOM.
BOMS: list[tuple[bytes, str]] = [
    (codecs.BOM_UTF32_LE, "utf-32"), (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"), (codecs.BOM_UTF16_BE, "utf-16"),
]
ALLOWED_CONTROL = {"\t", "\n", "\r", "\f"}

LABELS: dict[str, str] = {"pdf": "PDF", "text": "texte", "markdown": "Markdown", "image": "images",
                          "audio": "audio", "docx": "Word (.docx)", "pptx": "PowerPoint (.pptx)"}
SOON: dict[str, str] = {
    "audio": "Les fichiers audio seront pris en charge bientôt.",
    "image": "Les images seront prises en charge bientôt.",
    "docx": "Les documents Word (.docx) seront pris en charge bientôt.",
    "pptx": "Les présentations PowerPoint (.pptx) seront prises en charge bientôt.",
}


class RouteResult(BaseModel):
    kind: Kind | None
    reason: str | None = None       # set when the file is refused (French, shown to the student)

    @property
    def accepted(self) -> bool:
        return self.reason is None


def _ext(filename: str) -> str:
    return PurePath(filename).suffix.lower()


def decode_text(data: bytes) -> str | None:
    """Decode `data` as text, or return None if it looks binary."""
    for bom, encoding in BOMS:
        if data.startswith(bom):
            try:
                text = data.decode(encoding)
            except UnicodeDecodeError:
                return None
            break
    else:
        if b"\x00" in data:          # no BOM: a NUL byte means binary
            return None
        best = from_bytes(data).best()
        if best is None:
            return None
        text = str(best)
    if not text:
        return None
    control = sum(1 for ch in text if ch not in ALLOWED_CONTROL and unicodedata.category(ch) == "Cc")
    if control / len(text) > get_settings().section("upload").get("max_control_ratio", 0.05):
        return None
    return text


def detect(filename: str, data: bytes) -> Kind | None:
    """1) filetype.guess for binary formats (pdf, images, audio; zip-based Office files: the extension decides)
       2) if no binary match: decode as text; .md/.markdown → 'markdown', else 'text'
       3) None → unsupported. The content wins over the extension (except docx/pptx)."""
    guess = filetype.guess(data)
    if guess is not None:
        if guess.extension == "pdf":
            return "pdf"
        if guess.mime.startswith("image/"):
            return "image"
        if guess.mime.startswith("audio/"):
            return "audio"
        if guess.extension in ZIP_LIKE:
            return OFFICE_EXTS.get(_ext(filename))
        return None                  # another binary format (video, archive, executable, ...)
    if decode_text(data) is None:
        return None
    return "markdown" if _ext(filename) in MARKDOWN_EXTS else "text"


def _mb(n_bytes: float) -> str:
    return f"{n_bytes / (1024 * 1024):.1f}".replace(".", ",").removesuffix(",0")


def route(filename: str, data: bytes) -> RouteResult:
    """Detect the kind and apply the upload rules. `reason` explains a refusal."""
    cfg = get_settings().section("upload")
    if not data:
        return RouteResult(kind=None, reason="Le fichier est vide.")
    max_mb = cfg.get("max_file_mb", 100)
    if len(data) > max_mb * 1024 * 1024:
        return RouteResult(kind=None, reason=f"Le fichier fait {_mb(len(data))} Mo ; la limite est de {max_mb} Mo.")
    kind = detect(filename, data)
    if kind is None:
        accepted = ", ".join(LABELS.get(k, k) for k in cfg.get("allowed_kinds", []))
        return RouteResult(kind=None, reason=f"Type de fichier non reconnu. Formats acceptés : {accepted}.")
    if kind not in cfg.get("allowed_kinds", []):
        return RouteResult(kind=kind, reason=SOON.get(kind, f"Les fichiers de type {kind} ne sont pas acceptés."))
    return RouteResult(kind=kind)
