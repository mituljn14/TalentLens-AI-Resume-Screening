"""
Resume input flow: turns any uploaded file into a ParsedResume for screening.

    .txt / .md            -> decoded text                (input_source="text")
    .docx                 -> paragraphs + tables         (input_source="docx")
    .pdf with text layer  -> pdfplumber text             (input_source="pdf_text")
    .pdf without text     -> OCR Agent on rendered pages (input_source="ocr_pdf")
    image (.png/.jpg/...) -> OCR Agent                   (input_source="ocr_image")

The OCR Agent returns raw text only; the screening agent's section detector and
information extractor turn that text into candidate fields afterwards.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

from core.legacy.resume_parser import compute_file_hash, parse_resume
from integration.ocr_agent import IMAGE_EXTENSIONS, run_ocr

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"} | IMAGE_EXTENSIONS

# A PDF whose text layer has fewer characters than this is treated as scanned.
MIN_PDF_TEXT_CHARS = 50


def _docx_text(content: bytes) -> str:
    """Text of a Word resume: paragraphs, then table cells (common in resume templates)."""
    import io
    import docx  # python-docx

    doc = docx.Document(io.BytesIO(content))
    lines = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        for row in table.rows:
            seen = []
            for cell in row.cells:  # merged cells repeat; keep each once
                if cell.text not in seen:
                    seen.append(cell.text)
            lines.extend(seen)
    return "\n".join(lines)


def load_resume(filename: str, content: bytes) -> Dict[str, Any]:
    ext = Path(filename).suffix.lower()

    if ext in (".md", ".docx"):
        result = {
            "filename": filename,
            "raw_text": "",
            "file_hash": compute_file_hash(content),
            "extension": ext.lstrip("."),
            "error": None if content else "Empty file",
            "input_source": "docx" if ext == ".docx" else "text",
            "ocr": None,
        }
        if content:
            try:
                result["raw_text"] = _docx_text(content) if ext == ".docx" else parse_resume("x.txt", content)["raw_text"]
            except Exception as exc:
                result["error"] = f"Could not read {ext} file: {exc}"
            if not result["error"] and not result["raw_text"].strip():
                result["error"] = "No text found in file"
        return result

    if ext in IMAGE_EXTENSIONS:
        result: Dict[str, Any] = {
            "filename": filename,
            "raw_text": "",
            "file_hash": compute_file_hash(content),
            "extension": ext.lstrip("."),
            "error": None if content else "Empty file",
        }
        if content:
            _apply_ocr(result, content, filename, source="ocr_image")
        return result

    result = parse_resume(filename, content)
    result["input_source"] = "pdf_text" if ext == ".pdf" else "text"
    result["ocr"] = None

    if ext == ".pdf" and content and len(result["raw_text"].strip()) < MIN_PDF_TEXT_CHARS:
        logger.info(f"'{filename}' has no usable text layer; sending to OCR Agent.")
        _apply_ocr(result, content, filename, source="ocr_pdf")
    return result


def _apply_ocr(result: Dict[str, Any], content: bytes, filename: str, source: str) -> None:
    ocr = run_ocr(content, filename)
    result["input_source"] = source
    result["ocr"] = ocr
    if ocr["error"]:
        result["raw_text"] = result.get("raw_text") or ""
        result["error"] = ocr["error"]
    else:
        result["raw_text"] = ocr["text"]
        result["error"] = None
