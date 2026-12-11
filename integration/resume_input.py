"""
Resume input flow: turns any uploaded file into a ParsedResume for screening.

    .txt                  -> decoded text                (input_source="text")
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

SUPPORTED_EXTENSIONS = {".pdf", ".txt"} | IMAGE_EXTENSIONS

# A PDF whose text layer has fewer characters than this is treated as scanned.
MIN_PDF_TEXT_CHARS = 50


def load_resume(filename: str, content: bytes) -> Dict[str, Any]:
    ext = Path(filename).suffix.lower()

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
