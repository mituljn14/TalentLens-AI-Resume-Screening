"""
Resume Parser - LangFlow Custom Component
Node 1 of resume_screening_flow

Accepts multiple PDF/TXT resume files, extracts raw text,
computes SHA-256 hashes, and returns a list of parsed resume dicts.
"""
import io
import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

# ─── Standalone functions (used by LangFlow node + tests) ─────────────────────

def compute_file_hash(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def parse_txt(content: bytes, filename: str) -> str:
    for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        try:
            return content.decode(enc)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")


def parse_pdf(content: bytes, filename: str) -> str:
    try:
        import pdfplumber
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            pages_text = []
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    pages_text.append(text)
            return "\n".join(pages_text)
    except Exception as e:
        logger.error(f"pdfplumber failed for '{filename}': {e}")
        return ""


def parse_resume(filename: str, content: bytes) -> Dict[str, Any]:
    """Parse a single resume file. Returns structured dict."""
    result = {
        "filename": filename,
        "raw_text": "",
        "file_hash": compute_file_hash(content),
        "extension": Path(filename).suffix.lower().lstrip("."),
        "error": None,
    }

    if not content:
        result["error"] = "Empty file"
        return result

    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        result["raw_text"] = parse_pdf(content, filename)
        if not result["raw_text"].strip():
            result["error"] = "PDF produced no extractable text (may be scanned/image-based)"
    elif ext == ".txt":
        result["raw_text"] = parse_txt(content, filename)
        if not result["raw_text"].strip():
            result["error"] = "Empty text file"
    else:
        result["error"] = f"Unsupported file type: '{ext}'. Only PDF and TXT are supported."

    return result


# ─── LangFlow Component Class ──────────────────────────────────────────────────

try:
    from lfx.custom import Component
    from lfx.io import FileInput, Output
    from lfx.schema import Data

    class ResumeParserComponent(Component):
        display_name = "Resume Parser"
        description = "Parses PDF and TXT resume files into structured text objects."
        icon = "file-text"
        name = "ResumeParserComponent"

        inputs = [
            FileInput(
                name="resume_files",
                display_name="Resume Files (PDF/TXT)",
                required=True,
                is_list=True,
                file_types=["pdf", "txt"],
                info="Upload one or more PDF or TXT resume files.",
            ),
        ]

        outputs = [
            Output(
                display_name="Parsed Resumes",
                name="parsed_resumes",
                method="parse_all_resumes",
            ),
        ]

        def parse_all_resumes(self) -> Data:
            results = []
            file_paths = self.resume_files
            if not isinstance(file_paths, list):
                file_paths = [file_paths]

            for file_path in file_paths:
                try:
                    path = Path(file_path)
                    content = path.read_bytes()
                    parsed = parse_resume(path.name, content)
                    results.append(parsed)
                except Exception as e:
                    results.append({
                        "filename": str(file_path),
                        "raw_text": "",
                        "file_hash": "",
                        "extension": "",
                        "error": str(e),
                    })

            self.status = f"Parsed {len(results)} resume(s)"
            return Data(data={"parsed_resumes": results})

except ImportError:
    # LangFlow not installed — component functions still usable directly
    pass
