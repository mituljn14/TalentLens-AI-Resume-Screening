"""
OCR integration for scanned / image-based resumes.

The resume input flow calls :func:`run_ocr` whenever a file cannot be read as
text (an image upload, or a PDF without an embedded text layer). The result
always follows ``integration.contracts.OCRResult``.

Which OCR engine runs
---------------------
1. If the environment variable ``OCR_AGENT_MODULE`` names an importable module,
   its ``extract_text(content: bytes, filename: str)`` function is used. It may
   return a ``str`` or an OCRResult-shaped ``dict``.
2. Otherwise Vishwesh's OCR Agent (``ocr_agent_v2/ocr_agent``, class
   ``OCRAgent``) is used when its package is present. Its result
   (``status, raw_text, average_confidence, page_count, warnings, error``) is
   mapped onto OCRResult. Set ``OCR_ENGINE=builtin`` to skip it.
3. Otherwise the built-in Tesseract path below runs (pytesseract + Pillow,
   with grayscale / upscale / contrast / denoise / deskew preprocessing).
4. If Tesseract is not installed, an OCRResult with ``error`` set is returned
   and the pipeline continues; the candidate is reported as unreadable.

The OCR step only returns raw text. Parsing it into fields is done downstream
by the screening agent's section detector and information extractor.
"""
from __future__ import annotations

import importlib
import io
import logging
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

_WINDOWS_TESSERACT_PATHS = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
)

_tesseract_checked = False
_tesseract_ok = False


VISHWESH_DIR = Path(__file__).resolve().parent.parent / "ocr_agent_v2"
_vishwesh_agent = None
_vishwesh_checked = False


def vishwesh_agent():
    """Return a cached ``OCRAgent`` from Vishwesh's package, or None if unavailable."""
    global _vishwesh_agent, _vishwesh_checked
    if _vishwesh_checked:
        return _vishwesh_agent
    _vishwesh_checked = True
    if os.getenv("OCR_ENGINE", "").strip().lower() == "builtin":
        return None
    import sys
    if VISHWESH_DIR.is_dir() and str(VISHWESH_DIR) not in sys.path:
        sys.path.insert(0, str(VISHWESH_DIR))
    try:
        from ocr_agent import OCRAgent  # Vishwesh's package (top-level name, not this module)
        _vishwesh_agent = OCRAgent(tesseract_cmd=os.getenv("TESSERACT_CMD") or None)
    except Exception as exc:
        logger.warning(f"Vishwesh's OCR Agent not available ({exc}); using built-in Tesseract OCR.")
        _vishwesh_agent = None
    return _vishwesh_agent


def _from_vishwesh(out: Dict[str, Any]) -> Dict[str, Any]:
    """Map Vishwesh's OCR result schema onto OCRResult."""
    ok = out.get("status") == "success" and (out.get("raw_text") or "").strip()
    conf = out.get("average_confidence")
    result = _result(
        text=(out.get("raw_text") or "") if ok else "",
        confidence=float(conf) if isinstance(conf, (int, float)) else None,
        pages=int(out.get("page_count") or 0),
        engine="vishwesh_ocr_agent",
        error=None if ok else (out.get("error") or "OCR found no readable text"),
    )
    result["warnings"] = list(out.get("warnings") or [])
    return result


def _result(text: str = "", confidence: Optional[float] = None, pages: int = 0,
            engine: str = "none", error: Optional[str] = None) -> Dict[str, Any]:
    return {"text": text, "confidence": confidence, "pages": pages, "engine": engine, "error": error}


# ─── Engine availability ──────────────────────────────────────────────────────

def tesseract_available() -> bool:
    """True if pytesseract is importable and a tesseract binary can be found."""
    global _tesseract_checked, _tesseract_ok
    if _tesseract_checked:
        return _tesseract_ok
    _tesseract_checked = True
    try:
        import pytesseract
    except ImportError:
        logger.warning("pytesseract not installed; OCR disabled.")
        return False

    cmd = os.getenv("TESSERACT_CMD")
    if not cmd:
        cmd = shutil.which("tesseract")
    if not cmd:
        cmd = next((p for p in _WINDOWS_TESSERACT_PATHS if Path(p).exists()), None)
    if not cmd:
        logger.warning("Tesseract binary not found; set TESSERACT_CMD or install Tesseract.")
        return False
    pytesseract.pytesseract.tesseract_cmd = cmd
    try:
        pytesseract.get_tesseract_version()
    except Exception as exc:  # pragma: no cover - depends on local install
        logger.warning(f"Tesseract at '{cmd}' is not usable: {exc}")
        return False
    _tesseract_ok = True
    return True


def ocr_status() -> Dict[str, Any]:
    """Status summary used by the /api/health endpoint."""
    external = os.getenv("OCR_AGENT_MODULE")
    return {
        "external_module": external or None,
        "vishwesh_agent": "ok" if vishwesh_agent() is not None else "not_available",
        "tesseract": "ok" if tesseract_available() else "not_available",
    }


# ─── Input conversion ─────────────────────────────────────────────────────────

def _load_images(content: bytes, filename: str) -> List["Image.Image"]:  # noqa: F821
    """Turn an image file or a (scanned) PDF into a list of PIL page images."""
    from PIL import Image, ImageSequence

    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(content)
        try:
            # 300 DPI rendering (PDF user space is 72 DPI)
            return [pdf[i].render(scale=300 / 72).to_pil() for i in range(len(pdf))]
        finally:
            pdf.close()

    img = Image.open(io.BytesIO(content))
    return [frame.copy() for frame in ImageSequence.Iterator(img)]  # multi-page TIFF support


def preprocess_image(img: "Image.Image") -> "Image.Image":  # noqa: F821
    """Grayscale, upscale small scans, normalise contrast and remove speckle noise."""
    from PIL import ImageFilter, ImageOps

    img = ImageOps.exif_transpose(img)
    if img.mode not in ("L", "RGB"):
        img = img.convert("RGB")
    img = ImageOps.grayscale(img)

    # Tesseract works best around 30px capital height; upscale small images.
    if img.width < 1600:
        factor = 1600 / img.width
        img = img.resize((int(img.width * factor), int(img.height * factor)))

    img = ImageOps.autocontrast(img, cutoff=1)
    img = img.filter(ImageFilter.MedianFilter(size=3))
    return img


def _deskew(img: "Image.Image") -> "Image.Image":  # noqa: F821
    """Rotate the page upright using Tesseract's orientation detection, if available."""
    import pytesseract

    try:
        osd = pytesseract.image_to_osd(img, output_type=pytesseract.Output.DICT)
        rotate = int(osd.get("rotate", 0))
        if rotate:
            img = img.rotate(-rotate, expand=True, fillcolor=255)
    except Exception:
        pass  # OSD data missing or too little text: keep image as is

    # Small-angle skew: try a few angles and keep the one with highest confidence.
    best_img, best_conf = img, _mean_confidence(img)
    for angle in (-3, -1.5, 1.5, 3):
        if best_conf >= 85:
            break
        candidate = img.rotate(angle, expand=True, fillcolor=255)
        conf = _mean_confidence(candidate)
        if conf > best_conf + 2:
            best_img, best_conf = candidate, conf
    return best_img


def _mean_confidence(img: "Image.Image") -> float:  # noqa: F821
    import pytesseract

    data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT, config="--psm 6")
    confs = [float(c) for c, w in zip(data["conf"], data["text"]) if w.strip() and float(c) >= 0]
    return sum(confs) / len(confs) if confs else 0.0


# ─── OCR engines ──────────────────────────────────────────────────────────────

def _run_external(module_name: str, content: bytes, filename: str) -> Dict[str, Any]:
    module = importlib.import_module(module_name)
    out = module.extract_text(content, filename)
    engine = f"external:{module_name}"
    if isinstance(out, str):
        return _result(text=out, pages=1, engine=engine,
                       error=None if out.strip() else "OCR returned no text")
    if isinstance(out, dict):
        merged = _result(engine=engine)
        merged.update({k: out[k] for k in merged if k in out})
        merged["engine"] = engine
        return merged
    raise TypeError(f"{module_name}.extract_text returned {type(out).__name__}, expected str or dict")


def _run_tesseract(content: bytes, filename: str) -> Dict[str, Any]:
    import pytesseract

    lang = os.getenv("TESSERACT_LANG", "eng")
    pages = _load_images(content, filename)
    texts: List[str] = []
    confs: List[float] = []
    for page in pages:
        img = _deskew(preprocess_image(page))
        data = pytesseract.image_to_data(
            img, lang=lang, output_type=pytesseract.Output.DICT, config="--psm 4"
        )
        # Rebuild text line by line from the word boxes so layout is preserved.
        lines: Dict[tuple, List[str]] = {}
        for i, word in enumerate(data["text"]):
            if not word.strip():
                continue
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            lines.setdefault(key, []).append(word)
            conf = float(data["conf"][i])
            if conf >= 0:
                confs.append(conf)
        texts.append("\n".join(" ".join(ws) for _, ws in sorted(lines.items())))

    text = "\n\n".join(t for t in texts if t.strip())
    confidence = round(sum(confs) / len(confs), 2) if confs else None
    return _result(
        text=text,
        confidence=confidence,
        pages=len(pages),
        engine="tesseract",
        error=None if text.strip() else "OCR found no readable text",
    )


def run_ocr(content: bytes, filename: str) -> Dict[str, Any]:
    """Extract raw text from a scanned / image-based resume. Never raises."""
    external = os.getenv("OCR_AGENT_MODULE")
    try:
        if external:
            return _run_external(external, content, filename)
        agent = vishwesh_agent()
        if agent is not None:
            return _from_vishwesh(agent.extract_from_bytes(content, file_name=filename))
        if not tesseract_available():
            return _result(error="OCR unavailable: Tesseract is not installed (set TESSERACT_CMD)")
        return _run_tesseract(content, filename)
    except Exception as exc:
        logger.exception(f"OCR failed for '{filename}'")
        return _result(engine=f"external:{external}" if external else ("vishwesh_ocr_agent" if _vishwesh_agent else "tesseract"),
                       error=f"OCR failed: {exc}")
