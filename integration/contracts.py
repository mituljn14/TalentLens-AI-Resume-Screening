"""
Agreed input/output formats between the TalentLens agents.

Every handoff in the pipeline is described here and checked by a validator.
The validators return a list of problems (empty list == valid) instead of
raising, so the pipeline can log problems and keep going, while the tests and
the evaluation harness can assert on them.

Handoffs
--------
1. OCR Agent  -> Resume input flow           : OCRResult
2. Resume input flow -> Screening Agent      : ParsedResume
3. Screening Agent -> Interview Agent        : ScreenedCandidate (+ processed JD)
4. Interview Agent -> Final output / UI      : InterviewQuestions
5. Final output -> API / UI / database       : FinalCandidate
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict


# ─── 1. OCR Agent output ──────────────────────────────────────────────────────

class OCRResult(TypedDict):
    text: str                    # raw extracted text (NOT parsed into fields)
    confidence: Optional[float]  # mean word confidence 0-100, None if unknown
    pages: int                   # number of pages / images processed
    engine: str                  # e.g. "tesseract", "external:<module>", "none"
    error: Optional[str]         # None on success


# ─── 2. Parsed resume (input to the screening agent) ──────────────────────────

class ParsedResume(TypedDict, total=False):
    filename: str
    raw_text: str
    file_hash: str
    extension: str
    error: Optional[str]
    input_source: str            # "text" | "pdf_text" | "ocr_image" | "ocr_pdf"
    ocr: Optional[OCRResult]


# ─── 4. Interview Agent output ────────────────────────────────────────────────

INTERVIEW_CATEGORIES = ("technical", "hr_behavioral", "project_experience", "skill_gap")


class InterviewQuestions(TypedDict):
    technical: List[str]
    hr_behavioral: List[str]
    project_experience: List[str]
    skill_gap: List[str]
    source: str                  # "ollama" | "template" | "external:<module>"


SCORE_KEYS = ("semantic", "required_skills", "preferred_skills", "experience", "final")
SKILL_KEYS = ("all", "matched_required", "missing_required", "matched_preferred", "missing_preferred")


# ─── Validators ───────────────────────────────────────────────────────────────

def validate_ocr_result(result: Any) -> List[str]:
    problems: List[str] = []
    if not isinstance(result, dict):
        return [f"OCR result must be a dict, got {type(result).__name__}"]
    for key, typ in (("text", str), ("pages", int), ("engine", str)):
        if not isinstance(result.get(key), typ):
            problems.append(f"OCR result field '{key}' must be {typ.__name__}")
    conf = result.get("confidence")
    if conf is not None and not (isinstance(conf, (int, float)) and 0 <= conf <= 100):
        problems.append("OCR confidence must be None or a number in [0, 100]")
    if result.get("error") is None and not (result.get("text") or "").strip():
        problems.append("OCR reported success but returned empty text")
    return problems


def validate_parsed_resume(resume: Dict[str, Any]) -> List[str]:
    problems: List[str] = []
    for key in ("filename", "raw_text", "file_hash"):
        if not isinstance(resume.get(key), str):
            problems.append(f"Parsed resume missing string field '{key}'")
    if resume.get("error") is None and not (resume.get("raw_text") or "").strip():
        problems.append(f"{resume.get('filename')}: no error reported but raw_text is empty")
    if resume.get("input_source") in ("ocr_image", "ocr_pdf"):
        problems.extend(validate_ocr_result(resume.get("ocr")))
    return problems


def validate_interview_questions(questions: Any) -> List[str]:
    problems: List[str] = []
    if not isinstance(questions, dict):
        return [f"Interview questions must be a dict, got {type(questions).__name__}"]
    for cat in INTERVIEW_CATEGORIES:
        value = questions.get(cat)
        if not isinstance(value, list) or not all(isinstance(q, str) and q.strip() for q in value):
            problems.append(f"Interview category '{cat}' must be a list of non-empty strings")
    if not isinstance(questions.get("source"), str):
        problems.append("Interview questions missing 'source'")
    return problems


def validate_final_candidate(candidate: Dict[str, Any]) -> List[str]:
    problems: List[str] = []
    name = candidate.get("filename", "<unknown>")
    if not isinstance(candidate.get("rank"), int):
        problems.append(f"{name}: rank must be an int")
    scores = candidate.get("scores") or {}
    for key in SCORE_KEYS:
        value = scores.get(key)
        if not isinstance(value, (int, float)):
            problems.append(f"{name}: score '{key}' missing")
        elif not 0 <= value <= 100:
            problems.append(f"{name}: score '{key}'={value} outside [0, 100]")
    skills = candidate.get("skills") or {}
    for key in SKILL_KEYS:
        if not isinstance(skills.get(key), list):
            problems.append(f"{name}: skills['{key}'] must be a list")
    if "interview_questions" in candidate:
        problems.extend(f"{name}: {p}" for p in validate_interview_questions(candidate["interview_questions"]))
    return problems


def validate_final_output(output: Dict[str, Any], expected_count: Optional[int] = None) -> List[str]:
    """Check the complete pipeline output, including rank consistency."""
    problems: List[str] = []
    candidates = output.get("candidates")
    if not isinstance(candidates, list):
        return ["final_output.candidates must be a list"]
    if expected_count is not None and len(candidates) != expected_count:
        problems.append(f"Expected {expected_count} candidates in output, got {len(candidates)}")
    for c in candidates:
        problems.extend(validate_final_candidate(c))
    ranks = [c.get("rank") for c in candidates]
    if sorted(r for r in ranks if isinstance(r, int)) != list(range(1, len(candidates) + 1)):
        problems.append("Ranks are not a contiguous 1..N sequence")
    finals = [c.get("scores", {}).get("final", 0) for c in candidates]
    if finals != sorted(finals, reverse=True):
        problems.append("Candidates are not ordered by descending final score")
    if output.get("summary", {}).get("total_candidates") != len(candidates):
        problems.append("summary.total_candidates does not match candidate count")
    return problems
