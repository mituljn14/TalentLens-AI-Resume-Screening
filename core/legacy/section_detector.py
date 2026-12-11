"""
Section Detector - LangFlow Custom Component
Node 2 of resume_screening_flow

Receives parsed resume dicts, detects section headings,
and returns the same dicts enriched with a `sections` dict.
"""
import re
import logging
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

# ─── Section alias mapping ────────────────────────────────────────────────────

SECTION_ALIASES: Dict[str, List[str]] = {
    "summary": [
        "summary", "professional summary", "career summary", "objective",
        "career objective", "professional objective", "about me", "profile",
        "professional profile", "overview",
    ],
    "skills": [
        "skills", "technical skills", "technical proficiencies", "core competencies",
        "key skills", "areas of expertise", "skill set", "technologies",
        "programming languages", "tools", "tools & technologies",
        "technical expertise", "competencies",
    ],
    "education": [
        "education", "academic background", "educational background",
        "academic qualifications", "qualifications", "degrees", "academics",
    ],
    "experience": [
        "experience", "work experience", "professional experience",
        "employment history", "employment", "work history", "career history",
        "professional background", "positions held",
    ],
    "projects": [
        "projects", "personal projects", "academic projects", "key projects",
        "notable projects", "project experience", "side projects",
    ],
    "certifications": [
        "certifications", "certificates", "professional certifications",
        "licenses", "credentials", "awards & certifications",
    ],
    "achievements": [
        "achievements", "accomplishments", "honors", "awards",
        "honors & awards", "recognition",
    ],
    "publications": [
        "publications", "research", "research papers", "papers", "articles",
    ],
    "languages": [
        "languages", "language skills", "spoken languages",
    ],
}

# Pre-compiled: normalized alias → canonical section name
_ALIAS_MAP: Dict[str, str] = {}
for _canonical, _aliases in SECTION_ALIASES.items():
    for _alias in _aliases:
        _ALIAS_MAP[_alias.lower()] = _canonical


def _classify_heading(heading: str) -> str:
    """Map a heading text to a canonical section name, or return it as-is."""
    normalized = heading.strip().lower()
    if normalized in _ALIAS_MAP:
        return _ALIAS_MAP[normalized]
    # Partial match
    for alias, canonical in _ALIAS_MAP.items():
        if alias in normalized or normalized in alias:
            return canonical
    return normalized  # Preserve unknown sections


# Lines that look like headings: ALL CAPS, or Title Case, ≤ 6 words, no sentence punctuation
_HEADING_RE = re.compile(
    r"^(?:[A-Z][A-Z\s&/\-]{1,50}|[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,5})$"
)
_ALL_CAPS_RE = re.compile(r"^[A-Z][A-Z\s&/\-]{1,50}$")


def _is_known_heading(text: str) -> bool:
    """True if the line names a known resume section (e.g. 'Work Experience')."""
    normalized = re.sub(r"\s+", " ", text.strip().lower())
    return any(
        normalized == alias or normalized.startswith(alias + " ")
        for alias in _ALIAS_MAP
    )


def detect_sections(raw_text: str) -> Dict[str, Any]:
    """
    Detect sections in raw resume text.

    Returns:
        {
          "sections": {"skills": "...", "experience": "...", ...},
          "detected_headings": [...],
          "raw_text": raw_text,
        }
    """
    if not raw_text or not raw_text.strip():
        return {"sections": {}, "detected_headings": [], "raw_text": raw_text}

    lines = raw_text.split("\n")
    sections: Dict[str, str] = {}
    detected_headings: List[str] = []

    current_section = "summary"  # Default leading section
    current_lines: List[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            current_lines.append("")
            continue

        # Test if this line looks like a section heading
        is_heading = bool(_HEADING_RE.match(stripped)) and len(stripped.split()) <= 6
        # Title Case lines are usually job titles, companies or project names
        # ("Data Scientist", "Persistent Systems"). Only treat them as headings
        # when they name a known section; ALL CAPS lines keep the old behaviour.
        if is_heading and not _ALL_CAPS_RE.match(stripped) and not _is_known_heading(stripped):
            is_heading = False

        # Also accept lines ending with ":" that are short
        if stripped.endswith(":") and len(stripped) <= 40:
            is_heading = True
            stripped = stripped.rstrip(":")

        if is_heading:
            # Save previous section
            section_text = "\n".join(current_lines).strip()
            if section_text:
                canonical = _classify_heading(current_section)
                if canonical in sections:
                    sections[canonical] += "\n" + section_text
                else:
                    sections[canonical] = section_text

            # Start new section
            current_section = stripped
            detected_headings.append(stripped)
            current_lines = []
        else:
            current_lines.append(stripped)

    # Flush last section
    section_text = "\n".join(current_lines).strip()
    if section_text:
        canonical = _classify_heading(current_section)
        if canonical in sections:
            sections[canonical] += "\n" + section_text
        else:
            sections[canonical] = section_text

    # Fallback: if nothing detected, dump everything into "summary"
    if not sections:
        sections["summary"] = raw_text.strip()

    return {
        "sections": sections,
        "detected_headings": detected_headings,
        "raw_text": raw_text,
    }


def detect_sections_batch(parsed_resumes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Detect sections for a batch of parsed resumes."""
    results = []
    for resume in parsed_resumes:
        raw_text = resume.get("raw_text", "")
        section_data = detect_sections(raw_text)
        results.append({**resume, **section_data})
    return results


# ─── LangFlow Component ────────────────────────────────────────────────────────

try:
    from lfx.custom import Component
    from lfx.io import DataInput, Output
    from lfx.schema import Data

    class SectionDetectorComponent(Component):
        display_name = "Section Detector"
        description = "Detects and classifies resume sections (skills, education, experience, etc.)."
        icon = "layout-list"
        name = "SectionDetectorComponent"

        inputs = [
            DataInput(
                name="parsed_resumes",
                display_name="Parsed Resumes",
                required=True,
                info="List of parsed resume dicts from Resume Parser.",
            ),
        ]

        outputs = [
            Output(
                display_name="Sectioned Resumes",
                name="sectioned_resumes",
                method="detect_all_sections",
            ),
        ]

        def detect_all_sections(self) -> Data:
            data = self.parsed_resumes
            resumes = data.data.get("parsed_resumes", []) if hasattr(data, "data") else []
            sectioned = detect_sections_batch(resumes)
            self.status = f"Detected sections in {len(sectioned)} resume(s)"
            return Data(data={"sectioned_resumes": sectioned})

except ImportError:
    pass
