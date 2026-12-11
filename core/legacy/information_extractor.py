"""
Information Extractor - LangFlow Custom Component
Extracts structured candidate information from detected resume sections.
Uses regex patterns. Does NOT hallucinate missing information.
"""
import re
import json
import logging
from typing import Any, Dict, List, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

try:
    from lfx.custom import Component
    from lfx.io import DataInput, Output
    from lfx.schema import Data
    _LANGFLOW_AVAILABLE = True
except ImportError:
    _LANGFLOW_AVAILABLE = False
    class Component: pass  # type: ignore
    class Data:  # type: ignore
        def __init__(self, data=None): self.data = data or {}

# ─── Load Skills Dictionary ────────────────────────────────────────────────────
# Repository root is two levels up from core/legacy/.
_SKILLS_PATH = Path(__file__).resolve().parents[2] / "data" / "skills.json"
_ALL_SKILLS: List[str] = []
_SKILL_ALIASES: Dict[str, str] = {}

def _load_skills():
    global _ALL_SKILLS, _SKILL_ALIASES
    if _ALL_SKILLS:
        return
    try:
        with open(_SKILLS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        for skills_list in data.get("categories", {}).values():
            _ALL_SKILLS.extend(s.lower() for s in skills_list)
        _SKILL_ALIASES = {k.lower(): v.lower() for k, v in data.get("aliases", {}).items()}
    except Exception as e:
        logger.warning(f"Could not load skills.json: {e}")


# ─── Regex Patterns ────────────────────────────────────────────────────────────

EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
)
PHONE_RE = re.compile(
    r"(?:\+?\d{1,3}[\s\-.]?)?"
    r"(?:\(?\d{2,4}\)?[\s\-.]?)"
    r"\d{3,4}[\s\-.]?\d{3,4}"
)
LINKEDIN_RE = re.compile(
    r"(?:linkedin\.com/in/|linkedin\.com/pub/)([A-Za-z0-9\-_%]+)",
    re.IGNORECASE
)
GITHUB_RE = re.compile(
    r"(?:github\.com/)([A-Za-z0-9\-_%]+)",
    re.IGNORECASE
)
URL_RE = re.compile(
    r"https?://[^\s<>\"{}|\\^`\[\]]+",
    re.IGNORECASE
)
YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")  # non-capturing: findall must return full years
CGPA_RE = re.compile(
    r"(?:cgpa|gpa|grade|score)\s*[:\-]?\s*(\d+\.?\d*)\s*(?:/\s*(\d+\.?\d*))?",
    re.IGNORECASE
)
PERCENTAGE_RE = re.compile(
    r"(\d+\.?\d*)\s*%"
)
DURATION_RE = re.compile(
    r"(\d+)\s*(?:year|yr)s?\s*(?:and\s*)?(?:(\d+)\s*months?)?|"
    r"(\d+)\s*months?",
    re.IGNORECASE
)


def _extract_name_heuristic(raw_text: str) -> Optional[str]:
    """
    Extract candidate name from the beginning of resume.
    Typically the first non-empty, non-header line.
    """
    lines = raw_text.strip().split("\n")
    for line in lines[:5]:
        stripped = line.strip()
        if not stripped:
            continue
        # Skip lines that look like headers (ALL CAPS with many words) or contain email/phone
        if EMAIL_RE.search(stripped) or PHONE_RE.search(stripped):
            continue
        if len(stripped) > 60:
            continue
        words = stripped.split()
        if 1 <= len(words) <= 5:
            # Check that it's likely a name (mostly alphabetic, possibly with dots/hyphens)
            if all(re.match(r"^[A-Za-z][\w.\-]*$", w) for w in words):
                return stripped
    return None


def _extract_personal_info(text: str, full_text: str) -> Dict[str, Any]:
    """Extract personal information from resume text."""
    info: Dict[str, Any] = {
        "name": None,
        "email": None,
        "phone": None,
        "linkedin": None,
        "github": None,
        "portfolio": None,
    }

    # Email
    emails = EMAIL_RE.findall(full_text)
    if emails:
        # Filter out common non-personal emails
        personal = [e for e in emails if not any(x in e.lower() for x in ["noreply", "donotreply", "example"])]
        info["email"] = personal[0] if personal else emails[0]

    # Phone - take first clean match
    phones = PHONE_RE.findall(full_text)
    if phones:
        cleaned = re.sub(r"[\s\-.]", "", phones[0])
        if 7 <= len(cleaned) <= 15:
            info["phone"] = phones[0].strip()

    # LinkedIn
    li_match = LINKEDIN_RE.search(full_text)
    if li_match:
        info["linkedin"] = f"https://linkedin.com/in/{li_match.group(1)}"

    # GitHub
    gh_match = GITHUB_RE.search(full_text)
    if gh_match:
        info["github"] = f"https://github.com/{gh_match.group(1)}"

    # Portfolio (any other URL that isn't LinkedIn/GitHub)
    all_urls = URL_RE.findall(full_text)
    for url in all_urls:
        if "linkedin" not in url.lower() and "github" not in url.lower():
            info["portfolio"] = url
            break

    # Name from beginning of full text
    info["name"] = _extract_name_heuristic(full_text)

    return info


def _extract_skills(skills_text: str) -> List[str]:
    """Extract skills from the skills section."""
    _load_skills()
    found_skills = set()
    
    # Tokenize by common delimiters
    tokens = re.split(r"[,\|\n•·\t]+", skills_text)
    for token in tokens:
        cleaned = token.strip().lower()
        cleaned = re.sub(r"^\s*[-•·*]\s*", "", cleaned).strip()
        if not cleaned or len(cleaned) < 2:
            continue
        
        # Resolve aliases
        if cleaned in _SKILL_ALIASES:
            cleaned = _SKILL_ALIASES[cleaned]
        
        # Check against known skills
        if cleaned in _ALL_SKILLS:
            found_skills.add(cleaned.title() if len(cleaned) > 3 else cleaned.upper())
        else:
            # Also add as-is if it looks like a technology (not a sentence)
            words_count = len(cleaned.split())
            if words_count <= 4 and len(cleaned) >= 2:
                found_skills.add(token.strip())

    return sorted(list(found_skills))


def _extract_education(edu_text: str) -> List[Dict[str, Any]]:
    """Extract education entries."""
    entries = []
    
    # Split into blocks
    blocks = re.split(r"\n{2,}", edu_text)
    if len(blocks) == 1:
        blocks = [edu_text]

    for block in blocks:
        if not block.strip():
            continue
        entry: Dict[str, Any] = {
            "degree": None,
            "institution": None,
            "field": None,
            "graduation_year": None,
            "cgpa": None,
            "percentage": None,
        }

        text = block.strip()

        # Year
        years = YEAR_RE.findall(text)
        if years:
            entry["graduation_year"] = max(int(y) for y in years)

        # CGPA
        cgpa_m = CGPA_RE.search(text)
        if cgpa_m:
            entry["cgpa"] = cgpa_m.group(1)

        # Percentage
        pct_m = PERCENTAGE_RE.search(text)
        if pct_m:
            entry["percentage"] = pct_m.group(1)

        # Degree keywords
        degree_patterns = [
            r"\b(B\.?Tech|B\.?E\.?|Bachelor[\w\s]+?(?:of|in)[\w\s]+)\b",
            r"\b(M\.?Tech|M\.?E\.?|Master[\w\s]+?(?:of|in)[\w\s]+)\b",
            r"\b(PhD|Ph\.D\.?|Doctor[\w\s]+)\b",
            r"\b(MBA|MCA|BCA|BSc|MSc|B\.?Sc\.?|M\.?Sc\.?)\b",
            r"\b(Diploma|Certificate|High School|10th|12th|Secondary)\b",
        ]
        for pat in degree_patterns:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                entry["degree"] = m.group(1)
                break

        # Lines for institution/field extraction
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        if lines:
            # First substantive line often has institution name
            for line in lines[:3]:
                if any(kw in line.lower() for kw in ["university", "institute", "college", "school", "iit", "nit", "iiit"]):
                    entry["institution"] = line
                    break
            if not entry["institution"] and lines:
                entry["institution"] = lines[0]

        if any(entry.values()):
            entries.append(entry)

    return entries if entries else []


def _parse_date(text: str) -> Optional[str]:
    """Try to extract a date string."""
    patterns = [
        r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s*\d{4}\b",
        r"\b\d{1,2}/\d{4}\b",
        r"\b\d{4}\b",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return m.group(0)
    return None


def _extract_experience(exp_text: str) -> List[Dict[str, Any]]:
    """Extract work experience entries."""
    entries = []
    
    # Split on double newlines or strong separators
    blocks = re.split(r"\n{2,}", exp_text)
    if len(blocks) <= 1:
        blocks = re.split(r"\n(?=\w)", exp_text)

    current_entry: Dict[str, Any] = {}
    description_lines: List[str] = []

    for block in blocks:
        text = block.strip()
        if not text:
            continue

        lines = [l.strip() for l in text.split("\n") if l.strip()]
        if not lines:
            continue

        # Heuristic: a job entry starts with a line containing a company or title
        first_line = lines[0]
        
        # A new job block has a date within its first three lines
        # (title / company / dates in any order), not only on the first line.
        has_date = any(
            YEAR_RE.search(l) or re.search(r"\b(?:present|current)\b", l, re.IGNORECASE)
            for l in lines[:3]
        )
        is_short = len(first_line) <= 80 and not first_line.startswith(("-", "•", "*"))

        if is_short and (has_date or len(current_entry) == 0):
            # Save previous entry
            if current_entry:
                current_entry["description"] = " ".join(description_lines).strip()
                entries.append(current_entry)
                description_lines = []

            current_entry = {
                "company": None,
                "job_title": None,
                "start_date": None,
                "end_date": None,
                "duration_months": None,
                "description": None,
                "technologies": [],
            }

            # Try to parse title | company | date from first few lines
            for i, line in enumerate(lines[:4]):
                # Date detection
                if YEAR_RE.search(line):
                    # Split "Oct 2020 – Present" / "2019 to 2021" on a dash or the word "to"
                    # (the old character class [-–—to] also split inside "Oct").
                    parts = re.split(r"\s*(?:[-–—]+|\bto\b)\s*", line, maxsplit=1)
                    current_entry["start_date"] = _parse_date(parts[0]) if parts else None
                    if len(parts) > 1:
                        current_entry["end_date"] = _parse_date(parts[1]) or parts[1].strip()
                elif i == 0:
                    current_entry["job_title"] = line
                elif i == 1:
                    current_entry["company"] = line
                else:
                    description_lines.append(line)
            # Keep every bullet after the header lines, not just the first one.
            description_lines.extend(lines[4:])
        else:
            description_lines.append(text)

    # Save last entry
    if current_entry:
        current_entry["description"] = " ".join(description_lines).strip()
        entries.append(current_entry)

    return [e for e in entries if any(v for v in e.values() if v)]


def _extract_projects(proj_text: str) -> List[Dict[str, Any]]:
    """Extract project entries."""
    entries = []
    blocks = re.split(r"\n{2,}", proj_text)

    for block in blocks:
        text = block.strip()
        if not text:
            continue
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        if not lines:
            continue
        
        entry: Dict[str, Any] = {
            "name": lines[0],
            "description": " ".join(lines[1:]).strip() if len(lines) > 1 else None,
            "technologies": [],
        }

        # Extract technologies from description
        if entry["description"]:
            tech_patterns = r"\b(Python|JavaScript|TypeScript|Java|C\+\+|React|Node\.js|TensorFlow|PyTorch|Docker|Kubernetes|AWS|SQL|MongoDB|FastAPI|Flask|Django)\b"
            techs = re.findall(tech_patterns, entry["description"], re.IGNORECASE)
            entry["technologies"] = list(set(techs))

        entries.append(entry)

    return entries


def _extract_certifications(cert_text: str) -> List[str]:
    """Extract certifications as a list."""
    lines = [l.strip() for l in cert_text.split("\n") if l.strip()]
    certs = []
    for line in lines:
        clean = re.sub(r"^[-•·*]\s*", "", line).strip()
        if clean and len(clean) > 5:
            certs.append(clean)
    return certs


def extract_information(sectioned_resume: Dict[str, Any]) -> Dict[str, Any]:
    """
    Main information extraction function.
    
    Input: sectioned_resume dict with 'sections', 'raw_text', 'filename', etc.
    Output: structured candidate information dict.
    """
    sections: Dict[str, str] = sectioned_resume.get("sections", {})
    raw_text: str = sectioned_resume.get("raw_text", "")

    # Personal info (search full raw text for contact details)
    personal_info = _extract_personal_info(
        sections.get("summary", ""),
        raw_text,
    )

    # Skills
    skills_text = sections.get("skills", "")
    skills = _extract_skills(skills_text) if skills_text else []

    # Education
    edu_text = sections.get("education", "")
    education = _extract_education(edu_text) if edu_text else []

    # Experience
    exp_text = sections.get("experience", "")
    experience = _extract_experience(exp_text) if exp_text else []

    # Projects
    proj_text = sections.get("projects", "")
    projects = _extract_projects(proj_text) if proj_text else []

    # Certifications
    cert_text = sections.get("certifications", "")
    certifications = _extract_certifications(cert_text) if cert_text else []

    return {
        "filename": sectioned_resume.get("filename", ""),
        "file_hash": sectioned_resume.get("file_hash", ""),
        "raw_text": raw_text,
        "personal_info": personal_info,
        "skills": skills,
        "education": education,
        "experience": experience,
        "projects": projects,
        "certifications": certifications,
        "sections": sections,
        "error": sectioned_resume.get("error"),
    }


# ─── LangFlow Component ────────────────────────────────────────────────────────

if _LANGFLOW_AVAILABLE:
    class InformationExtractorComponent(Component):
        """
        LangFlow Custom Component: Information Extractor
        
        Extracts structured candidate information from sectioned resumes.
        Never hallucinate — only returns information actually present in the text.
        """
        display_name = "Information Extractor"
        description = "Extracts personal info, skills, education, experience, and projects from sectioned resumes."
        icon = "UserCheck"
        name = "InformationExtractorComponent"

        inputs = [
            DataInput(
                name="sectioned_resumes",
                display_name="Sectioned Resumes",
                info="Sectioned resume data from SectionDetectorComponent.",
            ),
        ]

        outputs = [
            Output(
                display_name="Extracted Candidates",
                name="extracted_candidates",
                method="extract_all",
            ),
        ]

        def extract_all(self) -> Data:
            """Extract information from all sectioned resumes."""
            data = self.sectioned_resumes
            if isinstance(data, Data):
                sectioned = data.data.get("sectioned_resumes", [])
            elif isinstance(data, dict):
                sectioned = data.get("sectioned_resumes", [])
            else:
                sectioned = []

            results = [extract_information(r) for r in sectioned]
            return Data(data={"extracted_candidates": results})
