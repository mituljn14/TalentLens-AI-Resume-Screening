"""
JD Processor - LangFlow Custom Component
Processes Job Descriptions to extract required/preferred skills,
responsibilities, experience requirements, and technologies.
"""
import re
import json
import logging
from typing import Any, Dict, List, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

try:
    from lfx.custom import Component
    from lfx.io import DataInput, StrInput, MultilineInput, Output
    from lfx.schema import Data
    _LANGFLOW_AVAILABLE = True
except ImportError:
    _LANGFLOW_AVAILABLE = False
    class Component: pass  # type: ignore
    class Data:  # type: ignore
        def __init__(self, data=None): self.data = data or {}


# ─── Load Skills Dictionary ────────────────────────────────────────────────────
_SKILLS_PATH = Path(__file__).parent.parent / "data" / "skills.json"
_ALL_SKILLS_SET: set = set()
_SKILL_ALIASES: Dict[str, str] = {}

def _load_skills():
    global _ALL_SKILLS_SET, _SKILL_ALIASES
    if _ALL_SKILLS_SET:
        return
    try:
        with open(_SKILLS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        for skills_list in data.get("categories", {}).values():
            for s in skills_list:
                _ALL_SKILLS_SET.add(s.lower())
        _SKILL_ALIASES = {k.lower(): v.lower() for k, v in data.get("aliases", {}).items()}
    except Exception as e:
        logger.warning(f"Could not load skills.json: {e}")


# ─── Patterns for Required vs Preferred Classification ────────────────────────

REQUIRED_PATTERNS = [
    r"\brequired\b", r"\bmandatory\b", r"\bmust\s+have\b", r"\bessential\b",
    r"\bnecessary\b", r"\bmust\b", r"\bneeded\b", r"\bcritical\b",
    r"\brequirements?\b", r"\bminimum\s+qualifications?\b",
    r"\bbasic\s+qualifications?\b",
]

PREFERRED_PATTERNS = [
    r"\bpreferred\b", r"\bnice\s+to\s+have\b", r"\bgood\s+to\s+have\b",
    r"\boptional\b", r"\bbonus\b", r"\bplus\b", r"\bdesirable\b",
    r"\bwould\s+be\s+a\s+plus\b", r"\bwould\s+be\s+beneficial\b",
    r"\badditional\b", r"\bpreferred\s+qualifications?\b",
    r"\badvantage\b",
]

REQUIRED_RE = re.compile("|".join(REQUIRED_PATTERNS), re.IGNORECASE)
PREFERRED_RE = re.compile("|".join(PREFERRED_PATTERNS), re.IGNORECASE)

# Experience requirement patterns
EXPERIENCE_RE = re.compile(
    r"(\d+)\+?\s*(?:to\s*(\d+))?\s*(?:year|yr)s?\s+(?:of\s+)?(?:relevant\s+)?experience",
    re.IGNORECASE
)

# Degree requirement patterns  
DEGREE_RE = re.compile(
    r"\b(bachelor|master|phd|ph\.d|b\.tech|m\.tech|b\.e|m\.e|mba|bsc|msc)\b",
    re.IGNORECASE
)


def _extract_skills_from_text(text: str) -> List[str]:
    """Extract skills mentioned in a text block using the skills dictionary."""
    _load_skills()
    found = set()
    
    # Tokenize
    tokens = re.split(r"[,;/\|\n•·\t]+", text)
    for token in tokens:
        cleaned = token.strip().lower()
        cleaned = re.sub(r"^[-•·*\d.)\s]+", "", cleaned).strip()
        
        # Check aliases
        resolved = _SKILL_ALIASES.get(cleaned, cleaned)
        
        # Direct match
        if resolved in _ALL_SKILLS_SET:
            found.add(token.strip())
            continue
        
        # Multi-word match within text
        for skill in _ALL_SKILLS_SET:
            if skill in cleaned or cleaned in skill:
                found.add(skill.title() if len(skill) > 3 else skill.upper())
                break

    return sorted(list(found))


def _classify_section_skills(section_text: str) -> Dict[str, List[str]]:
    """
    For a section of JD text, determine if skills are required or preferred
    based on context phrases.
    """
    result = {"required": [], "preferred": []}
    
    paragraphs = re.split(r"\n+", section_text)
    
    for para in paragraphs:
        para_stripped = para.strip()
        if not para_stripped:
            continue
        
        skills_in_para = _extract_skills_from_text(para_stripped)
        
        if REQUIRED_RE.search(para_stripped):
            result["required"].extend(skills_in_para)
        elif PREFERRED_RE.search(para_stripped):
            result["preferred"].extend(skills_in_para)
        else:
            # Default: required (for JD sections without explicit labels)
            result["required"].extend(skills_in_para)
    # Pass 2: check each individual bullet line for inline annotations
    lines_all = section_text.split("\n")
    for line in lines_all:
        line_stripped = line.strip()
        if not line_stripped:
            continue
        # Strip bullet markers
        clean_line = re.sub(r"^[-•·*\d.)\s]+", "", line_stripped).strip()
        if not clean_line:
            continue

        line_skills = _extract_skills_from_text(clean_line)
        if not line_skills:
            continue

        if REQUIRED_RE.search(clean_line):
            result["required"].extend(line_skills)
        elif PREFERRED_RE.search(clean_line):
            result["preferred"].extend(line_skills)
        # else already handled in paragraph pass above

    # Deduplicate within result
    result["required"] = list(dict.fromkeys(result["required"]))
    result["preferred"] = list(dict.fromkeys(result["preferred"]))

    return result


def _extract_responsibilities(text: str) -> List[str]:
    """Extract job responsibilities as bullet points."""
    responsibilities = []
    lines = text.split("\n")
    
    for line in lines:
        stripped = line.strip()
        # Lines that look like bullet points or numbered items
        clean = re.sub(r"^[-•·*\d.)\s]+", "", stripped).strip()
        if clean and len(clean) > 15:  # Meaningful responsibility
            responsibilities.append(clean)
    
    return responsibilities[:20]  # Limit to top 20


def process_job_description(job_title: str, jd_text: str) -> Dict[str, Any]:
    """
    Process a job description and extract structured information.
    
    Returns:
        dict with job_title, jd_text, required_skills, preferred_skills,
        responsibilities, experience_requirement, education_requirement, technologies
    """
    _load_skills()
    
    if not jd_text or not jd_text.strip():
        return {
            "job_title": job_title,
            "jd_text": jd_text,
            "required_skills": [],
            "preferred_skills": [],
            "responsibilities": [],
            "experience_requirement": None,
            "education_requirement": None,
            "technologies": [],
            "error": "Empty job description provided.",
        }

    # Split JD into sections
    sections: Dict[str, str] = {}
    current_section = "general"
    current_lines: List[str] = []
    
    section_headers = re.compile(
        r"^(?:requirements?|qualifications?|responsibilities?|preferred|"
        r"nice to have|good to have|must have|required skills?|"
        r"preferred skills?|what you.ll do|what we.re looking for|"
        r"about the role|job description|overview)\s*:?\s*$",
        re.IGNORECASE | re.MULTILINE
    )
    
    for line in jd_text.split("\n"):
        if section_headers.match(line.strip()):
            sections[current_section] = "\n".join(current_lines)
            current_section = line.strip().lower().rstrip(":")
            current_lines = []
        else:
            current_lines.append(line)
    sections[current_section] = "\n".join(current_lines)

    # Classify all skills from full JD
    all_required: List[str] = []
    all_preferred: List[str] = []

    for sec_name, sec_text in sections.items():
        classified = _classify_section_skills(sec_text)
        
        # Sections with "preferred" in name => preferred
        if PREFERRED_RE.search(sec_name):
            all_preferred.extend(classified["required"])
            all_preferred.extend(classified["preferred"])
        # Sections with "required" in name => required
        elif REQUIRED_RE.search(sec_name):
            all_required.extend(classified["required"])
            all_required.extend(classified["preferred"])
        else:
            all_required.extend(classified["required"])
            all_preferred.extend(classified["preferred"])

    # Deduplicate
    all_required = list(dict.fromkeys(all_required))
    all_preferred = list(dict.fromkeys(
        s for s in all_preferred if s not in all_required
    ))

    # If no required skills found, try extracting all skills from full JD
    if not all_required and not all_preferred:
        all_required = _extract_skills_from_text(jd_text)

    # Experience requirement
    exp_match = EXPERIENCE_RE.search(jd_text)
    experience_requirement = None
    if exp_match:
        min_exp = int(exp_match.group(1))
        max_exp = int(exp_match.group(2)) if exp_match.group(2) else None
        experience_requirement = {
            "min_years": min_exp,
            "max_years": max_exp,
            "text": exp_match.group(0),
        }

    # Education requirement
    degree_matches = DEGREE_RE.findall(jd_text)
    education_requirement = list(set(d.lower() for d in degree_matches)) if degree_matches else []

    # Responsibilities from general section
    responsibilities = _extract_responsibilities(sections.get("general", jd_text))

    # Technologies (overlap with skills)
    all_technologies = _extract_skills_from_text(jd_text)

    return {
        "job_title": job_title or "Unknown Position",
        "jd_text": jd_text,
        "required_skills": all_required,
        "preferred_skills": all_preferred,
        "responsibilities": responsibilities,
        "experience_requirement": experience_requirement,
        "education_requirement": education_requirement,
        "technologies": all_technologies,
        "error": None,
    }


# ─── LangFlow Component ────────────────────────────────────────────────────────

if _LANGFLOW_AVAILABLE:
    class JDProcessorComponent(Component):
        """
        LangFlow Custom Component: JD Processor
        
        Processes job descriptions to extract required/preferred skills,
        responsibilities, and experience requirements.
        """
        display_name = "JD Processor"
        description = "Processes job descriptions to extract required/preferred skills and requirements."
        icon = "Briefcase"
        name = "JDProcessorComponent"

        inputs = [
            StrInput(
                name="job_title",
                display_name="Job Title",
                info="The title of the job position.",
                value="",
            ),
            MultilineInput(
                name="job_description",
                display_name="Job Description",
                info="Full job description text.",
            ),
        ]

        outputs = [
            Output(
                display_name="Processed JD",
                name="processed_jd",
                method="process_jd",
            ),
        ]

        def process_jd(self) -> Data:
            """Process the job description."""
            result = process_job_description(
                self.job_title,
                self.job_description,
            )
            return Data(data={"processed_jd": result})
