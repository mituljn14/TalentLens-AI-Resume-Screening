"""
Skill Matcher - LangFlow Custom Component
Matches candidate skills against JD required/preferred skills.
Uses exact and fuzzy matching with alias resolution.
Scoring is fully deterministic - no LLM involved.
"""
import re
import json
import logging
from typing import Any, Dict, List, Set, Tuple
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
_SKILL_ALIASES: Dict[str, str] = {}
_ALIAS_LOADED = False

def _load_aliases():
    global _SKILL_ALIASES, _ALIAS_LOADED
    if _ALIAS_LOADED:
        return
    try:
        with open(_SKILLS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        _SKILL_ALIASES = {k.lower(): v.lower() for k, v in data.get("aliases", {}).items()}
        _ALIAS_LOADED = True
    except Exception as e:
        logger.warning(f"Could not load skills.json for aliases: {e}")
        _ALIAS_LOADED = True


def _normalize_skill(skill: str) -> str:
    """Normalize skill for comparison."""
    _load_aliases()
    normalized = skill.lower().strip()
    # Remove common noise characters
    normalized = re.sub(r"[/\\\(\)\[\]{}]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    # Resolve aliases
    return _SKILL_ALIASES.get(normalized, normalized)


def _skill_matches(candidate_skill: str, jd_skill: str) -> bool:
    """
    Determine if a candidate skill matches a JD skill.
    Uses exact match, substring match, and alias resolution.
    """
    cs = _normalize_skill(candidate_skill)
    js = _normalize_skill(jd_skill)
    
    if cs == js:
        return True
    if cs in js or js in cs:
        return True
    
    # Check aliases both ways
    cs_resolved = _SKILL_ALIASES.get(cs, cs)
    js_resolved = _SKILL_ALIASES.get(js, js)
    
    if cs_resolved == js_resolved:
        return True
    if cs_resolved in js_resolved or js_resolved in cs_resolved:
        return True
    
    return False


def match_skills(
    candidate_skills: List[str],
    required_skills: List[str],
    preferred_skills: List[str],
) -> Dict[str, Any]:
    """
    Match candidate skills against required and preferred JD skills.
    
    Args:
        candidate_skills: Skills extracted from resume
        required_skills: Required skills from JD
        preferred_skills: Preferred skills from JD
    
    Returns:
        dict with matched/missing lists and scores
    """
    matched_required: List[str] = []
    missing_required: List[str] = []
    matched_preferred: List[str] = []
    missing_preferred: List[str] = []

    for req_skill in required_skills:
        matched = any(_skill_matches(cs, req_skill) for cs in candidate_skills)
        if matched:
            matched_required.append(req_skill)
        else:
            missing_required.append(req_skill)

    for pref_skill in preferred_skills:
        matched = any(_skill_matches(cs, pref_skill) for cs in candidate_skills)
        if matched:
            matched_preferred.append(pref_skill)
        else:
            missing_preferred.append(pref_skill)

    # Calculate scores
    if required_skills:
        required_skill_score = round(len(matched_required) / len(required_skills) * 100, 2)
    else:
        # If no required skills defined, score is 100 (not penalized)
        required_skill_score = 100.0

    if preferred_skills:
        preferred_skill_score = round(len(matched_preferred) / len(preferred_skills) * 100, 2)
    else:
        preferred_skill_score = 100.0

    return {
        "matched_required_skills": matched_required,
        "missing_required_skills": missing_required,
        "matched_preferred_skills": matched_preferred,
        "missing_preferred_skills": missing_preferred,
        "required_skill_score": required_skill_score,
        "preferred_skill_score": preferred_skill_score,
        "total_candidate_skills": len(candidate_skills),
        "total_required_skills": len(required_skills),
        "total_preferred_skills": len(preferred_skills),
    }


def match_all_candidates(
    candidates: List[Dict[str, Any]],
    jd_data: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Match skills for all candidates against the JD.
    
    Returns:
        Candidates enriched with skill matching results
    """
    required_skills = jd_data.get("required_skills", [])
    preferred_skills = jd_data.get("preferred_skills", [])
    
    logger.info(f"Matching skills: {len(required_skills)} required, {len(preferred_skills)} preferred.")
    
    for candidate in candidates:
        candidate_skills = candidate.get("skills", [])
        
        skill_match = match_skills(
            candidate_skills,
            required_skills,
            preferred_skills,
        )
        
        candidate.update(skill_match)
        logger.debug(
            f"'{candidate.get('filename', '')}': "
            f"required={skill_match['required_skill_score']:.1f}%, "
            f"preferred={skill_match['preferred_skill_score']:.1f}%"
        )
    
    return candidates


# ─── LangFlow Component ────────────────────────────────────────────────────────

if _LANGFLOW_AVAILABLE:
    class SkillMatcherComponent(Component):
        """
        LangFlow Custom Component: Skill Matcher
        
        Matches candidate skills against JD required/preferred skills.
        Calculates skill scores deterministically (no LLM).
        """
        display_name = "Skill Matcher"
        description = "Matches candidate skills against JD required/preferred skills and calculates skill scores."
        icon = "CheckSquare"
        name = "SkillMatcherComponent"

        inputs = [
            DataInput(
                name="similarity_data",
                display_name="Similarity Data",
                info="Candidate data with similarity scores from SemanticSimilarityComponent.",
            ),
        ]

        outputs = [
            Output(
                display_name="Skill Match Data",
                name="skill_match_data",
                method="match_skills_component",
            ),
        ]

        def match_skills_component(self) -> Data:
            """Match skills for all candidates."""
            data = self.similarity_data
            if isinstance(data, Data):
                candidates = data.data.get("candidates", [])
                jd_data = data.data.get("processed_jd", {})
            elif isinstance(data, dict):
                candidates = data.get("candidates", [])
                jd_data = data.get("processed_jd", {})
            else:
                return Data(data={"candidates": [], "processed_jd": {}})
            
            candidates = match_all_candidates(candidates, jd_data)
            
            return Data(data={
                "candidates": candidates,
                "processed_jd": jd_data,
            })
