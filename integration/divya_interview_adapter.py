"""
Adapter for Divya's Interview Question Generation Agent (frontend/interview_generator.py).

Her agent takes a UI-shaped ``job`` and ``candidate`` and returns an "interview
kit"::

    {"source": "llm" | "fallback", "provider", "model", "generated_at",
     "sections": {"technical": [...], "project_deep_dive": [...], "behavioral": [...]}}

where each question is ``{question, difficulty, focus_area, evaluation_key_points}``.

This adapter
  1. builds her input shapes from a screened pipeline candidate and processed JD,
  2. calls ``generate_interview_kit`` (LLM when an API key is set, else her
     deterministic fallback),
  3. maps her sections onto the agreed InterviewQuestions contract:
        technical (focus "Skill gap: X", X missing) -> skill_gap
        other technical                          -> technical
        project_deep_dive                        -> project_experience
        behavioral                               -> hr_behavioral
  4. keeps her full kit under ``kit`` so the dashboard can show difficulty and
     evaluation key points unchanged.
"""
from __future__ import annotations

import importlib
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

MODULE_NAME = "frontend.interview_generator"


def load_module():
    """Import Divya's generator, or return None if it is not available."""
    try:
        return importlib.import_module(MODULE_NAME)
    except Exception as exc:  # missing file or missing dependency (openai, dotenv)
        logger.warning(f"Divya's interview generator unavailable ({exc}); using built-in generator.")
        return None


def to_divya_job(jd: Dict[str, Any]) -> Dict[str, Any]:
    exp = jd.get("experience_requirement") or {}
    level = f"{exp['min_years']}+ years" if isinstance(exp, dict) and exp.get("min_years") else "Not specified"
    return {
        "job_id": jd.get("job_id"),
        "title": jd.get("job_title") or "the role",
        "description": jd.get("jd_text") or "",
        "required_skills": list(jd.get("required_skills") or []),
        "preferred_skills": list(jd.get("preferred_skills") or []),
        "experience_level": level,
    }


def to_divya_candidate(c: Dict[str, Any]) -> Dict[str, Any]:
    months = sum(
        e.get("duration_months") or 0 for e in (c.get("experience") or []) if isinstance(e.get("duration_months"), (int, float))
    )
    missing_req = list(c.get("missing_required_skills") or [])
    missing_pref = list(c.get("missing_preferred_skills") or [])
    return {
        "candidate_id": c.get("file_hash") or c.get("filename"),
        "name": (c.get("personal_info") or {}).get("name") or c.get("filename"),
        "matched_skills": list(dict.fromkeys((c.get("matched_required_skills") or []) + (c.get("matched_preferred_skills") or []))),
        # Required gaps first: her generator asks about the first four.
        "missing_skills": list(dict.fromkeys(missing_req + missing_pref)),
        "projects": [p.get("name") for p in (c.get("projects") or []) if p.get("name")],
        "years_experience": round(months / 12, 1),
        "overall_score": round(float(c.get("final_score", 0) or 0)),
        "resume_summary": c.get("ai_summary") or "",
        "upskilling_recommendations": [f"Close required skill gap: {s}" for s in missing_req[:4]],
    }


def _texts(items: List[Dict[str, Any]]) -> List[str]:
    return [str(q.get("question", "")).strip() for q in items if str(q.get("question", "")).strip()]


def kit_to_contract(kit: Dict[str, Any], candidate: Dict[str, Any]) -> Dict[str, Any]:
    sections = kit.get("sections") or {}
    missing = {s.lower() for s in (candidate.get("missing_required_skills") or []) + (candidate.get("missing_preferred_skills") or [])}
    gap, tech = [], []
    for q in sections.get("technical") or []:
        focus = str(q.get("focus_area", ""))
        skill = focus.split(":", 1)[1].strip().lower() if focus.lower().startswith("skill gap:") else ""
        (gap if skill and skill in missing else tech).append(q)
    return {
        "technical": _texts(tech),
        "hr_behavioral": _texts(sections.get("behavioral") or []),
        "project_experience": _texts(sections.get("project_deep_dive") or []),
        "skill_gap": _texts(gap),
        "kit": kit,
    }


def generate(module, candidate: Dict[str, Any], jd: Dict[str, Any], use_llm: bool) -> Optional[Dict[str, Any]]:
    """Run Divya's agent for one candidate. Returns contract-shaped dict (source set by caller)."""
    job, cand = to_divya_job(jd), to_divya_candidate(candidate)
    if use_llm:
        kit = module.generate_interview_kit(job, cand)
    else:
        # Her own deterministic generator, without an LLM/API call (used beyond the top-N candidates).
        kit = {
            "job_id": job.get("job_id"), "candidate_id": cand["candidate_id"], "candidate_name": cand["name"],
            "job_title": job["title"], "source": "fallback", "provider": "none", "model": None,
            "sections": {
                "technical": module._fallback_technical(job, cand),
                "project_deep_dive": module._fallback_project_deep_dive(job, cand),
                "behavioral": module._fallback_behavioral(job, cand),
            },
        }
    if not isinstance(kit, dict) or not kit.get("sections"):
        return None
    return kit_to_contract(kit, candidate)
