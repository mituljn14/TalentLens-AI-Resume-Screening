"""
Interview question generation, wired in after screening.

Input  : one screened candidate (skills, matched / missing skills, experience,
         projects, scores) and the processed job description.
Output : ``integration.contracts.InterviewQuestions`` with four categories:
         technical, hr_behavioral, project_experience, skill_gap.

Which generator runs
--------------------
1. If ``INTERVIEW_AGENT_MODULE`` names an importable module, its
   ``generate_questions(candidate: dict, jd: dict) -> dict`` is used. This is
   the plug-in point for the team's Interview Question Generation Agent.
2. Otherwise Divya's Interview Question Generation Agent
   (frontend/interview_generator.py, via integration/divya_interview_adapter.py)
   is used. Set INTERVIEW_AGENT=builtin to use the local Ollama generator for the top
   ``INTERVIEW_LLM_TOP_N`` ranked candidates (default 10, to keep large
   batches fast).
3. Any candidate not covered by 1/2, or any failure, uses a deterministic
   template generator built from the same screening data.

Whatever the source, the result is normalised and validated so the UI and the
database always receive the same structure.
"""
from __future__ import annotations

import importlib
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

import requests

from integration.contracts import INTERVIEW_CATEGORIES, validate_interview_questions

logger = logging.getLogger(__name__)

MAX_PER_CATEGORY = 5

SYSTEM_PROMPT = """You are an experienced technical interviewer.
Write interview questions for ONE candidate, using ONLY the facts given.
Return ONLY valid JSON with exactly these keys, each a list of 3-5 question strings:
"technical", "hr_behavioral", "project_experience", "skill_gap".
- technical: probe the candidate's listed skills that the job requires.
- hr_behavioral: teamwork, ownership, conflict, motivation for this role.
- project_experience: refer to the candidate's named projects / past roles.
- skill_gap: ask how they would handle or learn the missing required skills.
Do not invent projects, employers or skills that are not listed."""


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _name(c: Dict[str, Any]) -> str:
    return (c.get("personal_info") or {}).get("name") or c.get("filename") or "the candidate"


def _clean_list(value: Any) -> List[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    out, seen = [], set()
    for q in value:
        if isinstance(q, dict):  # some LLMs return {"question": "..."}
            q = q.get("question") or q.get("text") or ""
        q = re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", str(q)).strip()
        if q and q.lower() not in seen:
            seen.add(q.lower())
            out.append(q)  # keep the agent's own punctuation (imperatives end with ".")
    return out[:MAX_PER_CATEGORY]


def normalise(raw: Dict[str, Any], source: str) -> Dict[str, Any]:
    aliases = {
        "hr_behavioral": ("hr_behavioral", "hr", "behavioral", "behavioural", "hr_behavioural"),
        "project_experience": ("project_experience", "projects", "experience", "project"),
        "skill_gap": ("skill_gap", "skill_gaps", "missing_skills", "gaps"),
        "technical": ("technical", "tech"),
    }
    out: Dict[str, Any] = {}
    for cat in INTERVIEW_CATEGORIES:
        for key in aliases[cat]:
            if key in raw:
                out[cat] = _clean_list(raw[key])
                break
        else:
            out[cat] = []
    out["source"] = source
    return out


# ─── Template generator (deterministic fallback) ──────────────────────────────

def _mentions(text: Any, skill: str) -> bool:
    return bool(text) and re.search(rf"(?<![a-z0-9]){re.escape(skill.lower())}(?![a-z0-9])", str(text).lower()) is not None


def _skill_question(skill: str, projects: List[Dict[str, Any]], jobs: List[Dict[str, Any]]) -> str:
    """Anchor a skill question in the project or job where the candidate used it."""
    for p in projects:
        if _mentions(p.get("description"), skill) or any(_mentions(t, skill) for t in p.get("technologies") or []):
            return (f"In '{p['name']}' you used {skill}. What was the hardest technical decision "
                    f"involving {skill}, and what alternatives did you consider?")
    for e in jobs:
        if _mentions(e.get("description"), skill):
            where = " at ".join(x for x in (e.get("job_title"), e.get("company")) if x)
            return f"As {where}, how exactly did you use {skill}, and what would you improve in that work today?"
    return f"Walk us through a production problem you solved using {skill}. What trade-offs did you make?"


def template_questions(candidate: Dict[str, Any], jd: Dict[str, Any]) -> Dict[str, Any]:
    title = jd.get("job_title") or "this role"
    matched = candidate.get("matched_required_skills") or []
    matched_pref = candidate.get("matched_preferred_skills") or []
    missing = candidate.get("missing_required_skills") or []
    missing_pref = candidate.get("missing_preferred_skills") or []
    skills = candidate.get("skills") or []
    projects = [p for p in (candidate.get("projects") or []) if p.get("name")]
    jobs = [e for e in (candidate.get("experience") or []) if e.get("job_title") or e.get("company")]

    technical: List[str] = []
    for s in (matched + matched_pref)[:3]:
        technical.append(_skill_question(s, projects, jobs))
    if len(matched) >= 2:
        technical.append(f"How would you combine {matched[0]} and {matched[1]} to build a key component of a {title} system?")
    if not technical:
        for s in skills[:2]:
            technical.append(f"How have you applied {s} in your work, and how would it help as a {title}?")
    if not technical:
        technical.append(f"Which technical skills do you consider most important for a {title}, and how have you used them?")
    technical.append(f"How do you test, debug and monitor the systems you build as a {title}?")

    hr = [
        f"Why are you interested in the {title} position, and what do you want to learn in your next role?",
        "Tell us about a time you disagreed with a teammate on a technical decision. How was it resolved?",
        "Describe a deadline you were at risk of missing. What did you do?",
        "How do you explain a complex technical result to non-technical stakeholders?",
    ]

    proj: List[str] = []
    for p in projects[:2]:
        proj.append(f"In your project '{p['name']}', what was your exact contribution and what would you do differently now?")
    for e in jobs[:2]:
        role = " at ".join(x for x in (e.get("job_title"), e.get("company")) if x)
        proj.append(f"As {role}, which result are you most proud of, and how did you measure its impact?")
    if not proj:
        proj.append(f"Describe the project most relevant to the {title} role that you have worked on end to end.")

    gap: List[str] = []
    for s in missing[:3]:
        gap.append(f"The role requires {s}, which is not listed on your resume. What is your exposure to it, and how would you get productive with it in the first month?")
    for s in missing_pref[: max(0, 2 - len(gap))]:
        gap.append(f"{s} is a plus for this team. Have you worked with anything similar?")
    if not gap:
        gap.append(f"Your profile covers the core requirements. Which area of the {title} role would you most like to deepen, and how?")

    return normalise(
        {"technical": technical, "hr_behavioral": hr, "project_experience": proj, "skill_gap": gap},
        source="template",
    )


# ─── LLM generator ────────────────────────────────────────────────────────────

def _llm_prompt(candidate: Dict[str, Any], jd: Dict[str, Any]) -> str:
    projects = "; ".join(p.get("name", "") for p in (candidate.get("projects") or [])[:4] if p.get("name"))
    jobs = "; ".join(
        " at ".join(x for x in (e.get("job_title"), e.get("company")) if x)
        for e in (candidate.get("experience") or [])[:4]
    )
    return f"""JOB TITLE: {jd.get('job_title', '')}
JOB REQUIRED SKILLS: {', '.join(jd.get('required_skills', [])) or 'None'}
JOB PREFERRED SKILLS: {', '.join(jd.get('preferred_skills', [])) or 'None'}
JOB RESPONSIBILITIES: {' | '.join(jd.get('responsibilities', [])[:5]) or 'None'}

CANDIDATE: {_name(candidate)}
CANDIDATE SKILLS: {', '.join((candidate.get('skills') or [])[:25]) or 'None listed'}
MATCHED REQUIRED SKILLS: {', '.join(candidate.get('matched_required_skills') or []) or 'None'}
MISSING REQUIRED SKILLS: {', '.join(candidate.get('missing_required_skills') or []) or 'None'}
MISSING PREFERRED SKILLS: {', '.join(candidate.get('missing_preferred_skills') or []) or 'None'}
PAST ROLES: {jobs or 'None listed'}
PROJECTS: {projects or 'None listed'}
FINAL SCORE: {candidate.get('final_score', 0):.1f}/100

Return the JSON now."""


def _ollama_questions(candidate: Dict[str, Any], jd: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:3b")
    try:
        resp = requests.post(
            f"{url}/api/generate",
            json={
                "model": model,
                "system": SYSTEM_PROMPT,
                "prompt": _llm_prompt(candidate, jd),
                "format": "json",
                "stream": False,
                "options": {"temperature": float(os.getenv("OLLAMA_TEMPERATURE", "0.2")), "num_predict": 700},
            },
            timeout=int(os.getenv("OLLAMA_TIMEOUT", "120")),
        )
        resp.raise_for_status()
        raw = json.loads(resp.json().get("response", "") or "{}")
    except (requests.RequestException, ValueError) as exc:
        logger.info(f"Ollama interview generation unavailable ({type(exc).__name__}); using template.")
        return None
    if not isinstance(raw, dict):
        return None
    result = normalise(raw, source="ollama")
    # Fill any category the LLM left empty from the template so output is complete.
    if any(not result[c] for c in INTERVIEW_CATEGORIES):
        fallback = template_questions(candidate, jd)
        for c in INTERVIEW_CATEGORIES:
            if not result[c]:
                result[c] = fallback[c]
    return result


def _ollama_reachable() -> bool:
    url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    try:
        return requests.get(f"{url}/api/tags", timeout=2).ok
    except requests.RequestException:
        return False


# ─── Public API ───────────────────────────────────────────────────────────────

def _divya_questions(candidate: Dict[str, Any], jd: Dict[str, Any], use_llm: bool) -> Optional[Dict[str, Any]]:
    """Divya's Interview Question Generation Agent, mapped onto the contract."""
    from integration import divya_interview_adapter as adapter

    module = adapter.load_module()
    if module is None:
        return None
    mapped = adapter.generate(module, candidate, jd, use_llm=use_llm)
    if mapped is None:
        return None
    kit = mapped.pop("kit")
    result = normalise(mapped, source=f"divya:{kit.get('source', 'unknown')}")
    # Her agent asks technical questions about skill gaps. When every technical
    # question is a gap question, add questions on the candidate's own skills
    # from the template so the "technical" category is never empty.
    supplemented = []
    template = None
    for cat in INTERVIEW_CATEGORIES:
        if not result[cat]:
            template = template or template_questions(candidate, jd)
            result[cat] = template[cat]
            supplemented.append(cat)
    result["supplemented_from_template"] = supplemented
    result["kit"] = kit
    return result


def _agent_choice() -> str:
    """INTERVIEW_AGENT: 'divya' (default, the team's agent) or 'builtin'."""
    return os.getenv("INTERVIEW_AGENT", "divya").strip().lower()


def generate_questions(candidate: Dict[str, Any], jd: Dict[str, Any], use_llm: bool = True) -> Dict[str, Any]:
    """Questions for one candidate. Never raises; always returns a valid structure.

    Order: INTERVIEW_AGENT_MODULE (explicit plug-in) -> Divya's agent -> local
    Ollama -> deterministic template.
    """
    external = os.getenv("INTERVIEW_AGENT_MODULE")
    result: Optional[Dict[str, Any]] = None
    try:
        if external:
            module = importlib.import_module(external)
            result = normalise(module.generate_questions(candidate, jd), source=f"external:{external}")
        elif _agent_choice() == "divya":
            result = _divya_questions(candidate, jd, use_llm=use_llm)
        if result is None and not external and use_llm and _agent_choice() != "divya":
            result = _ollama_questions(candidate, jd)
    except Exception:
        logger.exception(f"Interview agent failed for '{candidate.get('filename')}'; using template.")
        result = None

    if result is None or validate_interview_questions(result):
        result = template_questions(candidate, jd)
    return result


def generate_all_questions(candidates: List[Dict[str, Any]], jd: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Attach ``interview_questions`` to every ranked candidate.

    Only the top INTERVIEW_LLM_TOP_N candidates may use an LLM (Divya's API
    model or local Ollama); the rest use deterministic generators so a
    100-resume batch stays fast and does not send every resume to an LLM.
    """
    top_n = int(os.getenv("INTERVIEW_LLM_TOP_N", "10"))
    llm_enabled = os.getenv("INTERVIEW_USE_LLM", "1") != "0" and not os.getenv("INTERVIEW_AGENT_MODULE")
    if _agent_choice() == "divya":
        llm_ok = llm_enabled  # Divya's agent decides by itself whether an API key is configured
    else:
        llm_ok = llm_enabled and _ollama_reachable()
    for c in candidates:
        rank = c.get("rank") or 10**9
        c["interview_questions"] = generate_questions(c, jd, use_llm=llm_ok and rank <= top_n)
    return candidates
