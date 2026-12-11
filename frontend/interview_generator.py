"""
Interview question generator for the HR Dashboard & Interview Prep Assistant.

Uses an OpenAI-compatible LLM client (works with OpenAI / Groq / Gemini OpenAI
compatibility endpoints) when an API key is available. Falls back to a deterministic,
JD-grounded question generator when no API key is configured.

Grounding rules (used in both LLM prompt and fallback):
- Questions must reference the job title/description context.
- Technical questions must focus on missing skills / skill gaps.
- Project deep-dive questions must reference the candidate's actual projects.
- Behavioral questions must align with role expectations.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from typing import Any

from dotenv import load_dotenv

load_dotenv()

# Optional OpenAI-compatible client (OpenAI/Groq/Gemini OpenAI endpoint).
try:
    from openai import OpenAI  # type: ignore
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore


def _get_llm_client_and_model() -> tuple[Any | None, str | None, str]:
    """
    Resolve an OpenAI-compatible client based on available environment variables.

    Supported env vars:
    - OPENAI_API_KEY (+ optional OPENAI_BASE_URL, OPENAI_MODEL)
    - GROQ_API_KEY (+ optional GROQ_MODEL) uses Groq OpenAI-compatible endpoint
    - GEMINI_API_KEY (+ optional GEMINI_MODEL) uses Gemini OpenAI-compatible endpoint

    Returns:
        (client, model, provider_name). client/model are None when unavailable.
    """
    if OpenAI is None:
        return None, None, "unavailable"

    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

    if groq_key:
        client = OpenAI(api_key=groq_key, base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"))
        model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        return client, model, "groq"

    if gemini_key:
        client = OpenAI(
            api_key=gemini_key,
            base_url=os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"),
        )
        model = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
        return client, model, "gemini"

    if openai_key:
        base_url = os.getenv("OPENAI_BASE_URL")  # None uses OpenAI default
        client = OpenAI(api_key=openai_key, base_url=base_url) if base_url else OpenAI(api_key=openai_key)
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        return client, model, "openai"

    return None, None, "none"


def _clean_json_text(text: str) -> dict[str, Any]:
    """Parse JSON from model output, tolerating fenced code blocks."""
    text = (text or "").strip()
    if not text:
        raise ValueError("Empty LLM response.")
    # Strip markdown fences if present.
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    # Fallback: extract first JSON object.
    if not text.startswith("{"):
        obj_match = re.search(r"(\{.*\})", text, flags=re.DOTALL)
        if obj_match:
            text = obj_match.group(1)
    return json.loads(text)


def _normalize_question(item: dict[str, Any], default_difficulty: str, default_focus: str) -> dict[str, Any]:
    """Normalize a question object to the UI/PDF schema."""
    q = str(item.get("question", "")).strip()
    difficulty = str(item.get("difficulty", default_difficulty)).strip().title()
    if difficulty not in {"Easy", "Medium", "Hard"}:
        difficulty = default_difficulty
    key_points = item.get("evaluation_key_points") or item.get("key_points") or []
    if isinstance(key_points, str):
        key_points = [key_points]
    key_points = [str(p).strip() for p in key_points if str(p).strip()]
    if not key_points:
        key_points = ["Look for a clear, specific answer with evidence and role-relevant reasoning."]
    return {
        "question": q,
        "difficulty": difficulty,
        "focus_area": str(item.get("focus_area", default_focus)).strip() or default_focus,
        "evaluation_key_points": key_points[:5],
    }



def _fallback_job_description(job: dict[str, Any]) -> str:
    """Generate a clean, structured JD template when no LLM is configured."""
    title = (job.get("title") or "Role").strip()
    department = (job.get("department") or "the team").strip()
    location = (job.get("location") or "Remote / On-site").strip()
    exp = (job.get("experience_level") or "As required").strip()
    skills = [s.strip() for s in (job.get("required_skills") or []) if str(s).strip()]
    skills_text = ", ".join(skills) if skills else "relevant technical and professional skills"
    core = skills[:6] if skills else ["core domain skills", "problem solving", "collaboration"]
    preferred = skills[6:10] if len(skills) > 6 else ["Relevant certifications", "Cloud/platform exposure", "Strong communication and ownership mindset"]

    responsibilities = [
        f"Design, build, and deliver high-quality solutions as a {title} within the {department} team.",
        f"Apply {core[0] if core else 'core skills'} and related tools to solve real business problems.",
        "Collaborate with cross-functional stakeholders to gather requirements and deliver outcomes.",
        "Write clean, maintainable, and well-documented work artifacts/code.",
        "Participate in reviews, testing, and continuous improvement of team processes.",
        "Communicate progress, risks, and technical trade-offs clearly.",
    ]
    # Tailor a couple of bullets based on skills
    skill_bullets = []
    for s in core[:4]:
        skill_bullets.append(f"Use {s} hands-on to implement and improve product/features.")
    # Merge with cap
    resp = responsibilities[:2] + skill_bullets[:3] + responsibilities[2:4]
    resp = resp[:6]

    req_lines = [f"- {s}" for s in (skills[:10] if skills else ["Relevant degree or equivalent practical experience", "Strong problem-solving skills"])]
    if not any("experience" in r.lower() for r in req_lines):
        req_lines.insert(0, f"- {exp} of relevant experience (projects/internships acceptable where applicable).")
    pref_lines = [f"- {p}" for p in preferred]
    if len(pref_lines) < 3:
        pref_lines += ["- Experience working in agile/cross-functional teams.", "- Portfolio, GitHub, or project examples demonstrating impact."]

    return f"""{title} ({exp}, {location})

## About the Role
We are looking for a {title} to join our {department} team in {location}. In this role, you will work on meaningful projects, collaborate with stakeholders, and apply {skills_text} to deliver reliable, high-impact results. This is an opportunity for a motivated professional to grow while contributing to real business outcomes.

## Key Responsibilities
{chr(10).join(f"- {r}" for r in resp)}

## Required Skills & Qualifications
{chr(10).join(req_lines)}

## Preferred Skills (Nice to Have)
{chr(10).join(pref_lines[:5])}

## What We Offer
- Opportunity to work on impactful, real-world problems.
- Collaborative team environment with learning and growth.
- Competitive compensation and benefits.
""".strip()


def generate_job_description(job: dict[str, Any]) -> dict[str, Any]:
    """
    Generate a professional job description from role details.
    Uses LLM when configured; falls back to a structured template.
    """
    client, model, provider = _get_llm_client_and_model()
    title = (job.get("title") or "Role").strip()
    department = (job.get("department") or "General").strip()
    location = (job.get("location") or "Remote").strip()
    exp = (job.get("experience_level") or "Not specified").strip()
    skills = [str(s).strip() for s in (job.get("required_skills") or []) if str(s).strip()]
    skills_text = ", ".join(skills) if skills else "Not specified"

    if client is not None and model is not None:
        prompt = f"""
Write a complete, professional job description in clean Markdown. Use ONLY the details provided; do not invent company names.

DETAILS:
- Job Title: {title}
- Department: {department}
- Location: {location}
- Experience Level: {exp}
- Required Skills: {skills_text}

REQUIRED SECTIONS (use these exact headings):
## About the Role
(2-4 sentences)

## Key Responsibilities
(5-7 bullet points, specific and action-oriented)

## Required Skills & Qualifications
(bullet points; include the required skills and experience level)

## Preferred Skills (Nice to Have)
(3-5 bullet points)

## What We Offer
(2-4 bullet points, generic but professional)

Return only the job description content.
""".strip()
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=0.5,
                messages=[
                    {"role": "system", "content": "You write clear, professional job descriptions. Return only the JD text in Markdown."},
                    {"role": "user", "content": prompt},
                ],
            )
            content = (response.choices[0].message.content or "").strip()
            if len(content) > 120:
                return {"description": content, "source": "llm", "provider": provider, "model": model}
        except Exception:
            pass

    return {
        "description": _fallback_job_description(job),
        "source": "template",
        "provider": provider,
        "model": model,
    }

def _build_prompt(job: dict[str, Any], candidate: dict[str, Any]) -> str:
    """Build a strict, grounded prompt for interview question generation."""
    required_skills = job.get("required_skills", [])
    missing_skills = candidate.get("missing_skills", [])
    matched_skills = candidate.get("matched_skills", [])
    projects = candidate.get("projects", [])
    schema = {
        "technical": [
            {
                "question": "string",
                "difficulty": "Easy|Medium|Hard",
                "focus_area": "missing skill or JD requirement",
                "evaluation_key_points": ["string", "string"],
            }
        ],
        "project_deep_dive": [
            {
                "question": "string",
                "difficulty": "Easy|Medium|Hard",
                "focus_area": "project name/topic",
                "evaluation_key_points": ["string", "string"],
            }
        ],
        "behavioral": [
            {
                "question": "string",
                "difficulty": "Easy|Medium|Hard",
                "focus_area": "competency",
                "evaluation_key_points": ["string", "string"],
            }
        ],
    }

    return f"""
You are an expert technical interviewer. Generate a tailored interview kit in STRICT JSON only (no markdown).

GROUNDING (must follow):
- Use ONLY the job description and candidate context below.
- Technical questions MUST focus on missing skills / skill gaps and JD-required skills.
- Project deep-dive questions MUST reference the candidate's listed projects/resume summary.
- Behavioral questions MUST be relevant to the role and observed gaps (e.g., communication, ownership).
- Do not invent candidate employers/projects not listed. If projects are sparse, ask about the listed resume summary.
- Include evaluation key points that help an interviewer score the answer.

JOB CONTEXT:
- Title: {job.get('title')}
- Experience level: {job.get('experience_level')}
- Required skills: {', '.join(required_skills) if required_skills else 'N/A'}
- Description: {job.get('description')}

CANDIDATE CONTEXT:
- Name: {candidate.get('name')}
- Experience: {candidate.get('years_experience')} years
- Overall score: {candidate.get('overall_score')}
- Matched skills: {', '.join(matched_skills) if matched_skills else 'N/A'}
- Missing skills (skill gaps): {', '.join(missing_skills) if missing_skills else 'None'}
- Projects: {json.dumps(projects, ensure_ascii=False)}
- Resume summary: {candidate.get('resume_summary', '')}
- Upskilling recommendations: {json.dumps(candidate.get('upskilling_recommendations', []), ensure_ascii=False)}

OUTPUT JSON SCHEMA:
{json.dumps(schema, ensure_ascii=False)}

COUNTS:
- technical: 4 questions
- project_deep_dive: 3 questions
- behavioral: 3 questions
""".strip()


def _fallback_technical(job: dict[str, Any], candidate: dict[str, Any]) -> list[dict[str, Any]]:
    """Generate grounded technical questions focused on missing skills."""
    title = job.get("title", "the role")
    missing = candidate.get("missing_skills", []) or []
    required = job.get("required_skills", []) or []
    focus_skills = missing[:4] if missing else required[:4]
    if not focus_skills:
        focus_skills = ["problem solving"]

    templates = [
        ("Easy", "Can you explain the fundamentals of {skill} and where you have used it (or how you would apply it) for a {title} role?"),
        ("Medium", "How would you use {skill} to solve a real problem in a {title} project? Walk through your approach and trade-offs."),
        ("Hard", "Imagine a production issue involving {skill} in a {title} system. How would you debug, fix, and prevent it from recurring?"),
        ("Medium", "What practical steps would you take in the next 30 days to close your gap in {skill} and demonstrate capability for this {title} position?"),
    ]

    questions: list[dict[str, Any]] = []
    for i, skill in enumerate(focus_skills):
        difficulty, tmpl = templates[min(i, len(templates) - 1)]
        questions.append(
            {
                "question": tmpl.format(skill=skill, title=title),
                "difficulty": difficulty,
                "focus_area": f"Skill gap: {skill}",
                "evaluation_key_points": [
                    f"Demonstrates clear understanding of {skill} concepts.",
                    "Gives concrete examples or a realistic implementation plan.",
                    "Explains trade-offs, constraints, or validation steps.",
                    "Connects the answer to the job's requirements.",
                ],
            }
        )
    return questions


def _fallback_project_deep_dive(job: dict[str, Any], candidate: dict[str, Any]) -> list[dict[str, Any]]:
    """Generate project deep-dive questions grounded in candidate projects."""
    projects = candidate.get("projects", []) or []
    title = job.get("title", "this role")
    questions: list[dict[str, Any]] = []

    if projects:
        for i, project in enumerate(projects[:3]):
            difficulty = ["Easy", "Medium", "Hard"][min(i, 2)]
            questions.append(
                {
                    "question": (
                        f"In your project \"{project}\", what was your specific contribution, "
                        f"what technical challenge did you face, and how did you measure success?"
                    ),
                    "difficulty": difficulty,
                    "focus_area": "Project ownership and impact",
                    "evaluation_key_points": [
                        "Clearly explains personal ownership vs team contribution.",
                        "Describes technical decisions and problem-solving approach.",
                        "Provides measurable outcomes (latency, accuracy, adoption, cost, etc.).",
                        f"Relates lessons learned to the {title} role.",
                    ],
                }
            )
    else:
        questions.append(
            {
                "question": f"Describe a project most relevant to the {title} role. What problem did you solve and what was your contribution?",
                "difficulty": "Easy",
                "focus_area": "Relevant project experience",
                "evaluation_key_points": ["Clarity of problem statement", "Personal contribution", "Outcome/impact"],
            }
        )

    # Ensure exactly 3 questions.
    while len(questions) < 3:
        questions.append(
            {
                "question": (
                    f"If you had to extend one of your past projects for a production {title} use case, "
                    "what would you improve first (reliability, scalability, security, or UX) and why?"
                ),
                "difficulty": "Medium",
                "focus_area": "Production thinking",
                "evaluation_key_points": [
                    "Shows prioritization and production mindset.",
                    "Considers trade-offs and risk.",
                    "Gives practical next steps.",
                ],
            }
        )
    return questions[:3]


def _fallback_behavioral(job: dict[str, Any], candidate: dict[str, Any]) -> list[dict[str, Any]]:
    """Generate behavioral questions aligned to role and candidate gaps."""
    title = job.get("title", "this role")
    missing = candidate.get("missing_skills", []) or []
    communication_gap = any("communication" in s.lower() for s in missing)
    questions: list[dict[str, Any]] = [
        {
            "question": f"Tell me about a time you had to learn a new skill quickly to deliver on a project. How does that prepare you for this {title} role?",
            "difficulty": "Easy",
            "focus_area": "Learning agility",
            "evaluation_key_points": [
                "Shows structured learning approach.",
                "Demonstrates adaptability and ownership.",
                "Connects learning to job requirements.",
            ],
        },
        {
            "question": "Describe a situation where a project did not go as planned. What did you do, and what was the outcome?",
            "difficulty": "Medium",
            "focus_area": "Problem solving and ownership",
            "evaluation_key_points": [
                "Uses a clear STAR-style response.",
                "Takes accountability and shows problem-solving.",
                "Shares measurable outcome and lessons learned.",
            ],
        },
        {
            "question": (
                "Give an example of how you explained a technical decision to a non-technical stakeholder. "
                "What was the result?"
                if communication_gap
                else f"How do you collaborate with cross-functional teammates (PM/design/QA) when building features for a {title} team?"
            ),
            "difficulty": "Medium",
            "focus_area": "Communication / collaboration",
            "evaluation_key_points": [
                "Communicates clearly and empathetically.",
                "Tailors message to audience.",
                "Shows positive team or stakeholder outcome.",
            ],
        },
    ]
    return questions


def generate_interview_kit(job: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """
    Generate a tailored interview kit for a candidate.

    Args:
        job: Job dict (title, description, required_skills, etc.).
        candidate: Candidate dict (matched/missing skills, projects, scores, etc.).

    Returns:
        Dict with keys: job_id, candidate_id, generated_at, source, provider, model,
        sections{technical, project_deep_dive, behavioral}.
    """
    client, model, provider = _get_llm_client_and_model()
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Try LLM generation first when configured.
    if client is not None and model is not None:
        try:
            prompt = _build_prompt(job, candidate)
            response = client.chat.completions.create(
                model=model,
                temperature=0.4,
                messages=[
                    {"role": "system", "content": "You generate structured interview kits. Return valid JSON only."},
                    {"role": "user", "content": prompt},
                ],
            )
            content = response.choices[0].message.content or ""
            parsed = _clean_json_text(content)

            technical = [
                _normalize_question(x, "Medium", "Skill gap")
                for x in (parsed.get("technical") or [])[:4]
                if isinstance(x, dict) and str(x.get("question", "")).strip()
            ]
            project = [
                _normalize_question(x, "Medium", "Project deep-dive")
                for x in (parsed.get("project_deep_dive") or [])[:3]
                if isinstance(x, dict) and str(x.get("question", "")).strip()
            ]
            behavioral = [
                _normalize_question(x, "Medium", "Behavioral")
                for x in (parsed.get("behavioral") or [])[:3]
                if isinstance(x, dict) and str(x.get("question", "")).strip()
            ]

            # Fill any missing sections with grounded fallback to keep output complete.
            if len(technical) < 4:
                technical.extend(_fallback_technical(job, candidate)[len(technical):4])
            if len(project) < 3:
                project.extend(_fallback_project_deep_dive(job, candidate)[len(project):3])
            if len(behavioral) < 3:
                behavioral.extend(_fallback_behavioral(job, candidate)[len(behavioral):3])

            return {
                "job_id": job.get("job_id"),
                "candidate_id": candidate.get("candidate_id"),
                "candidate_name": candidate.get("name"),
                "job_title": job.get("title"),
                "generated_at": generated_at,
                "source": "llm",
                "provider": provider,
                "model": model,
                "sections": {
                    "technical": technical[:4],
                    "project_deep_dive": project[:3],
                    "behavioral": behavioral[:3],
                },
            }
        except Exception:
            # Fall back gracefully to deterministic generator.
            pass

    # Fallback generator (no API key or LLM failure).
    return {
        "job_id": job.get("job_id"),
        "candidate_id": candidate.get("candidate_id"),
        "candidate_name": candidate.get("name"),
        "job_title": job.get("title"),
        "generated_at": generated_at,
        "source": "fallback",
        "provider": provider,
        "model": model,
        "sections": {
            "technical": _fallback_technical(job, candidate),
            "project_deep_dive": _fallback_project_deep_dive(job, candidate),
            "behavioral": _fallback_behavioral(job, candidate),
        },
    }
