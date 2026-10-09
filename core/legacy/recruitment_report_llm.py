"""
Recruitment Report LLM - LangFlow Custom Component
Generates a professional recruitment screening report using Ollama (qwen2.5-coder:3b).
The LLM only explains existing deterministic results — it does NOT decide the shortlist.
Falls back to a deterministic template if Ollama is unavailable.
"""
import os
import json
import logging
import requests
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

try:
    from lfx.custom import Component
    from lfx.io import DataInput, StrInput, FloatInput, IntInput, Output
    from lfx.schema import Data
    _LANGFLOW_AVAILABLE = True
except ImportError:
    _LANGFLOW_AVAILABLE = False
    class Component: pass  # type: ignore
    class Data:  # type: ignore
        def __init__(self, data=None): self.data = data or {}

# ─── Configuration ─────────────────────────────────────────────────────────────
DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:3b")
DEFAULT_TEMPERATURE = float(os.environ.get("OLLAMA_TEMPERATURE", "0.1"))
DEFAULT_TIMEOUT = int(os.environ.get("OLLAMA_TIMEOUT", "180"))

RECRUITMENT_REPORT_SYSTEM_PROMPT = """You are a senior HR recruitment analyst writing a professional screening report.

CRITICAL RULES (follow strictly):
1. Use ONLY the provided candidate and scoring data.
2. Do NOT invent or infer facts not present in the data.
3. Do NOT modify numerical scores, rankings, or the shortlist.
4. The shortlist is determined by the deterministic ranking system — you are only explaining it.
5. Do NOT hallucinate candidate information.
6. If information is missing, state it is unavailable.
7. Write in professional, concise HR report style.
"""


def _build_report_prompt(
    candidates: List[Dict[str, Any]],
    jd_data: Dict[str, Any],
    top_n: int = 5,
) -> str:
    """Build the prompt for recruitment report generation."""
    job_title = jd_data.get("job_title", "Unknown Position")
    total_candidates = len(candidates)
    required_skills = jd_data.get("required_skills", [])

    # Build candidate overview
    candidate_overview = []
    for c in candidates[:10]:  # Top 10 max
        name = c.get("personal_info", {}).get("name") or c.get("filename", "Unknown")
        rank = c.get("rank", "N/A")
        final_score = c.get("final_score", 0)
        semantic = c.get("semantic_score", 0)
        req_skill = c.get("required_skill_score", 0)
        matched_req = c.get("matched_required_skills", [])
        missing_req = c.get("missing_required_skills", [])
        exp_score = c.get("experience_score", 0)

        candidate_overview.append(
            f"#{rank}. {name} | Score: {final_score:.1f}/100 | "
            f"Semantic: {semantic:.0f} | Required Skills: {req_skill:.0f} | "
            f"Experience: {exp_score:.0f} | "
            f"Matched: [{', '.join(matched_req[:3])}] | "
            f"Missing: [{', '.join(missing_req[:3])}]"
        )

    # Determine shortlist (top N by deterministic ranking — LLM does NOT choose this)
    shortlisted = [
        f"#{c.get('rank')} {c.get('personal_info', {}).get('name') or c.get('filename', 'Unknown')} "
        f"(Score: {c.get('final_score', 0):.1f})"
        for c in candidates[:top_n]
    ]

    prompt = f"""Write a professional recruitment screening report for the following hiring scenario.

JOB TITLE: {job_title}
TOTAL CANDIDATES EVALUATED: {total_candidates}
REQUIRED SKILLS: {', '.join(required_skills[:10]) if required_skills else 'Not specified'}

CANDIDATE RANKING (use ONLY this data):
{chr(10).join(candidate_overview)}

SHORTLIST (determined by deterministic ranking system — do NOT change this):
{chr(10).join(shortlisted)}

Write a professional recruitment report including:
1. Brief overview of the screening
2. Top candidate strengths
3. Key skill gaps observed
4. Experience relevance observations
5. Recommended shortlist (use the exact shortlist above — do NOT modify it)
6. General observations for the hiring team

Keep the report concise, professional, and grounded in the data above only.
Do not include these instructions in the output.

RECRUITMENT SCREENING REPORT:"""

    return prompt


def _generate_with_ollama(
    prompt: str,
    system_prompt: str,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    timeout: int = DEFAULT_TIMEOUT,
) -> Optional[str]:
    """Call Ollama API for text generation."""
    try:
        response = requests.post(
            f"{ollama_url}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "system": system_prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": 800,
                },
            },
            timeout=timeout,
        )
        response.raise_for_status()
        return response.json().get("response", "").strip()
    except requests.exceptions.ConnectionError:
        logger.warning(f"Ollama not available at {ollama_url}. Using fallback.")
        return None
    except Exception as e:
        logger.error(f"Ollama report generation error: {e}")
        return None


def _deterministic_report_fallback(
    candidates: List[Dict[str, Any]],
    jd_data: Dict[str, Any],
    top_n: int = 5,
) -> str:
    """Generate a deterministic report when Ollama is unavailable."""
    job_title = jd_data.get("job_title", "Unknown Position")
    total = len(candidates)
    required_skills = jd_data.get("required_skills", [])

    lines = [
        "=" * 60,
        "RECRUITMENT SCREENING REPORT",
        "=" * 60,
        "",
        f"Job Title: {job_title}",
        f"Total Candidates Evaluated: {total}",
        f"Required Skills: {', '.join(required_skills[:8]) if required_skills else 'Not specified'}",
        "",
        "TOP CANDIDATES:",
        "-" * 40,
    ]

    for c in candidates[:top_n]:
        name = c.get("personal_info", {}).get("name") or c.get("filename", "Unknown")
        rank = c.get("rank", "N/A")
        final_score = c.get("final_score", 0)
        req_score = c.get("required_skill_score", 0)
        sem_score = c.get("semantic_score", 0)
        matched = c.get("matched_required_skills", [])
        missing = c.get("missing_required_skills", [])

        lines.append(f"#{rank}. {name}")
        lines.append(f"    Overall Score: {final_score:.1f}/100")
        lines.append(f"    Semantic Match: {sem_score:.0f}/100 | Required Skills: {req_score:.0f}/100")
        if matched:
            lines.append(f"    Strengths: {', '.join(matched[:5])}")
        if missing:
            lines.append(f"    Gaps: {', '.join(missing[:3])}")
        lines.append("")

    # Summary stats
    if candidates:
        avg_score = sum(c.get("final_score", 0) for c in candidates) / total
        top_score = candidates[0].get("final_score", 0) if candidates else 0
        lines.append("-" * 40)
        lines.append(f"Average Score: {avg_score:.1f}/100")
        lines.append(f"Top Score: {top_score:.1f}/100")
        lines.append("")

    lines.append("RECOMMENDED SHORTLIST:")
    lines.append("-" * 40)
    for c in candidates[:top_n]:
        name = c.get("personal_info", {}).get("name") or c.get("filename", "Unknown")
        rank = c.get("rank", "N/A")
        final_score = c.get("final_score", 0)
        lines.append(f"  #{rank}. {name} — {final_score:.1f}/100")

    lines.append("")
    lines.append("Note: Rankings determined by weighted scoring system.")
    lines.append("Weights: Semantic(50%) + Required Skills(30%) + Preferred Skills(10%) + Experience(10%)")

    return "\n".join(lines)


def generate_recruitment_report(
    candidates: List[Dict[str, Any]],
    jd_data: Dict[str, Any],
    top_n: int = 5,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
) -> str:
    """
    Generate a recruitment report.
    Uses Ollama if available, falls back to deterministic template.
    """
    prompt = _build_report_prompt(candidates, jd_data, top_n=top_n)

    report = _generate_with_ollama(
        prompt=prompt,
        system_prompt=RECRUITMENT_REPORT_SYSTEM_PROMPT,
        ollama_url=ollama_url,
        model=model,
        temperature=temperature,
    )

    if not report:
        logger.info("Using deterministic fallback for recruitment report.")
        report = _deterministic_report_fallback(candidates, jd_data, top_n=top_n)

    return report


# ─── LangFlow Component ────────────────────────────────────────────────────────

if _LANGFLOW_AVAILABLE:
    class RecruitmentReportLLMComponent(Component):
        """
        LangFlow Custom Component: Recruitment Report LLM
        
        Generates a professional recruitment screening report using Ollama.
        LLM only explains results — it does NOT choose the shortlist.
        Falls back to deterministic template if Ollama is unavailable.
        """
        display_name = "Recruitment Report (LLM)"
        description = "Generates a professional recruitment report using Ollama qwen2.5-coder:3b."
        icon = "FileText"
        name = "RecruitmentReportLLMComponent"

        inputs = [
            DataInput(
                name="summarized_data",
                display_name="Candidates with Summaries",
                info="Data from CandidateSummaryLLMComponent.",
            ),
            StrInput(
                name="ollama_url",
                display_name="Ollama Base URL",
                value=DEFAULT_OLLAMA_URL,
            ),
            StrInput(
                name="ollama_model",
                display_name="Ollama Model",
                value=DEFAULT_MODEL,
            ),
            FloatInput(
                name="temperature",
                display_name="Temperature",
                value=DEFAULT_TEMPERATURE,
            ),
            IntInput(
                name="shortlist_size",
                display_name="Shortlist Size",
                value=5,
                info="Number of candidates to include in the shortlist.",
            ),
        ]

        outputs = [
            Output(
                display_name="Report Data",
                name="report_data",
                method="generate_report_component",
            ),
        ]

        def generate_report_component(self) -> Data:
            """Generate the recruitment report."""
            data = self.summarized_data
            if isinstance(data, Data):
                candidates = data.data.get("candidates", [])
                jd_data = data.data.get("processed_jd", {})
            elif isinstance(data, dict):
                candidates = data.get("candidates", [])
                jd_data = data.get("processed_jd", {})
            else:
                return Data(data={"candidates": [], "processed_jd": {}, "recruitment_report": ""})

            report = generate_recruitment_report(
                candidates=candidates,
                jd_data=jd_data,
                top_n=self.shortlist_size,
                ollama_url=self.ollama_url,
                model=self.ollama_model,
                temperature=self.temperature,
            )

            logger.info("Recruitment report generated.")

            return Data(data={
                "candidates": candidates,
                "processed_jd": jd_data,
                "recruitment_report": report,
            })
