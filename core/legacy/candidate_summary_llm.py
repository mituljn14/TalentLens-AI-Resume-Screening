"""
Candidate Summary LLM - LangFlow Custom Component
Generates AI-powered candidate summaries using Ollama (qwen2.5-coder:3b).
The LLM only generates text — it does NOT modify scores or rankings.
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
    from lfx.io import DataInput, StrInput, FloatInput, Output
    from lfx.schema import Data
    _LANGFLOW_AVAILABLE = True
except ImportError:
    _LANGFLOW_AVAILABLE = False
    class Component: pass  # type: ignore
    class Data:  # type: ignore
        def __init__(self, data=None): self.data = data or {}

# ─── Ollama Configuration ──────────────────────────────────────────────────────
DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:3b")
DEFAULT_TEMPERATURE = float(os.environ.get("OLLAMA_TEMPERATURE", "0.1"))
DEFAULT_TIMEOUT = int(os.environ.get("OLLAMA_TIMEOUT", "120"))


# ─── LLM Prompt Builder ────────────────────────────────────────────────────────

CANDIDATE_SUMMARY_SYSTEM_PROMPT = """You are a professional HR analyst writing candidate assessment summaries.

CRITICAL RULES (follow strictly):
1. Use ONLY the candidate and scoring information provided below.
2. Do NOT invent or infer facts not present in the provided data.
3. Do NOT modify numerical scores or rankings.
4. Do NOT hallucinate skills, experience, or education not listed.
5. If information is missing, state it is unavailable.
6. Write a concise professional summary in 2-4 sentences.
7. Mention the final score, key strengths, and any critical gaps.
"""

def _build_candidate_prompt(candidate: Dict[str, Any], job_title: str) -> str:
    """Build the prompt for a single candidate summary."""
    name = candidate.get("personal_info", {}).get("name") or candidate.get("filename", "Unknown")
    final_score = candidate.get("final_score", 0)
    semantic_score = candidate.get("semantic_score", 0)
    required_skill_score = candidate.get("required_skill_score", 0)
    preferred_skill_score = candidate.get("preferred_skill_score", 0)
    experience_score = candidate.get("experience_score", 0)
    rank = candidate.get("rank", "N/A")

    matched_required = candidate.get("matched_required_skills", [])
    missing_required = candidate.get("missing_required_skills", [])
    matched_preferred = candidate.get("matched_preferred_skills", [])

    education = candidate.get("education", [])
    education_summary = "; ".join(
        f"{e.get('degree', '')} from {e.get('institution', '')}"
        for e in education[:2] if e.get("degree") or e.get("institution")
    ) or "Not specified"

    experience = candidate.get("experience", [])
    exp_summary = "; ".join(
        f"{e.get('job_title', '')} at {e.get('company', '')}"
        for e in experience[:3] if e.get("job_title") or e.get("company")
    ) or "Not specified"

    projects = candidate.get("projects", [])
    proj_summary = "; ".join(p.get("name", "") for p in projects[:3] if p.get("name")) or "Not specified"

    prompt = f"""Write a concise professional candidate summary (2-4 sentences) for the following candidate applying for the role of {job_title}.

CANDIDATE INFORMATION (use ONLY this data):
- Name: {name}
- Rank: #{rank}
- Final Score: {final_score:.1f}/100
- Semantic Match Score: {semantic_score:.1f}/100
- Required Skill Score: {required_skill_score:.1f}/100
- Preferred Skill Score: {preferred_skill_score:.1f}/100
- Experience Relevance Score: {experience_score:.1f}/100
- Matched Required Skills: {', '.join(matched_required) if matched_required else 'None'}
- Missing Required Skills: {', '.join(missing_required) if missing_required else 'None'}
- Matched Preferred Skills: {', '.join(matched_preferred[:5]) if matched_preferred else 'None'}
- Education: {education_summary}
- Work Experience: {exp_summary}
- Projects: {proj_summary}

Write the candidate summary now (do not include these instructions in the output):"""

    return prompt


def _generate_with_ollama(
    prompt: str,
    system_prompt: str,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    timeout: int = DEFAULT_TIMEOUT,
) -> Optional[str]:
    """
    Call Ollama API to generate text.
    Returns None if Ollama is unavailable.
    """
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
                    "num_predict": 300,
                },
            },
            timeout=timeout,
        )
        response.raise_for_status()
        data = response.json()
        return data.get("response", "").strip()
    except requests.exceptions.ConnectionError:
        logger.warning(f"Ollama not available at {ollama_url}. Using fallback.")
        return None
    except requests.exceptions.Timeout:
        logger.warning(f"Ollama request timed out after {timeout}s. Using fallback.")
        return None
    except Exception as e:
        logger.error(f"Ollama generation error: {e}")
        return None


def _deterministic_summary_fallback(candidate: Dict[str, Any], job_title: str) -> str:
    """
    Deterministic Python template for candidate summary when Ollama is unavailable.
    """
    name = candidate.get("personal_info", {}).get("name") or candidate.get("filename", "Unknown Candidate")
    final_score = candidate.get("final_score", 0)
    rank = candidate.get("rank", "N/A")
    required_skill_score = candidate.get("required_skill_score", 0)
    matched_required = candidate.get("matched_required_skills", [])
    missing_required = candidate.get("missing_required_skills", [])
    experience_score = candidate.get("experience_score", 0)

    # Determine strength level
    if final_score >= 80:
        strength = "strong"
    elif final_score >= 60:
        strength = "moderate"
    else:
        strength = "limited"

    summary_parts = [
        f"{name} is a {strength} match for the {job_title} role with an overall score of {final_score:.1f}/100 (Rank #{rank})."
    ]

    if matched_required:
        top_skills = ", ".join(matched_required[:5])
        summary_parts.append(f"The candidate demonstrates proficiency in {top_skills}.")

    if missing_required:
        gaps = ", ".join(missing_required[:3])
        summary_parts.append(f"Key gaps include: {gaps}.")

    if experience_score >= 70:
        summary_parts.append(f"Their work experience shows strong relevance to the role (experience score: {experience_score:.0f}/100).")
    elif experience_score >= 40:
        summary_parts.append(f"Their work experience shows moderate relevance (experience score: {experience_score:.0f}/100).")

    return " ".join(summary_parts)


def generate_candidate_summary(
    candidate: Dict[str, Any],
    job_title: str,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
) -> str:
    """
    Generate a summary for a single candidate.
    Uses Ollama if available, falls back to template otherwise.
    """
    prompt = _build_candidate_prompt(candidate, job_title)
    
    # Try Ollama first
    summary = _generate_with_ollama(
        prompt=prompt,
        system_prompt=CANDIDATE_SUMMARY_SYSTEM_PROMPT,
        ollama_url=ollama_url,
        model=model,
        temperature=temperature,
    )
    
    # Fallback if Ollama unavailable
    if not summary:
        logger.info(f"Using deterministic fallback summary for '{candidate.get('filename', '')}'.")
        summary = _deterministic_summary_fallback(candidate, job_title)
    
    return summary


def generate_all_summaries(
    candidates: List[Dict[str, Any]],
    job_title: str,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
) -> List[Dict[str, Any]]:
    """Generate summaries for all candidates."""
    # Probe Ollama once. On Windows a refused localhost connection takes ~4 s,
    # so trying (and failing) per candidate made 100 resumes take ~7 minutes.
    try:
        ollama_up = requests.get(f"{ollama_url}/api/tags", timeout=3).ok
    except requests.RequestException:
        ollama_up = False
    if not ollama_up:
        logger.warning(f"Ollama not reachable at {ollama_url}; using template summaries for all candidates.")
        for candidate in candidates:
            candidate["ai_summary"] = _deterministic_summary_fallback(candidate, job_title)
        return candidates

    for candidate in candidates:
        summary = generate_candidate_summary(
            candidate,
            job_title,
            ollama_url=ollama_url,
            model=model,
            temperature=temperature,
        )
        candidate["ai_summary"] = summary
        logger.debug(f"Generated summary for '{candidate.get('filename', '')}'.")
    return candidates


# ─── LangFlow Component ────────────────────────────────────────────────────────

if _LANGFLOW_AVAILABLE:
    class CandidateSummaryLLMComponent(Component):
        """
        LangFlow Custom Component: Candidate Summary LLM
        
        Uses qwen2.5-coder:3b via Ollama to generate professional candidate summaries.
        Falls back to deterministic template if Ollama is unavailable.
        LLM does NOT modify scores or rankings.
        """
        display_name = "Candidate Summary (LLM)"
        description = "Generates AI candidate summaries using Ollama qwen2.5-coder:3b. Falls back to templates if Ollama unavailable."
        icon = "MessageSquare"
        name = "CandidateSummaryLLMComponent"

        inputs = [
            DataInput(
                name="ranked_data",
                display_name="Ranked Candidates",
                info="Ranked candidates from CandidateRankerComponent.",
            ),
            StrInput(
                name="ollama_url",
                display_name="Ollama Base URL",
                value=DEFAULT_OLLAMA_URL,
                info="Ollama server URL.",
            ),
            StrInput(
                name="ollama_model",
                display_name="Ollama Model",
                value=DEFAULT_MODEL,
                info="Ollama model name.",
            ),
            FloatInput(
                name="temperature",
                display_name="Temperature",
                value=DEFAULT_TEMPERATURE,
                info="LLM temperature (0.0 = deterministic, 1.0 = creative).",
            ),
        ]

        outputs = [
            Output(
                display_name="Candidates with Summaries",
                name="summarized_data",
                method="generate_summaries_component",
            ),
        ]

        def generate_summaries_component(self) -> Data:
            """Generate candidate summaries."""
            data = self.ranked_data
            if isinstance(data, Data):
                candidates = data.data.get("candidates", [])
                jd_data = data.data.get("processed_jd", {})
            elif isinstance(data, dict):
                candidates = data.get("candidates", [])
                jd_data = data.get("processed_jd", {})
            else:
                return Data(data={"candidates": [], "processed_jd": {}})

            job_title = jd_data.get("job_title", "the position")

            candidates = generate_all_summaries(
                candidates,
                job_title=job_title,
                ollama_url=self.ollama_url,
                model=self.ollama_model,
                temperature=self.temperature,
            )

            return Data(data={
                "candidates": candidates,
                "processed_jd": jd_data,
            })
