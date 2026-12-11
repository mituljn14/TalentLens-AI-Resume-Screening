"""
Final Output - LangFlow Custom Component
Node 13 (last) of resume_screening_flow

Combines candidates-with-summaries + recruitment report
into the final structured JSON output.
"""
import json
import logging
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


def _ocr_summary(ocr: Any) -> Any:
    """OCR metadata for the output, without repeating the full extracted text."""
    if not isinstance(ocr, dict):
        return None
    return {k: ocr.get(k) for k in ("engine", "confidence", "pages", "error")}


def build_final_output(
    summarized_candidates: List[Dict[str, Any]],
    jd_data: Dict[str, Any],
    recruitment_report: str,
) -> Dict[str, Any]:
    """
    Build final structured JSON from pipeline results.
    Strips large embedding vectors — they're not needed in the output.
    """
    formatted_candidates = []

    for c in summarized_candidates:
        personal = c.get("personal_info", {})

        formatted = {
            "rank": c.get("rank"),
            "filename": c.get("filename", ""),
            "file_hash": c.get("file_hash", ""),
            "name": personal.get("name"),
            "email": personal.get("email"),
            "phone": personal.get("phone"),
            "linkedin": personal.get("linkedin"),
            "github": personal.get("github"),
            "portfolio": personal.get("portfolio"),
            "scores": {
                "semantic": round(c.get("semantic_score", 0.0), 2),
                "required_skills": round(c.get("required_skill_score", 0.0), 2),
                "preferred_skills": round(c.get("preferred_skill_score", 0.0), 2),
                "experience": round(c.get("experience_score", 0.0), 2),
                "final": round(c.get("final_score", 0.0), 2),
            },
            "score_weights": c.get("score_weights", {}),
            "skills": {
                "all": c.get("skills", []),
                "matched_required": c.get("matched_required_skills", []),
                "missing_required": c.get("missing_required_skills", []),
                "matched_preferred": c.get("matched_preferred_skills", []),
                "missing_preferred": c.get("missing_preferred_skills", []),
            },
            "education": c.get("education", []),
            "experience": c.get("experience", []),
            "projects": c.get("projects", []),
            "certifications": c.get("certifications", []),
            "summary": c.get("ai_summary", ""),
            # Integration fields (OCR Agent + Interview Question Agent)
            "input_source": c.get("input_source", "text"),
            "ocr": _ocr_summary(c.get("ocr")),
            "parse_error": c.get("error"),
            "interview_questions": c.get("interview_questions") or {},
        }
        formatted_candidates.append(formatted)

    total = len(formatted_candidates)
    avg_score = (
        round(sum(c["scores"]["final"] for c in formatted_candidates) / total, 2)
        if total > 0 else 0.0
    )
    top_score = formatted_candidates[0]["scores"]["final"] if formatted_candidates else 0.0

    return {
        "job": {
            "title": jd_data.get("job_title", ""),
            "description": jd_data.get("jd_text", ""),
            "required_skills": jd_data.get("required_skills", []),
            "preferred_skills": jd_data.get("preferred_skills", []),
            "responsibilities": jd_data.get("responsibilities", [])[:5],
            "experience_requirement": jd_data.get("experience_requirement"),
        },
        "summary": {
            "total_candidates": total,
            "average_score": avg_score,
            "top_score": top_score,
            "ocr_processed": sum(1 for c in formatted_candidates if str(c["input_source"]).startswith("ocr")),
            "unreadable": sum(1 for c in formatted_candidates if c["parse_error"]),
        },
        "candidates": formatted_candidates,
        "recruitment_report": recruitment_report,
    }


# ─── LangFlow Component ────────────────────────────────────────────────────────

try:
    from lfx.custom import Component
    from lfx.io import DataInput, Output
    from lfx.schema import Data

    class FinalOutputComponent(Component):
        display_name = "Final Output"
        description = (
            "Combines ranked candidates (with AI summaries) and recruitment report "
            "into the final structured JSON output."
        )
        icon = "check-circle"
        name = "FinalOutputComponent"

        inputs = [
            DataInput(
                name="candidates_with_summaries",
                display_name="Candidates with Summaries",
                required=True,
                info="Ranked candidates including AI summaries from Candidate Summary LLM.",
            ),
            DataInput(
                name="recruitment_report_data",
                display_name="Recruitment Report",
                required=True,
                info="Recruitment report text from Recruitment Report LLM.",
            ),
        ]

        outputs = [
            Output(
                display_name="Final JSON Result",
                name="final_result",
                method="build_output",
            ),
        ]

        def build_output(self) -> Data:
            summary_data = self.candidates_with_summaries
            report_data = self.recruitment_report_data

            candidates = (
                summary_data.data.get("candidates", [])
                if hasattr(summary_data, "data") else []
            )
            jd_data = (
                summary_data.data.get("jd_data", {})
                if hasattr(summary_data, "data") else {}
            )
            report_text = (
                report_data.data.get("recruitment_report", "")
                if hasattr(report_data, "data") else ""
            )

            final = build_final_output(candidates, jd_data, report_text)
            self.status = f"Final output: {len(candidates)} candidates ranked"
            return Data(data=final)

except ImportError:
    pass
