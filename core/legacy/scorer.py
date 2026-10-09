"""
Deterministic Scorer - LangFlow Custom Component
Calculates the final weighted score for each candidate.
IMPORTANT: The LLM does NOT calculate or modify numerical scores.
All scoring is deterministic.
"""
import os
import logging
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

try:
    from lfx.custom import Component
    from lfx.io import DataInput, FloatInput, Output
    from lfx.schema import Data
    _LANGFLOW_AVAILABLE = True
except ImportError:
    _LANGFLOW_AVAILABLE = False
    class Component: pass  # type: ignore
    class Data:  # type: ignore
        def __init__(self, data=None): self.data = data or {}

# Default weights (configurable via env or component inputs)
DEFAULT_SEMANTIC_WEIGHT = float(os.environ.get("SEMANTIC_WEIGHT", 0.50))
DEFAULT_REQUIRED_SKILL_WEIGHT = float(os.environ.get("REQUIRED_SKILL_WEIGHT", 0.30))
DEFAULT_PREFERRED_SKILL_WEIGHT = float(os.environ.get("PREFERRED_SKILL_WEIGHT", 0.10))
DEFAULT_EXPERIENCE_WEIGHT = float(os.environ.get("EXPERIENCE_WEIGHT", 0.10))


def validate_weights(
    semantic_weight: float,
    required_skill_weight: float,
    preferred_skill_weight: float,
    experience_weight: float,
) -> None:
    """Validate that weights sum to 1.0."""
    total = semantic_weight + required_skill_weight + preferred_skill_weight + experience_weight
    if abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"Scoring weights must sum to 1.0, but got {total:.4f}. "
            f"weights: semantic={semantic_weight}, required_skill={required_skill_weight}, "
            f"preferred_skill={preferred_skill_weight}, experience={experience_weight}"
        )


def calculate_final_score(
    candidate: Dict[str, Any],
    semantic_weight: float = DEFAULT_SEMANTIC_WEIGHT,
    required_skill_weight: float = DEFAULT_REQUIRED_SKILL_WEIGHT,
    preferred_skill_weight: float = DEFAULT_PREFERRED_SKILL_WEIGHT,
    experience_weight: float = DEFAULT_EXPERIENCE_WEIGHT,
) -> Dict[str, Any]:
    """
    Calculate the final weighted score for a candidate.
    
    Formula:
    Final Score = (semantic_weight × semantic_score)
                + (required_skill_weight × required_skill_score)
                + (preferred_skill_weight × preferred_skill_score)
                + (experience_weight × experience_score)
    
    All component scores are in [0, 100].
    Final score is in [0, 100].
    
    Returns:
        Updated candidate dict with score breakdown
    """
    semantic_score = candidate.get("semantic_score", 0.0)
    required_skill_score = candidate.get("required_skill_score", 0.0)
    preferred_skill_score = candidate.get("preferred_skill_score", 0.0)
    experience_score = candidate.get("experience_score", 0.0)

    final_score = (
        semantic_weight * semantic_score
        + required_skill_weight * required_skill_score
        + preferred_skill_weight * preferred_skill_score
        + experience_weight * experience_score
    )
    final_score = round(min(100.0, max(0.0, final_score)), 2)

    candidate["final_score"] = final_score
    candidate["score_weights"] = {
        "semantic": semantic_weight,
        "required_skill": required_skill_weight,
        "preferred_skill": preferred_skill_weight,
        "experience": experience_weight,
    }

    return candidate


def score_all_candidates(
    candidates: List[Dict[str, Any]],
    semantic_weight: float = DEFAULT_SEMANTIC_WEIGHT,
    required_skill_weight: float = DEFAULT_REQUIRED_SKILL_WEIGHT,
    preferred_skill_weight: float = DEFAULT_PREFERRED_SKILL_WEIGHT,
    experience_weight: float = DEFAULT_EXPERIENCE_WEIGHT,
) -> List[Dict[str, Any]]:
    """
    Calculate final scores for all candidates.
    
    Returns:
        Candidates enriched with 'final_score' and 'score_weights'
    """
    validate_weights(
        semantic_weight,
        required_skill_weight,
        preferred_skill_weight,
        experience_weight,
    )

    for candidate in candidates:
        calculate_final_score(
            candidate,
            semantic_weight=semantic_weight,
            required_skill_weight=required_skill_weight,
            preferred_skill_weight=preferred_skill_weight,
            experience_weight=experience_weight,
        )
        logger.debug(
            f"Final score for '{candidate.get('filename', '')}': "
            f"{candidate['final_score']:.2f} "
            f"(sem={candidate.get('semantic_score', 0):.1f}, "
            f"req={candidate.get('required_skill_score', 0):.1f}, "
            f"pref={candidate.get('preferred_skill_score', 0):.1f}, "
            f"exp={candidate.get('experience_score', 0):.1f})"
        )

    return candidates


# ─── LangFlow Component ────────────────────────────────────────────────────────

if _LANGFLOW_AVAILABLE:
    class DeterministicScorerComponent(Component):
        """
        LangFlow Custom Component: Deterministic Scorer
        
        Calculates final weighted scores for all candidates.
        The LLM does NOT modify or calculate these scores.
        Weights are configurable and must sum to 1.0.
        """
        display_name = "Deterministic Scorer"
        description = "Calculates final weighted candidate scores (no LLM involved). Weights must sum to 1.0."
        icon = "Calculator"
        name = "DeterministicScorerComponent"

        inputs = [
            DataInput(
                name="experience_match_data",
                display_name="Experience Match Data",
                info="Data from ExperienceMatcherComponent.",
            ),
            FloatInput(
                name="semantic_weight",
                display_name="Semantic Weight",
                value=DEFAULT_SEMANTIC_WEIGHT,
                info="Weight for semantic similarity score (default: 0.50).",
            ),
            FloatInput(
                name="required_skill_weight",
                display_name="Required Skill Weight",
                value=DEFAULT_REQUIRED_SKILL_WEIGHT,
                info="Weight for required skill score (default: 0.30).",
            ),
            FloatInput(
                name="preferred_skill_weight",
                display_name="Preferred Skill Weight",
                value=DEFAULT_PREFERRED_SKILL_WEIGHT,
                info="Weight for preferred skill score (default: 0.10).",
            ),
            FloatInput(
                name="experience_weight",
                display_name="Experience Weight",
                value=DEFAULT_EXPERIENCE_WEIGHT,
                info="Weight for experience relevance score (default: 0.10).",
            ),
        ]

        outputs = [
            Output(
                display_name="Scored Candidates",
                name="scored_data",
                method="score_candidates_component",
            ),
        ]

        def score_candidates_component(self) -> Data:
            """Score all candidates with configurable weights."""
            data = self.experience_match_data
            if isinstance(data, Data):
                candidates = data.data.get("candidates", [])
                jd_data = data.data.get("processed_jd", {})
            elif isinstance(data, dict):
                candidates = data.get("candidates", [])
                jd_data = data.get("processed_jd", {})
            else:
                return Data(data={"candidates": [], "processed_jd": {}})

            try:
                candidates = score_all_candidates(
                    candidates,
                    semantic_weight=self.semantic_weight,
                    required_skill_weight=self.required_skill_weight,
                    preferred_skill_weight=self.preferred_skill_weight,
                    experience_weight=self.experience_weight,
                )
            except ValueError as e:
                logger.error(f"Weight validation failed: {e}")
                return Data(data={
                    "candidates": candidates,
                    "processed_jd": jd_data,
                    "error": str(e),
                })

            return Data(data={
                "candidates": candidates,
                "processed_jd": jd_data,
            })
