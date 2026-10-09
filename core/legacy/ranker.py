"""
Candidate Ranker - LangFlow Custom Component
Sorts candidates by final score (deterministic).
Tie-breaker: Required Skill Score DESC.
The LLM does NOT determine rankings.
"""
import logging
from typing import Any, Dict, List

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


def rank_candidates(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Sort candidates by final score (descending).
    Tie-breaker: required_skill_score DESC.
    Secondary tie-breaker: preferred_skill_score DESC.
    
    Assigns rank starting from 1.
    
    Returns:
        Sorted candidates with 'rank' field assigned.
    """
    sorted_candidates = sorted(
        candidates,
        key=lambda c: (
            -c.get("final_score", 0.0),
            -c.get("required_skill_score", 0.0),
            -c.get("preferred_skill_score", 0.0),
        ),
    )

    for i, candidate in enumerate(sorted_candidates, start=1):
        candidate["rank"] = i

    return sorted_candidates


# ─── LangFlow Component ────────────────────────────────────────────────────────

if _LANGFLOW_AVAILABLE:
    class CandidateRankerComponent(Component):
        """
        LangFlow Custom Component: Candidate Ranker
        
        Deterministically sorts and ranks candidates by final score.
        Ranking is NOT determined by any LLM.
        """
        display_name = "Candidate Ranker"
        description = "Sorts candidates by final score and assigns ranks (fully deterministic, no LLM)."
        icon = "Trophy"
        name = "CandidateRankerComponent"

        inputs = [
            DataInput(
                name="scored_data",
                display_name="Scored Candidates",
                info="Candidate data with final scores from DeterministicScorerComponent.",
            ),
        ]

        outputs = [
            Output(
                display_name="Ranked Candidates",
                name="ranked_data",
                method="rank_candidates_component",
            ),
        ]

        def rank_candidates_component(self) -> Data:
            """Rank all candidates deterministically."""
            data = self.scored_data
            if isinstance(data, Data):
                candidates = data.data.get("candidates", [])
                jd_data = data.data.get("processed_jd", {})
            elif isinstance(data, dict):
                candidates = data.get("candidates", [])
                jd_data = data.get("processed_jd", {})
            else:
                return Data(data={"candidates": [], "processed_jd": {}})

            ranked = rank_candidates(candidates)

            # Log top candidates
            for c in ranked[:5]:
                logger.info(
                    f"Rank {c['rank']}: '{c.get('filename', '')}' "
                    f"— final_score={c.get('final_score', 0):.2f}"
                )

            return Data(data={
                "candidates": ranked,
                "processed_jd": jd_data,
            })
