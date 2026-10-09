"""
Experience Matcher - LangFlow Custom Component
Compares candidate experience descriptions against JD responsibilities
using BGE-M3 semantic similarity. Score is deterministic (no LLM).
"""
import logging
import numpy as np
from typing import Any, Dict, List, Optional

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

# Import BGE embedder (shared cached model)
try:
    from langflow.components.bge_embedder import embed_texts, _get_embedding_model
except ImportError:
    try:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent))
        from bge_embedder import embed_texts, _get_embedding_model
    except ImportError:
        embed_texts = None
        logger.warning("BGE embedder not available for experience matching.")


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def _build_experience_text(experience_list: List[Dict[str, Any]]) -> str:
    """Build a single text from all experience entries."""
    parts = []
    for exp in experience_list:
        job_title = exp.get("job_title") or ""
        company = exp.get("company") or ""
        description = exp.get("description") or ""
        parts.append(f"{job_title} at {company}. {description}")
    return " ".join(parts).strip()


def calculate_experience_relevance(
    candidate: Dict[str, Any],
    jd_responsibilities: List[str],
    model_name: str = "BAAI/bge-m3",
) -> float:
    """
    Calculate experience relevance score for a candidate.
    
    Strategy:
    1. Embed candidate experience text
    2. Embed each JD responsibility
    3. For each responsibility, find max similarity with any experience bullet
    4. Average across all responsibilities → experience relevance score
    
    Returns score in [0, 100].
    """
    if embed_texts is None:
        logger.warning("BGE embedder unavailable. Returning fallback experience score.")
        return _fallback_experience_score(candidate, jd_responsibilities)
    
    experience_list = candidate.get("experience", [])
    
    if not experience_list:
        # No experience found — use raw text as fallback
        experience_text = candidate.get("sections", {}).get("experience", "") or \
                         candidate.get("raw_text", "")[:2000]
    else:
        experience_text = _build_experience_text(experience_list)
    
    if not experience_text or not jd_responsibilities:
        return 0.0
    
    try:
        # Embed experience text (single)
        exp_embeddings = embed_texts([experience_text], model_name=model_name)
        
        if exp_embeddings is None:
            return _fallback_experience_score(candidate, jd_responsibilities)
        
        exp_vec = exp_embeddings[0]
        
        # Embed responsibilities (batch)
        resp_embeddings = embed_texts(jd_responsibilities, model_name=model_name)
        
        if resp_embeddings is None:
            return _fallback_experience_score(candidate, jd_responsibilities)
        
        # Calculate similarity of experience against each responsibility
        similarities = []
        for resp_vec in resp_embeddings:
            sim = _cosine_sim(exp_vec, resp_vec)
            # Convert [-1,1] → [0,1]
            sim_normalized = (sim + 1.0) / 2.0
            similarities.append(sim_normalized)
        
        if not similarities:
            return 0.0
        
        avg_similarity = float(np.mean(similarities))
        score = round(avg_similarity * 100, 2)
        return score
    
    except Exception as e:
        logger.error(f"Error calculating experience relevance for '{candidate.get('filename', '')}': {e}")
        return _fallback_experience_score(candidate, jd_responsibilities)


def _fallback_experience_score(
    candidate: Dict[str, Any],
    jd_responsibilities: List[str],
) -> float:
    """
    Keyword-based fallback when embeddings are unavailable.
    """
    experience_list = candidate.get("experience", [])
    if not experience_list:
        return 0.0
    
    experience_text = _build_experience_text(experience_list).lower()
    
    if not experience_text or not jd_responsibilities:
        return 0.0
    
    # Count how many responsibility keywords appear in experience
    matches = 0
    total_keywords = 0
    
    for resp in jd_responsibilities:
        words = [w.strip().lower() for w in resp.split() if len(w) > 3]
        total_keywords += len(words)
        for word in words:
            if word in experience_text:
                matches += 1
    
    if total_keywords == 0:
        return 0.0
    
    score = round((matches / total_keywords) * 100, 2)
    return min(score, 100.0)


def match_all_experience(
    candidates: List[Dict[str, Any]],
    jd_data: Dict[str, Any],
    model_name: str = "BAAI/bge-m3",
) -> List[Dict[str, Any]]:
    """
    Calculate experience relevance for all candidates.
    
    Returns:
        Candidates enriched with 'experience_score'
    """
    responsibilities = jd_data.get("responsibilities", [])
    
    if not responsibilities:
        logger.warning("No responsibilities found in JD. Experience scores will be 0.")
    
    for candidate in candidates:
        score = calculate_experience_relevance(
            candidate,
            responsibilities,
            model_name=model_name,
        )
        candidate["experience_score"] = score
        logger.debug(f"Experience score for '{candidate.get('filename', '')}': {score:.2f}")
    
    return candidates


# ─── LangFlow Component ────────────────────────────────────────────────────────

if _LANGFLOW_AVAILABLE:
    import os

    class ExperienceMatcherComponent(Component):
        """
        LangFlow Custom Component: Experience Matcher
        
        Compares candidate experience against JD responsibilities using
        BGE-M3 semantic similarity. Score is deterministic.
        """
        display_name = "Experience Matcher"
        description = "Semantically compares candidate experience with JD responsibilities."
        icon = "Briefcase"
        name = "ExperienceMatcherComponent"

        inputs = [
            DataInput(
                name="skill_match_data",
                display_name="Skill Match Data",
                info="Data from SkillMatcherComponent.",
            ),
        ]

        outputs = [
            Output(
                display_name="Experience Match Data",
                name="experience_match_data",
                method="match_experience_component",
            ),
        ]

        def match_experience_component(self) -> Data:
            """Match experience for all candidates."""
            model_name = os.environ.get("BGE_MODEL", "BAAI/bge-m3")
            
            data = self.skill_match_data
            if isinstance(data, Data):
                candidates = data.data.get("candidates", [])
                jd_data = data.data.get("processed_jd", {})
            elif isinstance(data, dict):
                candidates = data.get("candidates", [])
                jd_data = data.get("processed_jd", {})
            else:
                return Data(data={"candidates": [], "processed_jd": {}})
            
            candidates = match_all_experience(candidates, jd_data, model_name=model_name)
            
            return Data(data={
                "candidates": candidates,
                "processed_jd": jd_data,
            })
