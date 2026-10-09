"""
Semantic Similarity - LangFlow Custom Component
Calculates cosine similarity between resume and JD embeddings.
Converts cosine similarity to 0-100 score.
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


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """
    Compute cosine similarity between two vectors.
    Returns value in [-1, 1].
    """
    a = np.array(vec_a, dtype=np.float32)
    b = np.array(vec_b, dtype=np.float32)
    
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    
    if norm_a == 0 or norm_b == 0:
        return 0.0
    
    return float(np.dot(a, b) / (norm_a * norm_b))


def cosine_to_score(cosine_sim: float) -> float:
    """
    Convert cosine similarity from [-1, 1] to [0, 100].
    
    For L2-normalized embeddings, cosine similarity is in [0, 1].
    We map this linearly to [0, 100].
    
    For un-normalized embeddings, we map [-1, 1] → [0, 100].
    """
    # Clamp to [-1, 1]
    cosine_sim = max(-1.0, min(1.0, cosine_sim))
    # Map [-1, 1] → [0, 100]
    score = (cosine_sim + 1.0) / 2.0 * 100.0
    return round(score, 2)


def calculate_semantic_similarity(
    candidate: Dict[str, Any],
    jd_embedding: List[float],
) -> float:
    """
    Calculate semantic similarity score for a single candidate.
    
    Args:
        candidate: Candidate dict with 'embedding'
        jd_embedding: JD embedding vector
    
    Returns:
        Semantic similarity score in [0, 100]
    """
    candidate_embedding = candidate.get("embedding")
    
    if candidate_embedding is None or jd_embedding is None:
        logger.warning(f"Missing embedding for candidate '{candidate.get('filename', 'unknown')}'. Assigning score 0.")
        return 0.0
    
    try:
        cos_sim = cosine_similarity(candidate_embedding, jd_embedding)
        score = cosine_to_score(cos_sim)
        return score
    except Exception as e:
        logger.error(f"Error computing similarity for '{candidate.get('filename', '')}': {e}")
        return 0.0


def compute_all_similarities(
    candidates: List[Dict[str, Any]],
    jd_data: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Calculate semantic similarity scores for all candidates.
    
    Args:
        candidates: List of candidate dicts with embeddings
        jd_data: JD dict with embedding
    
    Returns:
        Candidates enriched with 'semantic_score'
    """
    jd_embedding = jd_data.get("embedding")
    
    if jd_embedding is None:
        logger.warning("No JD embedding found. All semantic scores will be 0.")
        for c in candidates:
            c["semantic_score"] = 0.0
        return candidates
    
    for candidate in candidates:
        score = calculate_semantic_similarity(candidate, jd_embedding)
        candidate["semantic_score"] = score
        logger.debug(f"Semantic score for '{candidate.get('filename', '')}': {score:.2f}")
    
    return candidates


# ─── LangFlow Component ────────────────────────────────────────────────────────

if _LANGFLOW_AVAILABLE:
    class SemanticSimilarityComponent(Component):
        """
        LangFlow Custom Component: Semantic Similarity
        
        Computes cosine similarity between resume and JD embeddings.
        Converts cosine similarity to 0-100 semantic score.
        """
        display_name = "Semantic Similarity"
        description = "Computes cosine similarity between resume and JD embeddings (0-100 score)."
        icon = "GitCompare"
        name = "SemanticSimilarityComponent"

        inputs = [
            DataInput(
                name="embedded_data",
                display_name="Embedded Data",
                info="Candidate and JD data with embeddings from BGEEmbedderComponent.",
            ),
        ]

        outputs = [
            Output(
                display_name="Similarity Scores",
                name="similarity_data",
                method="compute_similarities",
            ),
        ]

        def compute_similarities(self) -> Data:
            """Compute semantic similarity scores for all candidates."""
            data = self.embedded_data
            if isinstance(data, Data):
                candidates = data.data.get("candidates", [])
                jd_data = data.data.get("processed_jd", {})
            elif isinstance(data, dict):
                candidates = data.get("candidates", [])
                jd_data = data.get("processed_jd", {})
            else:
                return Data(data={"candidates": [], "processed_jd": {}})
            
            candidates = compute_all_similarities(candidates, jd_data)
            
            return Data(data={
                "candidates": candidates,
                "processed_jd": jd_data,
            })
