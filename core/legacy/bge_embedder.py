"""
BGE-M3 Embedder - LangFlow Custom Component
Generates dense embeddings using BAAI/bge-m3.
Model is cached and loaded only once to avoid repeated initialization.
"""
import logging
import numpy as np
from typing import Any, Dict, List, Optional, Union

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

# ─── Model Cache (module-level singleton) ─────────────────────────────────────
_MODEL_CACHE: Optional[Any] = None
_MODEL_NAME: str = "BAAI/bge-m3"

def _get_embedding_model(model_name: str = "BAAI/bge-m3"):
    """
    Load and cache BGE-M3 model. Returns None if unavailable.
    Only loads once per process.
    """
    global _MODEL_CACHE, _MODEL_NAME
    
    if _MODEL_CACHE is not None and _MODEL_NAME == model_name:
        logger.debug("Using cached BGE-M3 model.")
        return _MODEL_CACHE
    
    try:
        from sentence_transformers import SentenceTransformer
        import os
        
        device = os.environ.get("BGE_DEVICE", "cpu")
        logger.info(f"Loading BGE-M3 model '{model_name}' on device '{device}'...")
        
        model = SentenceTransformer(model_name, device=device)
        _MODEL_CACHE = model
        _MODEL_NAME = model_name
        
        logger.info(f"BGE-M3 model loaded successfully.")
        return model
    except ImportError:
        logger.error("sentence-transformers not installed. Cannot load BGE-M3.")
        return None
    except Exception as e:
        logger.error(f"Failed to load BGE-M3 model '{model_name}': {e}")
        return None


def embed_texts(
    texts: List[str],
    model_name: str = "BAAI/bge-m3",
    batch_size: int = 32,
    normalize: bool = True,
) -> Optional[np.ndarray]:
    """
    Generate embeddings for a list of texts.
    
    Args:
        texts: List of strings to embed
        model_name: HuggingFace model name
        batch_size: Batch size for inference
        normalize: Whether to L2-normalize embeddings
    
    Returns:
        numpy array of shape (len(texts), embedding_dim) or None if error
    """
    if not texts:
        return None
    
    model = _get_embedding_model(model_name)
    if model is None:
        logger.warning("BGE-M3 unavailable. Returning None.")
        return None
    
    # Clean texts
    cleaned = [t.strip()[:8192] if t else " " for t in texts]
    
    try:
        embeddings = model.encode(
            cleaned,
            batch_size=batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embeddings
    except Exception as e:
        logger.error(f"Embedding generation failed: {e}")
        return None


def embed_single(text: str, model_name: str = "BAAI/bge-m3") -> Optional[List[float]]:
    """Embed a single text, returning a flat list."""
    result = embed_texts([text], model_name=model_name)
    if result is None or len(result) == 0:
        return None
    return result[0].tolist()


def generate_resume_embeddings(
    candidates: List[Dict[str, Any]],
    model_name: str = "BAAI/bge-m3",
) -> List[Dict[str, Any]]:
    """
    Generate embeddings for all candidate resumes.
    Uses batch inference for efficiency.
    
    Args:
        candidates: List of candidate dicts with 'raw_text'
        model_name: Model to use
    
    Returns:
        candidates enriched with 'embedding' field
    """
    if not candidates:
        return candidates
    
    texts = []
    for c in candidates:
        # Combine sections for richer representation
        raw = c.get("raw_text", "")
        skills_text = c.get("sections", {}).get("skills", "")
        exp_text = c.get("sections", {}).get("experience", "")
        combined = f"{raw[:3000]} {skills_text[:1000]} {exp_text[:2000]}".strip()
        texts.append(combined if combined else " ")
    
    embeddings = embed_texts(texts, model_name=model_name)
    
    for i, candidate in enumerate(candidates):
        if embeddings is not None and i < len(embeddings):
            candidate["embedding"] = embeddings[i].tolist()
        else:
            candidate["embedding"] = None
    
    return candidates


def generate_jd_embedding(
    jd_data: Dict[str, Any],
    model_name: str = "BAAI/bge-m3",
) -> Dict[str, Any]:
    """
    Generate embedding for job description.
    
    Args:
        jd_data: Processed JD dict with 'jd_text'
    
    Returns:
        jd_data enriched with 'embedding' field
    """
    jd_text = jd_data.get("jd_text", "")
    resp_text = " ".join(jd_data.get("responsibilities", []))
    skills_text = " ".join(
        jd_data.get("required_skills", []) + jd_data.get("preferred_skills", [])
    )
    combined = f"{jd_text[:4000]} {skills_text[:1000]} {resp_text[:2000]}".strip()
    
    embedding = embed_single(combined, model_name=model_name)
    jd_data["embedding"] = embedding
    return jd_data


# ─── LangFlow Component ────────────────────────────────────────────────────────

if _LANGFLOW_AVAILABLE:
    import os

    class BGEEmbedderComponent(Component):
        """
        LangFlow Custom Component: BGE-M3 Embedder
        
        Generates semantic embeddings for resumes and job description using BAAI/bge-m3.
        Model is cached — loaded only once per process.
        """
        display_name = "BGE-M3 Embedder"
        description = "Generates dense vector embeddings using BAAI/bge-m3 (local inference)."
        icon = "Cpu"
        name = "BGEEmbedderComponent"

        inputs = [
            DataInput(
                name="extracted_candidates",
                display_name="Extracted Candidates",
                info="Candidate data from InformationExtractorComponent.",
            ),
            DataInput(
                name="processed_jd",
                display_name="Processed JD",
                info="Processed job description from JDProcessorComponent.",
            ),
        ]

        outputs = [
            Output(
                display_name="Embedded Data",
                name="embedded_data",
                method="generate_embeddings",
            ),
        ]

        def generate_embeddings(self) -> Data:
            """Generate embeddings for candidates and JD."""
            model_name = os.environ.get("BGE_MODEL", "BAAI/bge-m3")
            
            # Resolve candidates
            cand_data = self.extracted_candidates
            if isinstance(cand_data, Data):
                candidates = cand_data.data.get("extracted_candidates", [])
            elif isinstance(cand_data, dict):
                candidates = cand_data.get("extracted_candidates", [])
            else:
                candidates = []
            
            # Resolve JD
            jd_data = self.processed_jd
            if isinstance(jd_data, Data):
                jd = jd_data.data.get("processed_jd", {})
            elif isinstance(jd_data, dict):
                jd = jd_data.get("processed_jd", {})
            else:
                jd = {}
            
            # Generate embeddings (batched for efficiency)
            logger.info(f"Generating embeddings for {len(candidates)} candidates and JD.")
            jd_embedded = generate_jd_embedding(jd, model_name=model_name)
            candidates_embedded = generate_resume_embeddings(candidates, model_name=model_name)
            
            return Data(data={
                "candidates": candidates_embedded,
                "processed_jd": jd_embedded,
            })
