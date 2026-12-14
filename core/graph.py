"""Local LangGraph workflow for AI resume screening.
No LangFlow server, cloud flow, or graph API is used.
FastAPI calls build_graph().invoke(...) once; LangGraph executes the connected nodes.

Integrated agents:
  * OCR Agent            -> resume_parser node (integration.resume_input / ocr_agent)
  * Screening Agent      -> section_detector .. ranker nodes (core.legacy)
  * Interview Q. Agent   -> interview_questions node (integration.interview_agent)
"""
from __future__ import annotations
from pathlib import Path
from typing import Any, TypedDict
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import logging
import os

from langgraph.graph import StateGraph, START, END
from integration.resume_input import load_resume
from integration.interview_agent import generate_all_questions
from integration.contracts import validate_parsed_resume
from core.legacy.section_detector import detect_sections_batch
from core.legacy.information_extractor import extract_information
from core.legacy.jd_processor import process_job_description
from core.legacy.bge_embedder import generate_resume_embeddings, generate_jd_embedding
from core.legacy.similarity import compute_all_similarities
from core.legacy.skill_matcher import match_all_candidates
from core.legacy.experience_matcher import match_all_experience
from core.legacy.scorer import score_all_candidates
from core.legacy.ranker import rank_candidates
from core.legacy.candidate_summary_llm import generate_all_summaries
from core.legacy.recruitment_report_llm import generate_recruitment_report
from core.legacy.final_output import build_final_output

class ResumeState(TypedDict, total=False):
    resumes: list[dict[str, Any]]
    job_title: str
    job_description: str
    semantic_weight: float
    required_skill_weight: float
    preferred_skill_weight: float
    experience_weight: float
    shortlist_size: int
    jd: dict[str, Any]
    candidates: list[dict[str, Any]]
    recruitment_report: str
    final_output: dict[str, Any]
    integration_warnings: list[str]


logger = logging.getLogger(__name__)

# Fields produced by the input flow that later stages must carry through.
_INPUT_META_KEYS = ("input_source", "ocr", "extension")


def _embedding_model() -> str:
    """Embedding model name; configurable via BGE_MODEL (see .env.example)."""
    return os.getenv("BGE_MODEL", "BAAI/bge-m3")


def parse_node(state: ResumeState):
    parsed = [load_resume(r["filename"], r["content"]) for r in state["resumes"]]
    warnings = []
    for p in parsed:
        warnings.extend(validate_parsed_resume(p))
    for w in warnings:
        logger.warning(f"Input handoff problem: {w}")
    return {"candidates": parsed, "integration_warnings": warnings}


def sections_node(state: ResumeState):
    return {"candidates": detect_sections_batch(state["candidates"])}


def extract_node(state: ResumeState):
    # extract_information() builds a fresh dict, so copy the input-flow
    # metadata (OCR details, source type) across explicitly.
    out = []
    for c in state["candidates"]:
        info = extract_information(c)
        for key in _INPUT_META_KEYS:
            info[key] = c.get(key)
        out.append(info)
    return {"candidates": out}


def jd_node(state: ResumeState):
    return {"jd": process_job_description(state["job_title"], state["job_description"])}


def embeddings_node(state: ResumeState):
    model = _embedding_model()
    candidates = generate_resume_embeddings(state["candidates"], model)
    jd = generate_jd_embedding(state["jd"], model)
    return {"candidates": candidates, "jd": jd}


def similarity_node(state: ResumeState):
    return {"candidates": compute_all_similarities(state["candidates"], state["jd"])}


def skill_node(state: ResumeState):
    return {"candidates": match_all_candidates(state["candidates"], state["jd"])}


def experience_node(state: ResumeState):
    return {"candidates": match_all_experience(state["candidates"], state["jd"], _embedding_model())}


def score_node(state: ResumeState):
    candidates = score_all_candidates(
        state["candidates"],
        state.get("semantic_weight", .50),
        state.get("required_skill_weight", .30),
        state.get("preferred_skill_weight", .10),
        state.get("experience_weight", .10),
    )
    # A resume with no readable text (e.g. failed OCR) must not collect points
    # from default component scores; it is kept in the output, flagged, at 0.
    for c in candidates:
        if c.get("error") and not (c.get("raw_text") or "").strip():
            for key in ("semantic_score", "required_skill_score", "preferred_skill_score",
                        "experience_score", "final_score"):
                c[key] = 0.0
    return {"candidates": candidates}


def rank_node(state: ResumeState):
    return {"candidates": rank_candidates(state["candidates"])}


def summary_node(state: ResumeState):
    import os
    return {"candidates": generate_all_summaries(
        state["candidates"], state["job_title"],
        os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        os.getenv("OLLAMA_MODEL", "qwen2.5-coder:3b"),
        float(os.getenv("OLLAMA_TEMPERATURE", "0.1")),
    )}


def interview_node(state: ResumeState):
    return {"candidates": generate_all_questions(state["candidates"], state["jd"])}


def report_node(state: ResumeState):
    import os
    return {"recruitment_report": generate_recruitment_report(
        state["candidates"], state["jd"], state.get("shortlist_size", 5),
        os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        os.getenv("OLLAMA_MODEL", "qwen2.5-coder:3b"),
        float(os.getenv("OLLAMA_TEMPERATURE", "0.1")),
    )}


def final_node(state: ResumeState):
    output = build_final_output(state["candidates"], state["jd"], state.get("recruitment_report", ""))
    output["integration_warnings"] = state.get("integration_warnings", [])
    return {"final_output": output}


def build_graph():
    g = StateGraph(ResumeState)
    g.add_node("resume_parser", parse_node)
    g.add_node("section_detector", sections_node)
    g.add_node("information_extractor", extract_node)
    g.add_node("jd_processor", jd_node)
    g.add_node("bge_m3_embeddings", embeddings_node)
    g.add_node("semantic_similarity", similarity_node)
    g.add_node("skill_matcher", skill_node)
    g.add_node("experience_matcher", experience_node)
    g.add_node("deterministic_scorer", score_node)
    g.add_node("ranker", rank_node)
    g.add_node("candidate_summary_llm", summary_node)
    g.add_node("interview_questions", interview_node)
    g.add_node("recruitment_report_llm", report_node)
    g.add_node("final_output", final_node)

    g.add_edge(START, "resume_parser")
    g.add_edge("resume_parser", "section_detector")
    g.add_edge("section_detector", "information_extractor")
    g.add_edge("information_extractor", "jd_processor")
    g.add_edge("jd_processor", "bge_m3_embeddings")
    g.add_edge("bge_m3_embeddings", "semantic_similarity")
    g.add_edge("semantic_similarity", "skill_matcher")
    g.add_edge("skill_matcher", "experience_matcher")
    g.add_edge("experience_matcher", "deterministic_scorer")
    g.add_edge("deterministic_scorer", "ranker")
    # Keep the final AI/report stages sequential. This avoids concurrent
    # writes to the shared ``candidates`` state key and makes the graph
    # deterministic on current LangGraph versions.
    g.add_edge("ranker", "candidate_summary_llm")
    g.add_edge("candidate_summary_llm", "interview_questions")
    g.add_edge("interview_questions", "recruitment_report_llm")
    g.add_edge("recruitment_report_llm", "final_output")
    g.add_edge("final_output", END)
    return g.compile()

GRAPH = build_graph()

def run_screening(**kwargs):
    return GRAPH.invoke(kwargs)["final_output"]
