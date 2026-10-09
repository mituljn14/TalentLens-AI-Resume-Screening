"""Local LangGraph workflow for AI resume screening.
No LangFlow server, cloud flow, or graph API is used.
FastAPI calls build_graph().invoke(...) once; LangGraph executes the connected nodes.
"""
from __future__ import annotations
from pathlib import Path
from typing import Any, TypedDict
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from langgraph.graph import StateGraph, START, END
from core.legacy.resume_parser import parse_resume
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


def parse_node(state: ResumeState):
    parsed = [parse_resume(r["filename"], r["content"]) for r in state["resumes"]]
    return {"candidates": parsed}


def sections_node(state: ResumeState):
    return {"candidates": detect_sections_batch(state["candidates"])}


def extract_node(state: ResumeState):
    return {"candidates": [extract_information(c) for c in state["candidates"]]}


def jd_node(state: ResumeState):
    return {"jd": process_job_description(state["job_title"], state["job_description"])}


def embeddings_node(state: ResumeState):
    model = "BAAI/bge-m3"
    candidates = generate_resume_embeddings(state["candidates"], model)
    jd = generate_jd_embedding(state["jd"], model)
    return {"candidates": candidates, "jd": jd}


def similarity_node(state: ResumeState):
    return {"candidates": compute_all_similarities(state["candidates"], state["jd"])}


def skill_node(state: ResumeState):
    return {"candidates": match_all_candidates(state["candidates"], state["jd"])}


def experience_node(state: ResumeState):
    return {"candidates": match_all_experience(state["candidates"], state["jd"], "BAAI/bge-m3")}


def score_node(state: ResumeState):
    return {"candidates": score_all_candidates(
        state["candidates"],
        state.get("semantic_weight", .50),
        state.get("required_skill_weight", .30),
        state.get("preferred_skill_weight", .10),
        state.get("experience_weight", .10),
    )}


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


def report_node(state: ResumeState):
    import os
    return {"recruitment_report": generate_recruitment_report(
        state["candidates"], state["jd"], state.get("shortlist_size", 5),
        os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        os.getenv("OLLAMA_MODEL", "qwen2.5-coder:3b"),
        float(os.getenv("OLLAMA_TEMPERATURE", "0.1")),
    )}


def final_node(state: ResumeState):
    return {"final_output": build_final_output(state["candidates"], state["jd"], state.get("recruitment_report", ""))}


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
    g.add_edge("candidate_summary_llm", "recruitment_report_llm")
    g.add_edge("recruitment_report_llm", "final_output")
    g.add_edge("final_output", END)
    return g.compile()

GRAPH = build_graph()

def run_screening(**kwargs):
    return GRAPH.invoke(kwargs)["final_output"]
