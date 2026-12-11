"""
Integration tests: OCR Agent -> Screening Agent -> Interview Question Agent.

These tests check the handoffs between modules, not the internals of each
module. Heavy dependencies are kept out of the loop: Tesseract is replaced by
a stub OCR module and Ollama is disabled, so the suite runs anywhere.
"""
import io
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from integration import contracts, interview_agent, ocr_agent, resume_input  # noqa: E402

RESUME_TEXT = """Asha Verma
asha.verma@example.com | +91 9876543210

SUMMARY
ML engineer with 4 years of experience.

TECHNICAL SKILLS
Python, Machine Learning, PyTorch, SQL, AWS

EDUCATION
B.Tech Computer Science
IIT Bombay, 2020

EXPERIENCE
Machine Learning Engineer
Zoho
Jan 2021 – Present
- Trained text classification models with PyTorch

PROJECTS
Resume Ranker
Built resume ranker as an end-to-end project.
Technologies: Python, NLP
"""

JD = """Requirements:
- Python (required)
- Machine Learning (required)
- NLP (required)
- Docker (required)

Preferred:
- AWS
- Kubernetes
"""


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    monkeypatch.setenv("INTERVIEW_USE_LLM", "0")
    monkeypatch.delenv("OCR_AGENT_MODULE", raising=False)
    monkeypatch.delenv("INTERVIEW_AGENT_MODULE", raising=False)
    # Make the embedder unavailable so tests do not download models.
    import core.legacy.bge_embedder as emb
    monkeypatch.setattr(emb, "_get_embedding_model", lambda *a, **k: None)


@pytest.fixture
def stub_ocr(monkeypatch):
    """Register a fake OCR Agent module that 'reads' RESUME_TEXT from any image."""
    mod = types.ModuleType("stub_ocr_agent")
    mod.calls = []

    def extract_text(content, filename):
        mod.calls.append(filename)
        return {"text": RESUME_TEXT, "confidence": 91.5, "pages": 1}

    mod.extract_text = extract_text
    monkeypatch.setitem(sys.modules, "stub_ocr_agent", mod)
    monkeypatch.setenv("OCR_AGENT_MODULE", "stub_ocr_agent")
    return mod


def _png_bytes():
    from PIL import Image
    buf = io.BytesIO()
    Image.new("L", (40, 20), 255).save(buf, "PNG")
    return buf.getvalue()


def _blank_pdf_bytes():
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (200, 260), "white").save(buf, "PDF")
    return buf.getvalue()


# ─── Resume input flow / OCR routing ──────────────────────────────────────────

def test_text_resume_skips_ocr(stub_ocr):
    r = resume_input.load_resume("a.txt", RESUME_TEXT.encode())
    assert r["input_source"] == "text"
    assert r["ocr"] is None
    assert stub_ocr.calls == []
    assert contracts.validate_parsed_resume(r) == []


def test_image_resume_goes_through_ocr(stub_ocr):
    r = resume_input.load_resume("scan.png", _png_bytes())
    assert stub_ocr.calls == ["scan.png"]
    assert r["input_source"] == "ocr_image"
    assert r["raw_text"] == RESUME_TEXT
    assert r["error"] is None
    assert r["ocr"]["engine"] == "external:stub_ocr_agent"
    assert contracts.validate_parsed_resume(r) == []


def test_scanned_pdf_without_text_layer_goes_through_ocr(stub_ocr):
    r = resume_input.load_resume("scan.pdf", _blank_pdf_bytes())
    assert r["input_source"] == "ocr_pdf"
    assert stub_ocr.calls == ["scan.pdf"]
    assert "Asha Verma" in r["raw_text"]


def test_ocr_unavailable_is_reported_not_raised(monkeypatch):
    monkeypatch.setattr(ocr_agent, "tesseract_available", lambda: False)
    r = resume_input.load_resume("scan.jpg", _png_bytes())
    assert r["input_source"] == "ocr_image"
    assert r["raw_text"] == ""
    assert "Tesseract" in r["error"]


def test_ocr_module_returning_plain_string(monkeypatch):
    mod = types.ModuleType("str_ocr")
    mod.extract_text = lambda content, filename: "plain text"
    monkeypatch.setitem(sys.modules, "str_ocr", mod)
    monkeypatch.setenv("OCR_AGENT_MODULE", "str_ocr")
    out = ocr_agent.run_ocr(b"x", "a.png")
    assert out["text"] == "plain text" and out["error"] is None
    assert contracts.validate_ocr_result(out) == []


def test_ocr_module_crash_is_contained(monkeypatch):
    mod = types.ModuleType("bad_ocr")
    mod.extract_text = lambda content, filename: 1 / 0
    monkeypatch.setitem(sys.modules, "bad_ocr", mod)
    monkeypatch.setenv("OCR_AGENT_MODULE", "bad_ocr")
    out = ocr_agent.run_ocr(b"x", "a.png")
    assert out["error"].startswith("OCR failed")


def test_preprocess_produces_grayscale_and_upscales():
    from PIL import Image
    img = ocr_agent.preprocess_image(Image.new("RGB", (400, 300), "white"))
    assert img.mode == "L"
    assert img.width >= 1600


# ─── Interview question agent ─────────────────────────────────────────────────

def _screened_candidate():
    return {
        "filename": "a.txt",
        "personal_info": {"name": "Asha Verma"},
        "skills": ["Python", "PyTorch", "AWS"],
        "matched_required_skills": ["Python", "Machine Learning"],
        "missing_required_skills": ["NLP", "Docker"],
        "matched_preferred_skills": ["AWS"],
        "missing_preferred_skills": ["Kubernetes"],
        "projects": [{"name": "Resume Ranker"}],
        "experience": [{"job_title": "Machine Learning Engineer", "company": "Zoho"}],
        "final_score": 71.0,
        "rank": 1,
    }


def test_template_questions_are_personalised():
    q = interview_agent.template_questions(_screened_candidate(), {"job_title": "ML Engineer"})
    assert contracts.validate_interview_questions(q) == []
    assert q["source"] == "template"
    gap = " ".join(q["skill_gap"])
    assert "NLP" in gap and "Docker" in gap
    assert "Python" in " ".join(q["technical"])
    assert "Resume Ranker" in " ".join(q["project_experience"])


def test_external_interview_module_output_is_normalised(monkeypatch):
    mod = types.ModuleType("divya_agent")
    mod.generate_questions = lambda c, jd: {
        "technical": ["1. Explain PyTorch autograd"],
        "hr": ["Why us"],
        "projects": [{"question": "Describe Resume Ranker"}],
        "skill_gaps": ["How would you learn Docker?"],
    }
    monkeypatch.setitem(sys.modules, "divya_agent", mod)
    monkeypatch.setenv("INTERVIEW_AGENT_MODULE", "divya_agent")
    q = interview_agent.generate_questions(_screened_candidate(), {"job_title": "ML Engineer"})
    assert q["source"] == "external:divya_agent"
    assert q["technical"] == ["Explain PyTorch autograd?"]
    assert q["project_experience"] == ["Describe Resume Ranker?"]
    assert contracts.validate_interview_questions(q) == []


def test_broken_interview_module_falls_back_to_template(monkeypatch):
    mod = types.ModuleType("broken_agent")
    mod.generate_questions = lambda c, jd: None
    monkeypatch.setitem(sys.modules, "broken_agent", mod)
    monkeypatch.setenv("INTERVIEW_AGENT_MODULE", "broken_agent")
    q = interview_agent.generate_questions(_screened_candidate(), {"job_title": "ML Engineer"})
    assert q["source"] == "template"


def test_llm_json_is_parsed_and_gaps_filled(monkeypatch):
    class Resp:
        ok = True
        def raise_for_status(self): pass
        def json(self):
            return {"response": '{"technical": ["Q1"], "hr_behavioral": ["Q2"], "project_experience": [], "skill_gap": ["Q4"]}'}
    monkeypatch.setattr(interview_agent.requests, "post", lambda *a, **k: Resp())
    q = interview_agent._ollama_questions(_screened_candidate(), {"job_title": "ML Engineer"})
    assert q["source"] == "ollama"
    assert q["technical"] == ["Q1?"]
    assert q["project_experience"]  # filled from template
    assert contracts.validate_interview_questions(q) == []


# ─── Full pipeline ────────────────────────────────────────────────────────────

def test_end_to_end_mixed_inputs(stub_ocr):
    from core.graph import build_graph

    weak = "Rita Das\nrita@example.com\n\nSKILLS\nFigma, Branding\n\nEXPERIENCE\nDesigner\nStudio\nJan 2020 – Present\n"
    state = build_graph().invoke({
        "resumes": [
            {"filename": "asha.txt", "content": RESUME_TEXT.encode()},
            {"filename": "asha_scan.png", "content": _png_bytes()},
            {"filename": "rita.txt", "content": weak.encode()},
        ],
        "job_title": "ML Engineer",
        "job_description": JD,
    })
    out = state["final_output"]
    assert contracts.validate_final_output(out, expected_count=3) == []

    by_file = {c["filename"]: c for c in out["candidates"]}
    assert by_file["asha_scan.png"]["input_source"] == "ocr_image"
    assert by_file["asha_scan.png"]["ocr"]["confidence"] == 91.5
    assert "text" not in by_file["asha_scan.png"]["ocr"]  # full OCR text not duplicated
    # Same resume via text and via OCR must screen identically.
    assert by_file["asha.txt"]["skills"]["matched_required"] == by_file["asha_scan.png"]["skills"]["matched_required"]
    assert out["summary"]["ocr_processed"] == 1
    # Relevant candidate ranks above the designer.
    assert by_file["rita.txt"]["rank"] == 3
    # Interview questions reflect each candidate's own gaps.
    asha_gap = " ".join(by_file["asha.txt"]["interview_questions"]["skill_gap"])
    for skill in by_file["asha.txt"]["skills"]["missing_required"][:3]:
        assert skill.lower() in asha_gap.lower()


def test_end_to_end_unreadable_scan_is_kept_and_flagged(monkeypatch):
    from core.graph import build_graph
    monkeypatch.setattr(ocr_agent, "tesseract_available", lambda: False)
    state = build_graph().invoke({
        "resumes": [
            {"filename": "ok.txt", "content": RESUME_TEXT.encode()},
            {"filename": "bad.png", "content": _png_bytes()},
        ],
        "job_title": "ML Engineer",
        "job_description": JD,
    })
    out = state["final_output"]
    assert out["summary"]["total_candidates"] == 2
    assert out["summary"]["unreadable"] == 1
    bad = next(c for c in out["candidates"] if c["filename"] == "bad.png")
    assert bad["parse_error"] and bad["rank"] == 2


# ─── API ──────────────────────────────────────────────────────────────────────

def test_api_accepts_image_uploads(stub_ocr, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    import backend.main as api

    monkeypatch.setattr(api, "UPLOADS_DIR", tmp_path)
    monkeypatch.setattr(api, "persist_results", lambda db, result: {"stored": True})
    with TestClient(api.app) as client:
        resp = client.post(
            "/api/analyze",
            data={"job_title": "ML Engineer", "job_description": JD},
            files=[
                ("resumes", ("asha.txt", RESUME_TEXT.encode(), "text/plain")),
                ("resumes", ("scan.png", _png_bytes(), "image/png")),
            ],
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["summary"]["ocr_processed"] == 1
        assert all(c["interview_questions"]["technical"] for c in body["candidates"])

        bad = client.post(
            "/api/analyze",
            data={"job_title": "ML Engineer", "job_description": JD},
            files=[("resumes", ("cv.docx", b"x", "application/octet-stream"))],
        )
        assert bad.status_code == 400

        health = client.get("/api/health").json()
        assert "ocr" in health


# ─── Regression tests for bugs found during integration testing ──────────────

def test_skills_taxonomy_is_found_from_core_legacy():
    from core.legacy import information_extractor, jd_processor, skill_matcher
    for mod in (information_extractor, jd_processor, skill_matcher):
        assert mod._SKILLS_PATH.exists(), mod._SKILLS_PATH


def test_jd_skills_use_word_boundaries():
    from core.legacy.jd_processor import process_job_description
    jd = ("Responsibilities:\n- Evaluate models and ship LLM features\n\n"
          "Requirements:\n- Python (required)\n- Machine Learning (required)\n- SQL (required)\n\n"
          "Preferred:\n- AWS\n- Kubernetes\n")
    r = process_job_description("ML Engineer", jd)
    assert sorted(r["required_skills"]) == ["Machine Learning", "Python", "SQL"]
    assert sorted(r["preferred_skills"]) == ["AWS", "Kubernetes"]  # no "- " prefix


def test_title_case_lines_are_not_section_headings():
    from core.legacy.section_detector import detect_sections
    s = detect_sections("EXPERIENCE\nData Scientist\nPersistent Systems\nJan 2022 – Present\n\nPROJECTS\nResume Ranker\nBuilt it.\n")
    assert "Persistent Systems" in s["sections"]["experience"]
    assert "Resume Ranker" in s["sections"]["projects"]


def test_experience_parses_every_job_with_dates():
    from core.legacy.information_extractor import _extract_experience
    jobs = _extract_experience(
        "NLP Engineer\nZoho\nOct 2023 – Present\n- Built NER\n- Shipped search\n\n"
        "Data Scientist\nTCS\nJan 2020 to Sep 2023\n- Churn models\n"
    )
    assert [(j["job_title"], j["company"]) for j in jobs] == [("NLP Engineer", "Zoho"), ("Data Scientist", "TCS")]
    assert jobs[0]["start_date"] == "Oct 2023" and jobs[0]["end_date"] == "Present"
    assert jobs[1]["end_date"] == "Sep 2023"
    assert "Shipped search" in jobs[0]["description"]


def test_graduation_year_is_full_year():
    from core.legacy.information_extractor import _extract_education
    assert _extract_education("B.Tech Computer Science\nIIT Bombay, 2021")[0]["graduation_year"] == 2021
