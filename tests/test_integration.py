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
    assert q["technical"] == ["Explain PyTorch autograd"]
    assert q["project_experience"] == ["Describe Resume Ranker"]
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
    assert q["technical"] == ["Q1"]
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
            files=[("resumes", ("cv.xyz", b"x", "application/octet-stream"))],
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


# ─── Teammates' modules: Divya (interview kit) and Vishwesh (OCR Agent) ──────

def test_divya_agent_is_default_and_mapped_to_contract(monkeypatch):
    monkeypatch.delenv("INTERVIEW_AGENT", raising=False)
    for key in ("OPENAI_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    cand = _screened_candidate()
    q = interview_agent.generate_questions(cand, {"job_title": "ML Engineer", "required_skills": ["Python", "NLP", "Docker"]})
    assert q["source"] == "divya:fallback"
    assert contracts.validate_interview_questions(q) == []
    # Her skill-gap technical questions land in skill_gap
    gap = " ".join(q["skill_gap"])
    assert "NLP" in gap and "Docker" in gap
    # Her project deep-dive uses the candidate's real project
    assert "Resume Ranker" in " ".join(q["project_experience"])
    # Her full kit (difficulty, key points) is kept for the dashboard
    kit = q["kit"]
    assert kit["sections"]["technical"][0]["evaluation_key_points"]
    assert q["supplemented_from_template"] == ["technical"]


def test_builtin_interview_agent_still_selectable(monkeypatch):
    monkeypatch.setenv("INTERVIEW_AGENT", "builtin")
    q = interview_agent.generate_questions(_screened_candidate(), {"job_title": "ML Engineer"}, use_llm=False)
    assert q["source"] == "template"


def _vishwesh_stub(monkeypatch, result):
    """Install a fake 'ocr_agent' package that follows Vishwesh's documented API."""
    pkg = types.ModuleType("ocr_agent")

    class OCRAgent:
        def __init__(self, tesseract_cmd=None, dpi=300):
            pass

        def extract_from_bytes(self, content, file_name="upload"):
            return dict(result, file_name=file_name)

    pkg.OCRAgent = OCRAgent
    monkeypatch.setitem(sys.modules, "ocr_agent", pkg)
    monkeypatch.setattr(ocr_agent, "_vishwesh_checked", False)
    monkeypatch.setattr(ocr_agent, "_vishwesh_agent", None)


def test_vishwesh_ocr_agent_result_is_mapped(monkeypatch):
    _vishwesh_stub(monkeypatch, {
        "status": "success", "page_count": 2, "average_confidence": 91.4, "word_count": 40,
        "raw_text": RESUME_TEXT, "pages": [], "warnings": ["page 2 low contrast"], "error": None,
    })
    out = ocr_agent.run_ocr(b"img", "scan.png")
    assert out["engine"] == "vishwesh_ocr_agent"
    assert out["text"] == RESUME_TEXT and out["confidence"] == 91.4 and out["pages"] == 2
    assert out["warnings"] == ["page 2 low contrast"]
    assert contracts.validate_ocr_result(out) == []


def test_vishwesh_ocr_agent_error_is_mapped(monkeypatch):
    _vishwesh_stub(monkeypatch, {
        "status": "error", "page_count": 0, "average_confidence": 0.0, "word_count": 0,
        "raw_text": "partial", "pages": [], "warnings": [], "error": "Corrupted PDF",
    })
    out = ocr_agent.run_ocr(b"x", "bad.pdf")
    assert out["error"] == "Corrupted PDF" and out["text"] == ""


# ─── Backend -> database -> HR dashboard ─────────────────────────────────────

def _db_session(tmp_path, monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    import database.models as models
    engine = create_engine(f"sqlite:///{tmp_path}/t.db", connect_args={"check_same_thread": False})
    monkeypatch.setattr(models, "engine", engine)
    models.init_db()
    return models, sessionmaker(bind=engine)()


def _final_output():
    from core.graph import build_graph
    return build_graph().invoke({
        "resumes": [{"filename": "asha.txt", "content": RESUME_TEXT.encode()}],
        "job_title": "ML Engineer", "job_description": JD,
    })["final_output"]


def test_persist_results_stores_real_scores_names_and_details(tmp_path, monkeypatch):
    models, db = _db_session(tmp_path, monkeypatch)
    out = _final_output()
    saved = models.persist_results(db, out)
    job = models.get_job_with_candidates(db, saved["job_id"])
    assert job["job_title"] == "ML Engineer"          # was "Unknown Position"
    assert job["required_skills"]                     # was []
    c = job["candidates"][0]
    expected = out["candidates"][0]
    assert c["name"] == "Asha Verma"                  # was None
    assert c["scores"]["final"] == expected["scores"]["final"] > 0   # was 0
    assert c["matched_required_skills"] == expected["skills"]["matched_required"]
    assert c["summary"]                               # was None
    assert c["projects"][0]["name"] == "Resume Ranker"
    assert c["interview_questions"]["skill_gap"]


def test_persist_results_attaches_to_selected_job(tmp_path, monkeypatch):
    models, db = _db_session(tmp_path, monkeypatch)
    job = models.save_job(db, {"job_title": "Dashboard job", "jd_text": JD})
    db.commit()
    saved = models.persist_results(db, _final_output(), job_id=job.id)
    assert saved["job_id"] == job.id
    assert len(models.get_jobs(db)) == 1


def test_dashboard_team_mapping_gets_pipeline_data(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "frontend"))
    import api_client
    models, db = _db_session(tmp_path, monkeypatch)
    saved = models.persist_results(db, _final_output())
    job = models.get_job_with_candidates(db, saved["job_id"])
    ui_job = api_client._team_job_to_ui(job)
    ui = api_client._team_candidate_to_ui(job["candidates"][0], ui_job, 1)
    assert ui["name"] == "Asha Verma"
    assert ui["overall_score"] > 0
    assert ui["projects"] == ["Resume Ranker"]
    assert ui["interview_kit"]["sections"]["project_deep_dive"]
    assert "NLP" in ui["missing_skills"]


# ─── Word / Markdown resumes and mixed batches ────────────────────────────────

def _docx_bytes(text: str, as_table: bool = False) -> bytes:
    import docx
    doc = docx.Document()
    lines = text.splitlines()
    if as_table:  # two-column template: header lines left, the rest right
        table = doc.add_table(rows=1, cols=2)
        table.rows[0].cells[0].text = "\n".join(lines[:2])
        table.rows[0].cells[1].text = "\n".join(lines[2:])
    else:
        for line in lines:
            doc.add_paragraph(line)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


@pytest.mark.parametrize("as_table", [False, True])
def test_docx_resume_is_read(as_table):
    r = resume_input.load_resume("cv.docx", _docx_bytes(RESUME_TEXT, as_table))
    assert r["error"] is None and r["input_source"] == "docx"
    assert "Machine Learning Engineer" in r["raw_text"] and "Zoho" in r["raw_text"]


def test_markdown_resume_is_read():
    r = resume_input.load_resume("cv.md", RESUME_TEXT.encode())
    assert r["error"] is None and "Resume Ranker" in r["raw_text"]


def test_api_skips_unsupported_file_but_keeps_batch(stub_ocr, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    import backend.main as api

    monkeypatch.setattr(api, "UPLOADS_DIR", tmp_path)
    monkeypatch.setattr(api, "persist_results", lambda db, result, job_id=None: {"stored": True})
    with TestClient(api.app) as client:
        resp = client.post(
            "/api/analyze",
            data={"job_title": "ML Engineer", "job_description": JD},
            files=[
                ("resumes", ("asha.docx", _docx_bytes(RESUME_TEXT), "application/octet-stream")),
                ("resumes", ("notes.md", RESUME_TEXT.encode(), "text/markdown")),
                ("resumes", ("virus.exe", b"MZ", "application/octet-stream")),
            ],
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert {c["filename"] for c in body["candidates"]} == {"asha.docx", "notes.md"}
        assert body["skipped_files"][0]["filename"] == "virus.exe"
