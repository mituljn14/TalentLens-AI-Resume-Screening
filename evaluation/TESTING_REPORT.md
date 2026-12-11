# TalentLens — Integration, Testing & Evaluation

**Module owner:** Asmi Zilpilwar (Integration, Testing and Evaluation)
**Scope:** connect the OCR Agent, the Resume Screening Agent and the Interview Question
Generation Agent into one application, test it on about 100 resumes, and fix the integration bugs that testing finds.

Detailed metrics for the latest run are in [`reports/evaluation_report.md`](reports/evaluation_report.md),
with raw numbers in `reports/results.json` and per-candidate rows in `reports/candidates.csv`.

---

## 1. What was integrated

| Handoff | Where | Data format |
|---|---|---|
| Upload → resume input flow | `integration/resume_input.py` | `.txt`, text PDF, scanned PDF, `.png/.jpg/.tif/.bmp/.webp` |
| Input flow → **OCR Agent** (scans and images only) | `integration/ocr_agent.py` | `OCRResult {text, confidence, pages, engine, error}` |
| OCR text → **Screening Agent** | `core/graph.py` → `core/legacy/*` | `ParsedResume {filename, raw_text, file_hash, input_source, ocr, error}` |
| Screening → **Interview Question Agent** | `integration/interview_agent.py` | screened candidate + processed JD |
| Interview Agent → output / UI / DB | `core/legacy/final_output.py`, `frontend/app.py` | `InterviewQuestions {technical, hr_behavioral, project_experience, skill_gap, source}` |

All formats are defined and validated in `integration/contracts.py`. The LangGraph pipeline now has
14 nodes. `interview_questions` runs after `candidate_summary_llm`, and the parser node routes scanned
files to OCR.

**Plug-in points for team modules.** Set `OCR_AGENT_MODULE` to a module exposing
`extract_text(content, filename)` (Vishwesh's OCR Agent), or `INTERVIEW_AGENT_MODULE` to a module exposing
`generate_questions(candidate, jd)` (Divya's Interview Agent). Their output is normalised and validated.
If a module crashes or returns bad data, the built-in implementation takes over for that candidate.

**UI / API changes**
- `POST /api/analyze` accepts image and scanned-PDF resumes.
- `GET /api/health` reports OCR status.
- The candidate dossier shows an OCR notice (engine, confidence) and an *Interview questions* panel with four tabs.
- The candidate report download includes the questions.

## 2. Test assets

| Asset | What it covers |
|---|---|
| `tests/test_integration.py` (19 tests) | OCR routing for text, image and scanned PDF; OCR failure handling; external-module plug-ins; interview question normalisation and fallbacks; end-to-end graph runs with mixed inputs; API uploads; regression tests for every bug below |
| `tests/test_system.py` (64 tests) | Existing unit tests. Repaired: 6 passed before, 64 pass now |
| `evaluation/generate_test_resumes.py` | 100 reproducible resumes (seed 42) in 4 relevance tiers. 80 are `.txt`, 10 are images and 10 are image-only PDFs, with skew, noise, low-contrast, blur and small-scan variants. Ground truth goes to `manifest.json` |
| `evaluation/run_evaluation.py` | Runs the full pipeline and scores data transfer, OCR, screening, ranking, interview questions and timing |

## 3. Bugs found and fixed

| # | Bug | Effect before the fix | Fix |
|---|---|---|---|
| 1 | Taxonomy path `core/legacy/../data/skills.json` points to a missing `core/data/` | Skill dictionary and aliases **never loaded** in the app: `ML`, `K8s` and `Postgres` aliases failed, and JD skill parsing was degraded | Path resolved from the repo root in `information_extractor.py`, `jd_processor.py` and `skill_matcher.py` |
| 2 | JD skill extraction used unbounded substring matching with an arbitrary first hit | Required skills parsed as `R, NLP, LUA, Pytorch, Docker`; **Python, Machine Learning and SQL missing**; preferred skills kept a `"- "` prefix | Whole-word matching, longest skill first, canonical names |
| 3 | Skills mentioned only in *Responsibilities* became required skills | `LLM` became a hard requirement because the JD says "ship LLM-powered features" | When a JD has an explicit requirements section, descriptive sections don't add requirements |
| 4 | Section detector treated every Title Case line as a section heading | Company names, second jobs and project names ("Persistent Systems", "Data Scientist", "Resume Ranker") were cut out of their sections | Title Case lines are headings only if they name a known section |
| 5 | Experience parser started a new job only when line 1 held a date, and kept only one bullet | Only the first job was found, with no company or dates; most bullets were dropped | Dates are detected in the first 3 lines; all bullets are kept |
| 6 | Date range split on `[-–—to]+` (a character class that includes the letters *t* and *o*) | "Oct 2020 – …" was split inside "Oct" | Split on a dash or the whole word `to` |
| 7 | `YEAR_RE` had a capturing group, so `findall` returned `"20"` | Every graduation year came out as `20` | Non-capturing group |
| 8 | `extract_information()` rebuilds the candidate dict | OCR metadata (`input_source`, `ocr`) was lost between agents | Carried across in the graph's extractor node |
| 9 | Unreadable resumes (failed OCR) got default component scores | An empty file scored 27.5/100 and could outrank real candidates | Unreadable resumes score 0 and are flagged with `parse_error` |
| 10 | Summary LLM retried Ollama for every candidate when it was offline | About 4 s lost per candidate: **481 s → 53 s** for 100 resumes after the fix | Reachability is checked once, then templates are used |
| 11 | `BGE_MODEL` in `.env.example` was ignored (model hard-coded) | The embedding model could not be configured | The graph reads `BGE_MODEL` |
| 12 | Test suite imported from the removed `langflow/components` folder; the API fixture skipped app start-up | 52 of 64 tests failed on a clean checkout | Fixed paths and fixture; updated tests for the current health and shortlist API |

## 4. Results (100 resumes, latest run)

| Area | Result |
|---|---|
| Data transfer | 100 in → 100 out, **0 contract violations** |
| JD parsing | Required and preferred skills exactly as written in the JD |
| Skill extraction (80 text resumes) | Precision **100%**, recall **100%** |
| Matched / missing required skills | **100%** identical to ground truth |
| Score formula | 0 mismatches (final = weighted sum) |
| Ranking, readable resumes | Spearman **0.97**, cross-tier pairs **100%** in order, NDCG@10 **1.0**, precision@20 strong **100%** |
| Ranking, all 100 | Spearman 0.62: the 20 scans were unreadable without Tesseract and scored 0 (see the limitations below) |
| Interview questions | All 4 categories for **100%** of candidates; **100%** of missing required skills covered by a gap question; **100%** of technical questions name the candidate's skill; **100%** of project questions name the candidate's own project or employer; 81/100 distinct question sets (the 20 unreadable candidates share a generic set) |
| Speed | 0.53 s per resume on CPU with `all-MiniLM-L6-v2`, Ollama offline |

## 5. Limitations and next steps

- **OCR quality has not been measured yet.** Tesseract is not installed on the test machine. The 20 scans
  were correctly routed to the OCR Agent and correctly flagged as unreadable without crashing, but
  character and word accuracy, and skill recall after OCR, still need a run with Tesseract (or with
  Vishwesh's module through `OCR_AGENT_MODULE`). The report fills those numbers in automatically.
- **LLM-generated interview questions were not tested live.** Ollama was not running, so all 100
  candidates used the template generator. The JSON parsing and normalisation of LLM output is covered
  by unit tests with a mocked response.
- The test set is synthetic and uses one resume layout. Before the final demo, add a batch of real (anonymised) resumes.
- The evaluation used `all-MiniLM-L6-v2` (as in the work plan). The app default is still `BAAI/bge-m3`.
  Set `BGE_MODEL` to choose.

## 6. How to reproduce

```bash
pip install -r requirements.txt
pytest tests/ -q
python evaluation/generate_test_resumes.py
BGE_MODEL=sentence-transformers/all-MiniLM-L6-v2 python evaluation/run_evaluation.py
```
