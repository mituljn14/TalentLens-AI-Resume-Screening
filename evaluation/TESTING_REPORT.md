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
| Input flow → **OCR Agent** (scans and images only) | `integration/ocr_agent.py` → Vishwesh's `OCRAgent.extract_from_bytes` (built-in Tesseract until his package is in the repo) | `OCRResult {text, confidence, pages, engine, error, warnings}` |
| OCR text → **Screening Agent** | `core/graph.py` → `core/legacy/*` | `ParsedResume {filename, raw_text, file_hash, input_source, ocr, error}` |
| Screening → **Interview Question Agent** | `integration/interview_agent.py` → `integration/divya_interview_adapter.py` → Divya's `generate_interview_kit` | screened candidate + processed JD, converted to her `job` / `candidate` shapes |
| Interview Agent → output | `core/legacy/final_output.py` | `InterviewQuestions {technical, hr_behavioral, project_experience, skill_gap, source, kit}` (`kit` = her full output with difficulty and evaluation key points) |
| Output → **database** → **HR dashboard** (team mode) | `database/models.py`, `frontend/api_client.py`, `frontend/app.py` | evaluations under the job selected in the dashboard; `details` JSON holds projects, OCR info and the interview kit |

All formats are defined and validated in `integration/contracts.py`. The LangGraph pipeline now has
14 nodes. `interview_questions` runs after `candidate_summary_llm`, and the parser node routes scanned
files to OCR.

**Teammates' modules (round 2, after PRs #2 and #3 were merged).**
- *Divya's Interview Agent* is the default question generator in the pipeline (`INTERVIEW_AGENT=divya`).
  Her technical questions about missing skills fill `skill_gap`; `project_deep_dive` fills `project_experience`;
  `behavioral` fills `hr_behavioral`. Her kit only asks about skills the candidate *has* when there are no
  gaps, so `technical` is filled from the template in that case (recorded in `supplemented_from_template`).
  Only the top `INTERVIEW_LLM_TOP_N` candidates may use her LLM path; the rest use her own deterministic generator.
- *Vishwesh's OCR Agent* is called through the API in his `INTEGRATION_CONTRACT.md`, and his result
  schema is mapped onto `OCRResult`. It is picked up automatically from `ocr_agent_v2/` once his package is present.
- *Divya's HR dashboard* "Live Team Backend" mode now runs on the real pipeline (see bugs 13–18).

Other modules can still be plugged in with `OCR_AGENT_MODULE` / `INTERVIEW_AGENT_MODULE`. Output is
normalised and validated, and if a module crashes or returns bad data, the built-in implementation takes over for that candidate.

**UI / API changes**
- `POST /api/analyze` accepts image and scanned-PDF resumes, plus an optional `job_id` to store results under an existing job.
- `GET /api/health` reports OCR status (Vishwesh's agent and Tesseract).
- HR dashboard (team mode):
  - the uploader accepts scans and images;
  - the per-file status reflects what really happened (text / OCR with confidence / unreadable);
  - the candidate profile shows an OCR or unreadable badge;
  - the pipeline's interview kit is shown without regenerating it;
  - `DATA_SOURCE_MODE` in `.env` sets the starting mode.
- The original HireSight UI was replaced by Divya's dashboard in PR #3. It is kept as `frontend/app_hiresight_original.py`.

## 2. Test assets

| Asset | What it covers |
|---|---|
| `tests/test_integration.py` (26 tests) | OCR routing for text, image and scanned PDF; OCR failure handling; Vishwesh's OCR result mapping (stub that follows his contract); Divya's kit-to-contract mapping; external-module plug-ins; end-to-end graph runs with mixed inputs; API uploads; backend → DB → dashboard mapping; regression tests for the bugs below |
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
| 13 | `persist_results` read flat keys (`final_score`, `ai_summary`, `personal_info`) from the pipeline's nested final output | **Every candidate saved to the DB had 0 scores, no skills, no name, email or summary**; the HR dashboard's team mode showed exactly that | Final output converted to the stored field names before saving |
| 14 | `persist_results` read `processed_jd`, which the final output does not have | Every saved job was "Unknown Position" with no description or skills | Job built from the output's `job` block |
| 15 | Backend always created a new job per upload | Resumes uploaded from the dashboard landed under a different job than the one selected, so they never appeared in its rankings | `job_id` form field; dashboard sends the selected job; ranks recomputed per job |
| 16 | Dashboard gave `/api/health` 2 s, but the health check waited ~4 s for an offline Ollama (Windows `localhost` IPv6 retry) | Team mode **silently fell back** to local keyword scoring with no OCR and no screening agent, and reported scanned images as "Success" | Health probe uses 127.0.0.1 with a 1 s timeout; dashboard waits ≥5 s; local fallback now reports image files as failed (OCR needs the backend) |
| 17 | Dashboard start mode hard-coded to `mock`; `.env` not loaded before `DATA_SOURCE_MODE` was read | The integrated pipeline was never the default; uploads used simulated OCR | Start mode follows `DATA_SOURCE_MODE`; `.env` loaded first |
| 19 | Backend accepted only PDF/TXT/images while the dashboard offers .docx/.md | One Word resume made the backend reject the **whole batch** | .docx (paragraphs + tables) and .md read; unsupported files skipped individually and reported per file |
| 18 | DB had no place for projects, OCR info or interview questions | Dashboard deep-dive questions had no projects to use; pipeline questions were lost | `evaluations.details` JSON column, with an automatic migration for existing databases |

## 4. Results (100 resumes, latest run)

**OCR (Tesseract 5.4.0, built-in OCR path; Vishwesh's package not yet in the repo):** all 20 scans/images read,
mean word accuracy **98.64%**, character accuracy **99.58%**, skill recall after OCR **98.46%**, names and emails
100% correct. By degradation: clean 99.6%, low contrast 100%, noise 99.0%, blur 98.8%, small font 99.6%,
skewed 95.4% (weakest). With OCR working, ranking on all 100 resumes: Spearman **0.97**, pairwise order **99.95%**,
NDCG@10 1.0. Pipeline time 1.26 s per resume (OCR included).

The table below is from the earlier run without Tesseract.


| Area | Result |
|---|---|
| Data transfer | 100 in → 100 out, **0 contract violations** |
| JD parsing | Required and preferred skills exactly as written in the JD |
| Skill extraction (80 text resumes) | Precision **100%**, recall **100%** |
| Matched / missing required skills | **100%** identical to ground truth |
| Score formula | 0 mismatches (final = weighted sum) |
| Ranking, readable resumes | Spearman **0.97**, cross-tier pairs **100%** in order, NDCG@10 **1.0**, precision@20 strong **100%** |
| Ranking, all 100 | Spearman 0.62: the 20 scans were unreadable without Tesseract and scored 0 (see the limitations below) |
| Interview questions (Divya's agent, deterministic mode) | All 4 categories for **100%** of candidates; **100%** of missing required skills covered by a gap question; **100%** of technical questions name the candidate's skill; **75%** of project questions name the candidate's own project (the other 25% are the non-technical candidates, who list no projects: her generator then asks a generic project question and does not use past jobs); 72/100 distinct question sets |
| Dashboard end-to-end (team mode, live API, 10 resumes) | Uploaded under the selected job (1 job in DB). Real names, scores, matched/missing skills and projects shown, plus a pipeline interview kit (4 technical / 3 project / 3 behavioural). The 2 scans were reported as failed (no Tesseract) instead of "Success" |
| Speed | 0.58 s per resume on CPU with `all-MiniLM-L6-v2`, Ollama offline |

## 5. Limitations and next steps

- **Vishwesh's OCR package is not in the repository.** PR #2 added his runner, tests and documents, but
  not the `ocr_agent/` package (`agent.py`, `loader.py`, `preprocessor.py`, `cleaner.py`) or `samples/`.
  So `python -m unittest test_ocr_agent` fails with `No module named 'ocr_agent'`. The adapter is
  ready and tested against his documented API; it will be used as soon as the package is pushed to `ocr_agent_v2/ocr_agent/`.
- **Privacy: Divya's LLM path is cloud-based.** If `GROQ_API_KEY`, `GEMINI_API_KEY` or `OPENAI_API_KEY`
  is set, candidate data (name, skills, projects, summary) is sent to that provider. This conflicts with
  the README's "100% local" claim, so the team should decide which way to go before the demo.
- **LLM-generated interview questions were not tested live.** No API key was configured, so all 100
  candidates used Divya's deterministic generator. Her LLM path, and the mapping of its output, still
  need one run with a key set (top 10 candidates only, by default).
- **Interview agent feedback for Divya:** for candidates without projects, her project deep-dive could use
  past jobs instead of a generic question. Technical questions about the candidate's *existing* skills
  are only produced when there are no gaps; the integration fills that category from the template for now.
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
