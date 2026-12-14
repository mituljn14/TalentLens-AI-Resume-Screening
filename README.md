# 🎯 TalentLens (HireSight AI)
### Local AI Resume Screening & Candidate Ranking System

> An intelligent, local-first recruitment platform powered by **LangGraph**, **BGE-M3 dense embeddings**, **Ollama local LLM**, **FastAPI**, **SQLite**, and **Streamlit**.

---

## 📌 1. The Problem

Manual resume screening in modern recruitment is fundamentally broken:

* **Massive Volume:** A single job post often receives hundreds of resumes. Reviewing each one takes 3–5 minutes, requiring dozens of hours.
* **Human Fatigue & Bias:** Evaluation standards change depending on recruiter fatigue, leading to unfair rejections or inconsistent shortlisting.
* **Flawed Keyword Matching (Traditional ATS):** Keyword filters reject qualified candidates who use different wording (e.g., *"distributed event-streaming"* instead of *"Kafka"*), while rewarding applicants who stuff keywords into resume margins.
* **No Standardized Scoring:** Hiring managers cannot easily see *why* Candidate A was chosen over Candidate B.
* **Privacy Risks:** Uploading resumes with private contact details (PII) to cloud AI APIs (OpenAI, Claude) creates compliance and data privacy liabilities.

---

## 💡 2. How We Solve It

TalentLens automates candidate screening **100% locally on your machine** using a transparent, multi-stage AI pipeline:

1. **🔒 100% Local Privacy (No Cloud, No Internet Required):** All resume parsing, vector embeddings, and language modeling run directly on your own computer. No candidate data ever leaves your laptop.
2. **Dense Semantic Understanding:** Uses `BAAI/bge-m3` vectors to understand the *meaning* and context of resumes, not just exact keywords.
3. **Deterministic & Auditable Scoring:** The final score is calculated using an explicit mathematical formula. The AI does **not** guess or hallucinate numerical scores.
4. **Separation of Scoring and Generation:** The LLM is used strictly to write human-readable recruiter briefs and summaries grounded in verified resume facts.
5. **Interactive Dashboard:** Recruiters can adjust the qualification threshold, compare candidates side-by-side, inspect full profiles, and export rankings to CSV or JSON.

---

### 🌐 What Does "100% Fully Local & No Cloud API" Mean For You?

If you are not a developer, here is what this means in simple, everyday words:

* **No OpenAI / Anthropic API Keys:** You do **not** need to buy API credits, sign up for paid subscriptions, or enter credit card details.
* **Works Offline (Zero Internet Needed):** After downloading the models once during setup, **you can disconnect your Wi-Fi**, and the entire screening system will continue working at full speed.
* **Zero Data Leakage (Bank-Grade Privacy):** Candidate resumes contain private personal data (phone numbers, home addresses, emails, current salaries, and work history). Because the system is 100% local, **not a single word is sent to external servers or cloud companies**.
* **Zero Rate Limits or Downtime:** You will never see *"OpenAI server error"* or *"Rate limit exceeded"*. You can screen 5 resumes or 500 resumes without waiting on third-party cloud queues.

| Feature | Typical Cloud AI Tool | TalentLens (Our Local System) |
| :--- | :---: | :---: |
| **Internet Required to Run?** | Yes, always | **No (Runs fully offline)** |
| **Paid API Keys Required?** | Yes ($$$ per resume) | **No (100% Free & Open-Source)** |
| **Candidate Privacy & PII** | Sent to third-party cloud servers | **Never leaves your computer** |
| **Speed & Availability** | Depends on cloud network | **Instant local hardware speed** |
| **Scoring Transparency** | Black-box AI guesses score | **Transparent math formula you can verify** |

---

## 🧮 3. Scoring Algorithm — Explained in Plain English

Every candidate receives a fair, standardized **Final Score from 0 to 100**.

Instead of letting an AI "guess" or hallucinate a score, TalentLens calculates it using a simple 4-part formula that anyone can verify with a calculator:

```text
Final Score = (Semantic Fit × 50%) + (Required Skills × 30%) + (Preferred Skills × 10%) + (Experience Match × 10%)
```

---

### 📊 The 4 Score Components

| Component | Share | What It Measures | How It Works in Simple Words |
| :--- | :---: | :--- | :--- |
| **1. Semantic Fit** | **50%** | Overall meaning & context | Checks how closely the *topic and meaning* of the resume matches the job description (0–100). |
| **2. Required Skills** | **30%** | Mandatory qualifications | Calculates what fraction of the "must-have" skills the candidate has (0–100). |
| **3. Preferred Skills**| **10%** | Bonus / nice-to-haves | Calculates what fraction of the optional bonus skills the candidate has (0–100). |
| **4. Experience Match**| **10%** | Past duties vs. target role | Compares candidate's past work history against the job's daily responsibilities (0–100). |

---

### 💡 Simple Explanation of Each Component

#### 1. Semantic Fit (50%) — *Meaning Match*
* **What it does:** Traditional ATS searches only for exact keywords. Our local AI reads the whole resume and understands the *meaning*.
* **Cosine Similarity in Simple Words:** Think of two arrows pointing in space. If the resume and job description talk about the same domain (e.g., machine learning, data engineering), their arrows point in almost the same direction (`similarity close to 1.0`). We turn that into a clean score from 0 to 100.
* **The Math:** If directional similarity is `+0.80`, the score is:
  ```text
  Semantic Score = ((0.80 + 1.0) ÷ 2) × 100 = 90.0 / 100
  ```

#### 2. Required Skills (30%) — *Mandatory Skills*
* **How It Is Detected:** The JD Processor searches the job posting for mandatory keywords like *"must have"*, *"required"*, *"essential"*, or *"minimum qualifications"* to build the list of **Required Skills**.
* **How Skills Are Matched:** A candidate's skill matches a JD skill if:
  1. **Exact match:** e.g., candidate has `Python` and JD asks for `Python`.
  2. **Alias match:** e.g., candidate writes `k8s` or `postgres`, resolved via `data/skills.json` to `kubernetes` and `postgresql`.
  3. **Substring match:** e.g., candidate has `React.js` and JD asks for `React`.
* **The Formula:**
  ```text
  Required Skill Score = (Matched Required Skills ÷ Total Required Skills in JD) × 100
  ```
* **Boundary Condition:** If the recruiter does not list any required skills in the job description, the score automatically defaults to **`100.0`** so no candidate is unfairly penalized.
* **Example:**
  * JD Required Skills: `["Python", "Docker", "SQL", "PyTorch", "FastAPI"]` (Total = 5)
  * Candidate Resume has: `["Python", "Docker", "SQL", "PyTorch"]` (Matched = 4, Missing = `FastAPI`)
  ```text
  Required Skill Score = (4 ÷ 5) × 100 = 80.0 / 100
  Points Contributed = 80.0 × 30% (0.30) = 24.0 points
  ```

---

#### 3. Preferred Skills (10%) — *Bonus / Nice-to-Have Skills*
* **How It Is Detected:** The JD Processor searches for optional phrases like *"preferred"*, *"nice to have"*, *"good to have"*, *"bonus"*, or *"plus"* to build the list of **Preferred Skills**.
* **How Skills Are Matched:** Uses the exact same 3-step check (exact match, alias normalization, and substring containment).
* **The Formula:**
  ```text
  Preferred Skill Score = (Matched Preferred Skills ÷ Total Preferred Skills in JD) × 100
  ```
* **Boundary Condition:** If the job description does not specify any preferred/bonus skills, the score defaults to **`100.0`** so candidates are not penalized for missing optional criteria.
* **Why Separate from Required?** This ensures candidates who lack optional bonus skills are not rejected, while candidates who possess them earn extra points.
* **Example:**
  * JD Preferred Skills: `["AWS", "Kubernetes", "LangChain"]` (Total = 3)
  * Candidate Resume has: `["AWS", "k8s"]` (Resolves `k8s` ➔ `Kubernetes`, Matched = 2, Missing = `LangChain`)
  ```text
  Preferred Skill Score = (2 ÷ 3) × 100 = 66.67 / 100
  Points Contributed = 66.67 × 10% (0.10) = 6.67 points
  ```

#### 4. Experience Match (10%) — *Work History Alignment*
* **What it does:** The system looks at what the candidate actually did in past jobs (e.g., *"Built NLP pipelines, deployed on AWS"*) and checks how well that matches the daily duties in the job description.
* **The Math:**
  ```text
  Experience Score = Average similarity between candidate's past work and each job duty (0–100)
  ```
* *Example:* If their previous work duties closely match what the new role requires, they earn **75.0 / 100**.

---

### 📝 Complete Worked Example for a Candidate

Here is how candidate **"Aarav"** gets his final score:

| Step | Component | Aarav's Score | Weight | Points Earned |
| :---: | :--- | :---: | :---: | :---: |
| 1 | **Semantic Fit** | `90.0 / 100` | × 50% (`0.50`) | **45.0 points** |
| 2 | **Required Skills** | `80.0 / 100` | × 30% (`0.30`) | **24.0 points** |
| 3 | **Preferred Skills**| `50.0 / 100` | × 10% (`0.10`) | **5.0 points** |
| 4 | **Experience Match**| `75.0 / 100` | × 10% (`0.10`) | **7.5 points** |
| **TOTAL** | **Final Score** | — | — | **81.5 / 100** |

```text
Final Score = 45.0 + 24.0 + 5.0 + 7.5 = 81.5 / 100
```
Because `81.5` is well above the threshold of `60`, Aarav is immediately marked as **SHORTLISTED**!

---

### 🏅 Ranking & Tie-Breaking Engine (`core/legacy/ranker.py`)

Candidates are ranked in descending order using a strict 3-tier sort:
1. **Primary Sort:** Highest `Final Score`
2. **First Tie-Breaker:** Highest `Required Skill Score`
3. **Second Tie-Breaker:** Highest `Preferred Skill Score`

Ranks are assigned as integers starting at `1` across the full batch before any UI filtering occurs.

---

## 🔄 4. How the Pipeline Works

The system executes a sequential **13-node LangGraph workflow** directly in Python (`core/graph.py`):

```text
[1. Resume Parser] ──► Extracts raw text from PDF (pdfplumber) & TXT; computes SHA-256 hash.
       │
[2. Section Detector] ──► Uses regex to classify sections: Summary, Skills, Education, Experience, Projects.
       │
[3. Info Extractor] ──► Extracts contact info, degrees, graduation years, GPA, and skills (zero hallucination).
       │
[4. JD Processor] ──► Parses Job Description into Required Skills, Preferred Skills, and Responsibilities.
       │
[5. BGE-M3 Embedder] ──► Generates local 1024-dim dense vector embeddings for resume and JD.
       │
[6. Semantic Similarity] ──► Computes cosine similarity between candidate embedding and JD embedding.
       │
[7. Skill Matcher] ──► Matches candidate skills against Required and Preferred lists with alias resolution.
       │
[8. Experience Matcher] ──► Measures semantic fit of candidate work history against JD responsibilities.
       │
[9. Deterministic Scorer] ──► Applies the 4-factor formula (50% Semantic + 30% Req + 10% Pref + 10% Exp).
       │
[10. Ranker Engine] ──► Sorts candidates descending by score with required-skill tie-breakers.
       │
[11. Candidate Summary LLM] ──► Generates a 2-4 sentence executive summary via Ollama (qwen2.5-coder:3b).
       │
[12. Recruitment Report LLM] ──► Generates an overall hiring decision brief for the recruiter.
       │
[13. Final Output] ──► Strips large raw vectors and packages clean JSON output for database and UI.
```

> **Safety Guarantee:** If Ollama is offline or unavailable, nodes 11 and 12 automatically switch to built-in rule-based template generation without crashing.

---

## 🛠️ 5. Technologies Used

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Workflow Engine** | **LangGraph** | Orchestrates the in-process 13-node sequential screening graph (`StateGraph`). |
| **Backend API** | **FastAPI** + **Uvicorn** | Asynchronous REST API serving analysis, health, and shortlist endpoints. |
| **Frontend UI** | **Streamlit** | Interactive dark-mode dashboard with KPI cards, sliders, and filters. |
| **Visualizations** | **Altair** | Interactive score composition bar charts and semantic scatter plots. |
| **Embeddings** | **BAAI/bge-m3** (`sentence-transformers`) | Local 1024-dimensional dense vectors running on CPU or CUDA. |
| **Local LLM** | **Ollama** (`qwen2.5-coder:3b`) | Generates grounded candidate summaries and executive decision briefs. |
| **Database** | **SQLite** + **SQLAlchemy** | Local relational persistence for jobs, candidate dossiers, and shortlists. |
| **PDF Parsing** | **pdfplumber** | Precise layout text extraction from PDF files. |
| **Data Processing**| **Pandas** + **NumPy** | Tabular data structures, vector math, and CSV exports. |

---

## 🏗️ 6. System Architecture

```text
       ┌────────────────────────┐
       │ Recruiter / HR Manager │
       └───────────┬────────────┘
                   │ Browser (HTTP)
                   ▼
       ┌────────────────────────┐
       │   Streamlit Frontend   │  (Port 8501)
       │    (frontend/app.py)   │  Dashboard, Altair Charts, Sliders
       └───────────┬────────────┘
                   │ REST API (multipart/form-data)
                   ▼
       ┌────────────────────────┐
       │    FastAPI Backend     │  (Port 8000)
       │   (backend/main.py)    │  Validation, SHA-256 Hashing, DB Routing
       └───────────┬────────────┘
                   │ GRAPH.invoke() (in-process Python)
                   ▼
 ┌─────────────────────────────────────────────────────────────┐
 │                    LangGraph Workflow                       │
 │  Parser ➔ Detector ➔ Extractor ➔ JD Processor ➔ Embedder   │
 │  ➔ Similarity ➔ Skill Matcher ➔ Exp Matcher ➔ Scorer       │
 │  ➔ Ranker ➔ Summary LLM ➔ Report LLM ➔ Final Output        │
 └─────────────────────────┬───────────────────────────────────┘
                           │
             ┌─────────────┴─────────────┐
             ▼                           ▼
 ┌───────────────────────┐   ┌───────────────────────┐
 │   Local AI Inference  │   │   SQLite Database     │
 │ • BAAI/bge-m3 vectors │   │ • jobs & candidates   │
 │ • Ollama qwen2.5-coder│   │ • evaluations         │
 │ • Deterministic Logic │   │ • shortlisted_cands   │
 └───────────────────────┘   └───────────────────────┘
```

---

## 📁 7. Folder Structure & File Guide

```text
resume-screening-final-langgraph/
│
├── backend/
│   └── main.py                     # FastAPI server, REST endpoints, and DB lifespan hooks
│
├── core/
│   ├── graph.py                    # 13-node LangGraph StateGraph pipeline definition
│   └── legacy/                     # Processing modules for each graph node
│       ├── resume_parser.py        # Node 1: PDF/TXT parsing & SHA-256 hashing
│       ├── section_detector.py     # Node 2: Regex resume section identification
│       ├── information_extractor.py# Node 3: Contact, education, experience, and skill extractor
│       ├── jd_processor.py         # Node 4: Job description parser (Required vs Preferred)
│       ├── bge_embedder.py         # Node 5: BAAI/bge-m3 dense vector embedding generator
│       ├── similarity.py           # Node 6: Cosine similarity computation
│       ├── skill_matcher.py        # Node 7: Exact, substring, and alias skill matching
│       ├── experience_matcher.py   # Node 8: Work experience relevance scoring
│       ├── scorer.py               # Node 9: 4-factor deterministic scoring engine
│       ├── ranker.py               # Node 10: Multi-tier sorting and rank assignment
│       ├── candidate_summary_llm.py# Node 11: Ollama candidate briefing (with fallback)
│       ├── recruitment_report_llm.py# Node 12: Ollama hiring decision brief (with fallback)
│       └── final_output.py         # Node 13: Final JSON packaging and vector stripping
│
├── integration/                    # Connects OCR, screening and interview agents
│   ├── contracts.py                # Agreed data formats + validators for every handoff
│   ├── resume_input.py             # Routes text / PDF / image resumes (OCR when needed)
│   ├── ocr_agent.py                # OCR Agent adapter (Tesseract + preprocessing, pluggable)
│   └── interview_agent.py          # Interview Question Agent adapter (Ollama / template, pluggable)
│
├── database/
│   ├── models.py                   # SQLAlchemy ORM schema and database queries
│   └── resume_screening.db         # SQLite database file
│
├── frontend/
│   └── app.py                      # Streamlit recruiter dashboard (HireSight AI)
│
├── data/
│   └── skills.json                 # Curated taxonomy of 12 skill categories & aliases
│
├── evaluation/
│   ├── evaluation.ipynb            # Jupyter notebook for component benchmarks
│   ├── generate_test_resumes.py    # Builds the 100-resume ground-truth test set
│   ├── run_evaluation.py           # End-to-end integration test + metrics
│   └── reports/                    # Integration test & evaluation report
│
├── tests/
│   ├── conftest.py                 # Pytest configuration
│   ├── test_system.py              # Automated test suite covering all modules
│   └── test_integration.py         # Cross-module integration tests
│
├── uploads/                        # Local storage for uploaded candidate resumes
├── reports/                        # Directory for generated evaluation reports
├── .env.example                    # Sample environment variable configuration
├── requirements.txt                # Python package dependencies
├── start_local.bat                 # Windows one-click startup script
├── start_local.ps1                 # PowerShell startup script
└── README.md                       # Complete project documentation
```

---

## 🌟 8. Key Application Features

### 1. Dynamic Threshold Slider
Recruiters can slide the threshold (0–100, default `60`):
* **$\ge 60$:** `SHORTLISTED` (Green badge)
* **$55 - 59$:** `POTENTIAL` (Yellow badge)
* **$< 55$:** `LOW MATCH` (Red badge)

### 2. Side-by-Side Candidate Comparison
Select up to **4 candidates** in the **⚖️ Compare** tab to view:
* Grouped bar charts across all 5 scoring dimensions.
* Tabular parameter comparison (Final score, Required met ratio, Missing skills, Experience count, Projects count).

### 3. Detailed Candidate Profile Dossier
Clicking any candidate displays:
* Extracted contact info: Email, Phone, LinkedIn, GitHub, Portfolio.
* Visual score breakdown bar.
* Color-coded skill chips: 🟢 Matched Required, 🔴 Missing Required, 🔵 Matched Preferred, 🟣 Missing Preferred.
* Grounded AI brief explaining strengths and weaknesses.
* Clean detail cards for Education, Work Experience, and Projects.

### 4. Verified Email Communication
* An integrated **"✉️ Email candidate"** action button generates a verified `mailto:` link opening the recruiter's native email client directly pre-addressed to the applicant.
* If a resume lacked an email address, the button is automatically disabled to prevent errors.

### 5. Persistent SQLite Shortlist
* Candidates can be saved permanently by clicking **⭐ Add to shortlist**.
* Pinned candidates survive server restarts and can be managed directly from the sidebar drawer.

### 6. Multi-Format Data Exports
The recruiter can download:
* 📊 **Ranking CSV:** Full applicant ranking table with all sub-scores.
* 📋 **Shortlist CSV:** Filtered table containing only shortlisted candidates.
* 📦 **Full JSON:** Complete raw evaluation payload.
* 📑 **Decision Report TXT:** Executive hiring summary.
* 👤 **Candidate Report TXT:** Detailed individual audit brief.

---

## 🚀 9. Quickstart: Installation & How to Run

### Prerequisites
* Python `3.10` or `3.11`
* [Ollama](https://ollama.ai) installed (optional, for AI summaries)

### Step 1: Clone & Setup Virtual Environment
```bash
git clone https://github.com/your-username/resume-screening-final-langgraph.git
cd resume-screening-final-langgraph

# Create virtual environment
python -m venv .venv

# Activate on Windows:
.venv\Scripts\activate
# Activate on Linux/macOS:
source .venv/bin/activate
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Configure Environment Variables
```bash
cp .env.example .env
```

### Step 4: Pull Local LLM (Optional)
```bash
ollama serve
ollama pull qwen2.5-coder:3b
```
*(If Ollama is not running, the system will seamlessly use built-in template fallbacks.)*

### Step 5: Start the Application

**Option A — Windows One-Click Script:**
```cmd
start_local.bat
```

**Option B — Manual Terminals:**

*Terminal 1 (Backend API):*
```bash
python backend/main.py
```
*API running at: `http://localhost:8000` | Swagger docs at: `http://localhost:8000/docs`*

*Terminal 2 (Frontend Dashboard):*
```bash
streamlit run frontend/app.py
```
*UI running at: `http://localhost:8501`*

---

## 🧪 10. Running Automated Tests

Run the full automated test suite covering parsers, matchers, scorers, rankers, database persistence, and API routes:

```bash
pytest tests/test_system.py -v
```

Run the integration tests (OCR → screening → interview questions, API uploads):

```bash
pytest tests/test_integration.py -v
```

---

## 🔗 11. Module Integration (OCR · Screening · Interview Questions)

The three team modules run as one LangGraph pipeline (`core/graph.py`):

```text
Upload (.txt / .pdf / .png / .jpg / .tiff)
   │
[resume_parser] ── integration/resume_input.py
   │   .txt / text PDF ─► text
   │   image / scanned PDF ─► OCR Agent (integration/ocr_agent.py) ─► raw text
   ▼
[section_detector … ranker]  ── Resume Screening Agent (core/legacy)
   ▼
[candidate_summary_llm]
   ▼
[interview_questions] ── Interview Question Agent (integration/interview_agent.py)
   ▼
[recruitment_report_llm] ─► [final_output] ─► API / Streamlit / SQLite
```

**Agreed data formats** are defined and validated in `integration/contracts.py`
(`OCRResult`, `ParsedResume`, `InterviewQuestions`, final candidate). Each candidate in the
API output now also carries `input_source`, `ocr` (engine, confidence, pages, error),
`parse_error` and `interview_questions` (`technical`, `hr_behavioral`,
`project_experience`, `skill_gap`).

**OCR**: install [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) (or set
`TESSERACT_CMD`). Without it, scanned resumes are flagged as unreadable instead of
crashing the batch.

**Demo:** see [`demo/DEMO.md`](demo/DEMO.md) for a step-by-step demo script with sample resumes.

**Team modules in use**:
- *Interview questions:* Divya's agent (`frontend/interview_generator.py`) generates them in the pipeline
  through `integration/divya_interview_adapter.py`. Set `INTERVIEW_AGENT=builtin` for the local generator instead.
- *OCR:* Vishwesh's `OCRAgent` (`ocr_agent_v2/ocr_agent`) is used automatically once its package is in the repo.
- *HR dashboard:* `streamlit run frontend/app.py` with `DATA_SOURCE_MODE=team` and the backend running.
  Uploads then go through the whole pipeline and are stored under the selected job.

**Plugging in another module**: set `OCR_AGENT_MODULE` to a module exposing
`extract_text(content: bytes, filename: str) -> str | dict`, or
`INTERVIEW_AGENT_MODULE` to a module exposing
`generate_questions(candidate: dict, jd: dict) -> dict`. Output is normalised and
validated, and the built-in implementation takes over if the module fails.

### Integration testing on 100 resumes

```bash
python evaluation/generate_test_resumes.py   # 100 resumes with ground truth (80 txt, 10 images, 10 scanned PDFs)
python evaluation/run_evaluation.py          # full pipeline + metrics
```

The run writes `evaluation/reports/evaluation_report.md`, `results.json` and `candidates.csv`,
covering data transfer between agents, OCR accuracy, skill extraction precision and recall,
ranking quality (Spearman, NDCG@10, pairwise order), interview question relevance, and timing.

---

## 📄 License
This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
