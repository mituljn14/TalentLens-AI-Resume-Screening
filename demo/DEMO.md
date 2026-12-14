# TalentLens: demo guide

A short script for the project demo: start the app, upload a batch, and show each agent's output.

## Before the demo (once)

```powershell
pip install -r requirements.txt
```

- Install Tesseract (for scanned resumes): `winget install UB-Mannheim.TesseractOCR`
- Copy `.env.example` to `.env` and set:
  - `TESSERACT_CMD=C:/Program Files/Tesseract-OCR/tesseract.exe`
  - `DATA_SOURCE_MODE=team`
  - optional: `BGE_MODEL=sentence-transformers/all-MiniLM-L6-v2` (faster on CPU)
- Start both once before the demo, so the embedding model is downloaded and cached.

## Start the app (two terminals)

```powershell
python backend/main.py
```

```powershell
streamlit run frontend/app.py
```

Check that `http://localhost:8000/api/health` shows `"tesseract": "ok"` under `ocr`.

## Demo steps (about 5 minutes)

1. **Create a job.** Title "AI/ML Engineer", and paste the text from `demo/job_description.txt`.
2. **Upload all 7 files in `demo/sample_resumes/`** in one go. They cover every input type:

   | File | What it shows |
   |---|---|
   | `resume_001_emily_gupta.txt`, `resume_005_riya_mehta.txt` | strong text resumes |
   | `resume_kiran_rao.docx` | Word resume |
   | `resume_008_meera_mehta.txt` | unrelated candidate, should rank last |
   | `resume_009_sofia_wang.pdf` | scanned PDF → OCR Agent |
   | `resume_014_tanvi_kulkarni.jpg` | photo of a tilted resume → OCR Agent |
   | `resume_019_neha_singh.pdf` | tilted scanned PDF → OCR Agent |

3. **Upload status.** Each file shows how it was read: text, Word, or "Scanned OCR Used" with confidence.
4. **Rankings.** Strong candidates at the top, the unrelated one at the bottom. Point out the score breakdown (meaning match, required skills, preferred skills, experience).
5. **Candidate profile.** Open a scanned candidate: the OCR badge, matched and missing skills, summary.
6. **Interview kit.** Technical, project and behavioural questions, each with difficulty and what to listen for. Missing skills get their own questions.
7. **Export.** Download the shortlist / candidate report.

## Numbers to quote (from `evaluation/TESTING_REPORT.md`)

- 100 test resumes, 100 results, no data lost between agents
- OCR: 98.6% word accuracy on scans and photos
- Skill matching: 100% precision and recall
- Ranking vs. true relevance: Spearman 0.97, top 10 all strong candidates
- Every missing skill gets an interview question
- About 1.3 s per resume on a laptop CPU

## If something goes wrong

- **Files marked "Failed: OCR unavailable":** Tesseract is not found; check `TESSERACT_CMD` in `.env` and restart the backend.
- **Dashboard shows mock candidates:** the backend isn't running or `DATA_SOURCE_MODE` isn't `team`; switch mode in the sidebar.
- **First upload is slow:** the embedding model is loading; that's why you start both once beforehand.
