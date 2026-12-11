# TalentLens — Integration Test & Evaluation Report

Generated 2026-12-11T19:17:50 · 100 resumes · Python 3.13.14 · Windows-10-10.0.19045-SP0
Embedding model: `sentence-transformers/all-MiniLM-L6-v2` · OCR: {'external_module': None, 'tesseract': 'not_available'} · Interview question sources: {'template': 100}

## 1. Data transfer between agents

- Resumes in → candidates out: **100 → 100** (PASS)
- Contract violations: **0**
- Input-flow warnings: 0
- Unreadable resumes (kept in output, flagged): 20

## 2. OCR output quality

- Scanned / image resumes: 20 (processed 0, failed 20)
- OCR engine not available on this machine: OCR files were routed to the OCR Agent, returned a clear error, and were kept in the ranking as unreadable (no crash).

## 3. Screening accuracy

- JD required skills parsed: ['Python', 'Machine Learning', 'NLP', 'PyTorch', 'Docker', 'SQL'] (PASS)
- JD preferred skills parsed: ['AWS', 'Kubernetes', 'LangChain'] (PASS)
- Skill extraction on 80 text resumes (OCR files scored separately): precision **100.0%**, recall **100.0%**, F1 **100.0%**
- Matched-required list exactly equal to ground truth: **100.0%** of candidates

## 4. Matching scores and rankings

- Final score = weighted sum of components: PASS (0 mismatches)
- Spearman correlation, score vs. true relevance: **0.6222**
- Cross-tier pairs ordered correctly: **82.0%**
- NDCG@10: **1.0**
- Precision at 25 strong: **80.0%**
- Tier means strictly decreasing (strong > good > partial > irrelevant): PASS


Excluding the 20 unreadable resumes (80 readable): Spearman **0.9683**, pairwise order **100.0%**, NDCG@10 **1.0**, precision@20 strong **100.0%**

| Tier | Mean final score | Range |
|---|---|---|
| strong | 70.25 | [0.0, 90.78] |
| good | 59.33 | [0.0, 79.46] |
| partial | 44.67 | [0.0, 62.99] |
| irrelevant | 30.63 | [0.0, 41.0] |

Top 10 by tier: strong, strong, strong, strong, strong, strong, strong, strong, strong, strong

## 5. Interview question relevance

- Valid structured output: 100 candidates; all four categories present: **100.0%**
- Mean questions per candidate: 13.12
- Missing required skills covered by skill-gap questions: **100.0%**
- Technical questions that name one of the candidate's skills: **100.0%**
- Project/experience questions that name the candidate's own project, employer or role: **100.0%**
- Questions mentioning the job title or a JD skill: 61.04%
- Distinct question sets (personalisation): 81/100

Sample (`resume_070_sofia_menon.txt`, rank 21, missing ['Docker']):

- **technical**
  - In 'Document QA Bot' you used Python. What was the hardest technical decision involving Python, and what alternatives did you consider?
  - As Data Scientist at Freshworks, how exactly did you use Machine Learning, and what would you improve in that work today?
  - As Machine Learning Engineer at Accenture, how exactly did you use NLP, and what would you improve in that work today?
  - How would you combine Python and Machine Learning to build a key component of a AI/ML Engineer system?
  - How do you test, debug and monitor the systems you build as a AI/ML Engineer?
- **hr_behavioral**
  - Why are you interested in the AI/ML Engineer position, and what do you want to learn in your next role?
  - Tell us about a time you disagreed with a teammate on a technical decision. How was it resolved?
  - Describe a deadline you were at risk of missing. What did you do?
  - How do you explain a complex technical result to non-technical stakeholders?
- **project_experience**
  - In your project 'Fake News Detector', what was your exact contribution and what would you do differently now?
  - In your project 'Document QA Bot', what was your exact contribution and what would you do differently now?
  - As Machine Learning Engineer at Accenture, which result are you most proud of, and how did you measure its impact?
  - As Data Scientist at Freshworks, which result are you most proud of, and how did you measure its impact?
- **skill_gap**
  - The role requires Docker, which is not listed on your resume. What is your exposure to it, and how would you get productive with it in the first month?
  - AWS is a plus for this team. Have you worked with anything similar?

## 6. Performance

- Total pipeline time: **43.43 s** (0.434 s per resume)

| Stage | Seconds |
|---|---|
| resume_parser | 1.092 |
| section_detector | 0.009 |
| information_extractor | 0.02 |
| jd_processor | 0.034 |
| bge_m3_embeddings | 23.447 |
| semantic_similarity | 0.008 |
| skill_matcher | 0.073 |
| experience_matcher | 6.587 |
| deterministic_scorer | 0.001 |
| ranker | 0.0 |
| candidate_summary_llm | 4.073 |
| interview_questions | 4.025 |
| recruitment_report_llm | 4.054 |
| final_output | 0.004 |
