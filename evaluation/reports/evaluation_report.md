# TalentLens — Integration Test & Evaluation Report

Generated 2026-12-14T15:02:54 · 100 resumes · Python 3.13.14 · Windows-10-10.0.19045-SP0
Embedding model: `sentence-transformers/all-MiniLM-L6-v2` · OCR: {'external_module': None, 'vishwesh_agent': 'not_available', 'tesseract': 'not_available'} · Interview question sources: {'divya:fallback': 100}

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
- Mean questions per candidate: 12.7
- Missing required skills covered by skill-gap questions: **100.0%**
- Technical questions that name one of the candidate's skills: **100.0%**
- Project/experience questions that name the candidate's own project, employer or role: **75.0%**
- Questions mentioning the job title or a JD skill: 83.0%
- Distinct question sets (personalisation): 72/100

Sample (`resume_070_sofia_menon.txt`, rank 21, missing ['Docker']):

- **technical**
  - In 'Document QA Bot' you used Python. What was the hardest technical decision involving Python, and what alternatives did you consider?
  - As Data Scientist at Freshworks, how exactly did you use Machine Learning, and what would you improve in that work today?
  - As Machine Learning Engineer at Accenture, how exactly did you use NLP, and what would you improve in that work today?
  - How would you combine Python and Machine Learning to build a key component of a AI/ML Engineer system?
  - How do you test, debug and monitor the systems you build as a AI/ML Engineer?
- **hr_behavioral**
  - Tell me about a time you had to learn a new skill quickly to deliver on a project. How does that prepare you for this AI/ML Engineer role?
  - Describe a situation where a project did not go as planned. What did you do, and what was the outcome?
  - How do you collaborate with cross-functional teammates (PM/design/QA) when building features for a AI/ML Engineer team?
- **project_experience**
  - In your project "Fake News Detector", what was your specific contribution, what technical challenge did you face, and how did you measure success?
  - In your project "Document QA Bot", what was your specific contribution, what technical challenge did you face, and how did you measure success?
  - If you had to extend one of your past projects for a production AI/ML Engineer use case, what would you improve first (reliability, scalability, security, or UX) and why?
- **skill_gap**
  - Can you explain the fundamentals of Docker and where you have used it (or how you would apply it) for a AI/ML Engineer role?
  - How would you use AWS to solve a real problem in a AI/ML Engineer project? Walk through your approach and trade-offs.
  - Imagine a production issue involving Kubernetes in a AI/ML Engineer system. How would you debug, fix, and prevent it from recurring?
- **supplemented_from_template**
  - technical

## 6. Performance

- Total pipeline time: **57.64 s** (0.576 s per resume)

| Stage | Seconds |
|---|---|
| resume_parser | 1.429 |
| section_detector | 0.009 |
| information_extractor | 0.02 |
| jd_processor | 0.035 |
| bge_m3_embeddings | 35.892 |
| semantic_similarity | 0.016 |
| skill_matcher | 0.082 |
| experience_matcher | 9.976 |
| deterministic_scorer | 0.003 |
| ranker | 0.002 |
| candidate_summary_llm | 4.112 |
| interview_questions | 1.984 |
| recruitment_report_llm | 4.079 |
| final_output | 0.002 |
