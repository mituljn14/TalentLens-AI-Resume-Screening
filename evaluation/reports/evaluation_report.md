# TalentLens — Integration Test & Evaluation Report

Generated 2026-12-14T15:13:28 · 100 resumes · Python 3.13.14 · Windows-10-10.0.19045-SP0
Embedding model: `sentence-transformers/all-MiniLM-L6-v2` · OCR: {'external_module': None, 'vishwesh_agent': 'not_available', 'tesseract': 'ok'} · Interview question sources: {'divya:fallback': 100}

## 1. Data transfer between agents

- Resumes in → candidates out: **100 → 100** (PASS)
- Contract violations: **0**
- Input-flow warnings: 0
- Unreadable resumes (kept in output, flagged): 0

## 2. OCR output quality

- Scanned / image resumes: 20 (processed 20, failed 0)
- Mean word accuracy: **98.64%** · char accuracy: **99.58%** · Tesseract confidence: 93.99
- Skill recall after OCR: **98.46%** · name correct: 100.0% · email correct: 100.0%

| Degradation | Mean word accuracy |
|---|---|
| blur | 98.79% |
| clean | 99.6% |
| low_contrast | 100.0% |
| noise | 98.97% |
| skew | 95.44% |
| small | 99.58% |

## 3. Screening accuracy

- JD required skills parsed: ['Python', 'Machine Learning', 'NLP', 'PyTorch', 'Docker', 'SQL'] (PASS)
- JD preferred skills parsed: ['AWS', 'Kubernetes', 'LangChain'] (PASS)
- Skill extraction on 80 text resumes (OCR files scored separately): precision **100.0%**, recall **100.0%**, F1 **100.0%**
- Matched-required list exactly equal to ground truth: **100.0%** of candidates

## 4. Matching scores and rankings

- Final score = weighted sum of components: PASS (0 mismatches)
- Spearman correlation, score vs. true relevance: **0.9677**
- Cross-tier pairs ordered correctly: **99.95%**
- NDCG@10: **1.0**
- Precision at 25 strong: **96.0%**
- Tier means strictly decreasing (strong > good > partial > irrelevant): PASS


Excluding the 0 unreadable resumes (100 readable): Spearman **0.9677**, pairwise order **99.95%**, NDCG@10 **1.0**, precision@25 strong **96.0%**

| Tier | Mean final score | Range |
|---|---|---|
| strong | 87.38 | [79.01, 90.85] |
| good | 74.16 | [68.9, 79.46] |
| partial | 55.83 | [47.25, 62.99] |
| irrelevant | 38.23 | [35.73, 41.0] |

Top 10 by tier: strong, strong, strong, strong, strong, strong, strong, strong, strong, strong

## 5. Interview question relevance

- Valid structured output: 100 candidates; all four categories present: **100.0%**
- Mean questions per candidate: 13.0
- Missing required skills covered by skill-gap questions: **100.0%**
- Technical questions that name one of the candidate's skills: **100.0%**
- Project/experience questions that name the candidate's own project, employer or role: **75.0%**
- Questions mentioning the job title or a JD skill: 82.01%
- Distinct question sets (personalisation): 87/100

Sample (`resume_049_vikram_rao.pdf`, rank 20, missing ['SQL']):

- **technical**
  - In 'Document QA Bot' you used Python. What was the hardest technical decision involving Python, and what alternatives did you consider?
  - As - Wrote SQL queries to build feature tables, how exactly did you use Machine Learning, and what would you improve in that work today?
  - Walk us through a production problem you solved using NLP. What trade-offs did you make?
  - How would you combine Python and Machine Learning to build a key component of a AI/ML Engineer system?
  - How do you test, debug and monitor the systems you build as a AI/ML Engineer?
- **hr_behavioral**
  - Tell me about a time you had to learn a new skill quickly to deliver on a project. How does that prepare you for this AI/ML Engineer role?
  - Describe a situation where a project did not go as planned. What did you do, and what was the outcome?
  - How do you collaborate with cross-functional teammates (PM/design/QA) when building features for a AI/ML Engineer team?
- **project_experience**
  - In your project "Document QA Bot", what was your specific contribution, what technical challenge did you face, and how did you measure success?
  - If you had to extend one of your past projects for a production AI/ML Engineer use case, what would you improve first (reliability, scalability, security, or UX) and why?
- **skill_gap**
  - Can you explain the fundamentals of SQL and where you have used it (or how you would apply it) for a AI/ML Engineer role?
- **supplemented_from_template**
  - technical

## 6. Performance

- Total pipeline time: **126.29 s** (1.263 s per resume)

| Stage | Seconds |
|---|---|
| resume_parser | 71.139 |
| section_detector | 0.009 |
| information_extractor | 0.024 |
| jd_processor | 0.05 |
| bge_m3_embeddings | 38.02 |
| semantic_similarity | 0.006 |
| skill_matcher | 0.034 |
| experience_matcher | 6.566 |
| deterministic_scorer | 0.001 |
| ranker | 0.0 |
| candidate_summary_llm | 4.089 |
| interview_questions | 2.302 |
| recruitment_report_llm | 4.048 |
| final_output | 0.003 |
