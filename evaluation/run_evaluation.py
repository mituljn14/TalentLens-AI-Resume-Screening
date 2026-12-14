"""
End-to-end integration test and performance evaluation for TalentLens.

    python evaluation/generate_test_resumes.py          # once: builds 100 resumes
    python evaluation/run_evaluation.py                 # runs the full pipeline

Runs the complete LangGraph pipeline (input flow + OCR -> screening ->
summaries -> interview questions -> report) on the generated resume set, then
checks the output against the ground truth in manifest.json:

  1. Data transfer   - every resume reaches the output; every handoff validates
  2. OCR quality     - word/char accuracy vs. source text; skill recall vs. .txt
  3. Screening       - JD parsing, skill extraction P/R, matched/missing skills
  4. Scores & ranks  - score validity, formula re-check, rank/tier agreement
  5. Interview Qs    - completeness, gap coverage, personalisation, relevance
  6. Performance     - wall time per resume and per stage

Writes evaluation/reports/evaluation_report.md, results.json and candidates.csv.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import math
import os
import platform
import re
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TIER_ORDER = ["strong", "good", "partial", "irrelevant"]


# ─── small metric helpers ─────────────────────────────────────────────────────

def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9+#./]", "", s.lower())


def _words(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9+#./@-]+", text.lower())


def _levenshtein(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def ocr_accuracy(reference: str, hypothesis: str) -> Dict[str, float]:
    ref_w, hyp_w = _words(reference), _words(hypothesis)
    ref_c = " ".join(ref_w)
    hyp_c = " ".join(hyp_w)
    wer = _levenshtein(ref_w, hyp_w) / max(1, len(ref_w))
    cer = _levenshtein(ref_c, hyp_c) / max(1, len(ref_c)) if len(ref_c) < 6000 else \
        1 - difflib.SequenceMatcher(None, ref_c, hyp_c).ratio()
    return {"word_accuracy": round(max(0.0, 1 - wer) * 100, 2), "char_accuracy": round(max(0.0, 1 - cer) * 100, 2)}


def spearman(xs: List[float], ys: List[float]) -> float:
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return round(cov / (sx * sy), 4) if sx and sy else 0.0


def ndcg_at_k(relevances_in_rank_order: List[int], k: int) -> float:
    def dcg(rels):
        return sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(rels[:k]))
    ideal = dcg(sorted(relevances_in_rank_order, reverse=True))
    return round(dcg(relevances_in_rank_order) / ideal, 4) if ideal else 0.0


def _contains(text: str, term: str) -> bool:
    return _norm(term) in _norm(text)


def _skill_in(skill: str, found: List[str]) -> bool:
    """Lenient match used for scoring extraction (handles aliases like NLP)."""
    from core.legacy.skill_matcher import _skill_matches
    return any(_skill_matches(f, skill) or _skill_matches(skill, f) for f in found)


# ─── main evaluation ──────────────────────────────────────────────────────────

def evaluate(data_dir: Path, report_dir: Path) -> Dict[str, Any]:
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    truth = {r["filename"]: r for r in manifest["resumes"]}

    from core.graph import build_graph
    from integration.contracts import validate_final_output, validate_interview_questions
    from integration.ocr_agent import ocr_status

    graph = build_graph()
    resumes = [{"filename": f, "content": (data_dir / f).read_bytes()} for f in truth]

    # Time each node by streaming the graph's updates.
    stage_times: Dict[str, float] = {}
    state: Dict[str, Any] = {}
    t0 = time.perf_counter()
    last = t0
    for update in graph.stream({
        "resumes": resumes,
        "job_title": manifest["job_title"],
        "job_description": manifest["job_description"],
        "shortlist_size": 10,
    }, stream_mode="updates"):
        now = time.perf_counter()
        for node, delta in update.items():
            stage_times[node] = round(now - last, 3)
            state.update(delta or {})
        last = now
    total_time = time.perf_counter() - t0
    output = state["final_output"]
    cands = output["candidates"]
    by_file = {c["filename"]: c for c in cands}

    results: Dict[str, Any] = {"meta": {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "resumes": len(resumes),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "embedding_model": os.getenv("BGE_MODEL", "BAAI/bge-m3"),
        "ocr": ocr_status(),
        "interview_source_counts": {},
    }}

    # 1. Data transfer ---------------------------------------------------------
    problems = validate_final_output(output, expected_count=len(resumes))
    missing_files = sorted(set(truth) - set(by_file))
    unreadable = [c["filename"] for c in cands if c.get("parse_error")]
    results["data_transfer"] = {
        "input_resumes": len(resumes),
        "output_candidates": len(cands),
        "missing_from_output": missing_files,
        "contract_violations": problems,
        "integration_warnings": output.get("integration_warnings", []),
        "unreadable_resumes": unreadable,
        "passed": not problems and not missing_files,
    }

    # 2. OCR quality -----------------------------------------------------------
    ocr_rows = []
    for f, t in truth.items():
        if t["format"] == "text":
            continue
        c = by_file.get(f, {})
        raw = state_raw_text(state, f)
        acc = ocr_accuracy(t["source_text"], raw) if raw else {"word_accuracy": 0.0, "char_accuracy": 0.0}
        found = c.get("skills", {}).get("all", [])
        recall = sum(_skill_in(s, found) for s in t["skills"]) / len(t["skills"]) if t["skills"] else 1.0
        ocr_rows.append({
            "filename": f, "format": t["format"], "degradation": t["degradation"],
            "input_source": c.get("input_source"), "ocr_confidence": (c.get("ocr") or {}).get("confidence"),
            "error": c.get("parse_error"), **acc, "skill_recall": round(recall * 100, 2),
            "name_correct": bool(c.get("name")) and _norm(c.get("name") or "") == _norm(t["name"]),
            "email_correct": (c.get("email") or "").lower() == f"{t['name'].lower().replace(' ', '.')}@example.com",
        })
    ok_rows = [r for r in ocr_rows if not r["error"]]
    by_deg = defaultdict(list)
    for r in ok_rows:
        by_deg[r["degradation"]].append(r["word_accuracy"])
    results["ocr"] = {
        "files": len(ocr_rows),
        "processed": len(ok_rows),
        "failed": len(ocr_rows) - len(ok_rows),
        "mean_word_accuracy": _mean(r["word_accuracy"] for r in ok_rows),
        "mean_char_accuracy": _mean(r["char_accuracy"] for r in ok_rows),
        "mean_confidence": _mean(r["ocr_confidence"] for r in ok_rows if r["ocr_confidence"] is not None),
        "mean_skill_recall": _mean(r["skill_recall"] for r in ok_rows),
        "name_accuracy": _mean(100.0 * r["name_correct"] for r in ok_rows),
        "email_accuracy": _mean(100.0 * r["email_correct"] for r in ok_rows),
        "word_accuracy_by_degradation": {k: _mean(v) for k, v in sorted(by_deg.items())},
        "rows": ocr_rows,
    }

    # 3. Screening accuracy ----------------------------------------------------
    job = output["job"]
    jd_req_ok = sorted(map(_norm, job["required_skills"])) == sorted(map(_norm, manifest["expected_required_skills"]))
    jd_pref_ok = sorted(map(_norm, job["preferred_skills"])) == sorted(map(_norm, manifest["expected_preferred_skills"]))

    tp = fp = fn = 0
    req_exact = 0
    req_checked = 0
    text_only = [f for f, t in truth.items() if t["format"] == "text"]
    for f in text_only:
        t, c = truth[f], by_file[f]
        found = c["skills"]["all"]
        planted = t["skills"]
        hit = sum(_skill_in(s, found) for s in planted)
        tp += hit
        fn += len(planted) - hit
        fp += sum(1 for s in found if not _skill_in(s, planted))
        req_checked += 1
        got = sorted(map(_norm, c["skills"]["matched_required"]))
        exp = sorted(map(_norm, t["expected_matched_required"]))
        req_exact += got == exp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    results["screening"] = {
        "jd_required_skills_parsed": job["required_skills"],
        "jd_preferred_skills_parsed": job["preferred_skills"],
        "jd_required_correct": jd_req_ok,
        "jd_preferred_correct": jd_pref_ok,
        "skill_extraction_precision": round(precision * 100, 2),
        "skill_extraction_recall": round(recall * 100, 2),
        "skill_extraction_f1": round(2 * precision * recall / (precision + recall) * 100, 2) if precision + recall else 0.0,
        "matched_required_exact_match_rate": round(req_exact / max(1, req_checked) * 100, 2),
        "evaluated_on": f"{len(text_only)} text resumes (OCR files scored separately)",
    }

    # 4. Scores & ranking ------------------------------------------------------
    weights_bad = []
    for c in cands:
        s, w = c["scores"], c.get("score_weights") or {}
        # Unreadable resumes are zeroed after scoring by design, so skip them here.
        if w and not c.get("parse_error"):
            # score_weights keys come from core/legacy/scorer.py
            recomputed = (s["semantic"] * w.get("semantic", 0) + s["required_skills"] * w.get("required_skill", 0)
                          + s["preferred_skills"] * w.get("preferred_skill", 0) + s["experience"] * w.get("experience", 0))
            if abs(recomputed - s["final"]) > 0.6:
                weights_bad.append(c["filename"])
    rel = [truth[c["filename"]]["relevance"] for c in cands]
    finals = [c["scores"]["final"] for c in cands]
    tier_scores = defaultdict(list)
    for c in cands:
        tier_scores[truth[c["filename"]]["tier"]].append(c["scores"]["final"])
    pairs = correct = 0
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            if rel[i] != rel[j]:
                pairs += 1
                correct += rel[i] > rel[j]  # i is ranked above j
    n_strong = sum(1 for r in rel if r == 3)
    tier_means = {t: _mean(tier_scores[t]) for t in TIER_ORDER}
    readable = [c for c in cands if not c.get("parse_error")]
    r_rel = [truth[c["filename"]]["relevance"] for c in readable]
    r_fin = [c["scores"]["final"] for c in readable]
    r_pairs = r_correct = 0
    for i in range(len(readable)):
        for j in range(i + 1, len(readable)):
            if r_rel[i] != r_rel[j]:
                r_pairs += 1
                r_correct += r_rel[i] > r_rel[j]
    r_strong = sum(1 for r in r_rel if r == 3)
    results["ranking_readable_only"] = {
        "candidates": len(readable),
        "spearman_score_vs_relevance": spearman(r_fin, r_rel) if readable else 0.0,
        "pairwise_order_accuracy": round(r_correct / r_pairs * 100, 2) if r_pairs else 0.0,
        "ndcg_at_10": ndcg_at_k(r_rel, 10),
        "precision_at_n_strong": round(sum(1 for r in r_rel[:r_strong] if r == 3) / max(1, r_strong) * 100, 2),
        "n_strong": r_strong,
    }
    results["ranking"] = {
        "score_formula_mismatches": weights_bad,
        "spearman_score_vs_relevance": spearman(finals, rel),
        "pairwise_order_accuracy": round(correct / pairs * 100, 2) if pairs else 0.0,
        "ndcg_at_10": ndcg_at_k(rel, 10),
        f"precision_at_{n_strong}_strong": round(sum(1 for r in rel[:n_strong] if r == 3) / max(1, n_strong) * 100, 2),
        "top10_tiers": [truth[c["filename"]]["tier"] for c in cands[:10]],
        "mean_score_by_tier": tier_means,
        "score_range_by_tier": {t: [min(tier_scores[t]), max(tier_scores[t])] for t in TIER_ORDER if tier_scores[t]},
        "tier_means_monotonic": all(tier_means[a] > tier_means[b] for a, b in zip(TIER_ORDER, TIER_ORDER[1:])),
    }

    # 5. Interview questions ---------------------------------------------------
    jd_terms = job["required_skills"] + job["preferred_skills"] + [manifest["job_title"]]
    complete = invalid = 0
    gap_cov, tech_rel, proj_pers, jd_rel, sources = [], [], [], [], defaultdict(int)
    signatures = set()
    q_counts = []
    for c in cands:
        q = c.get("interview_questions") or {}
        if validate_interview_questions(q):
            invalid += 1
            continue
        sources[q["source"]] += 1
        complete += all(q[k] for k in ("technical", "hr_behavioral", "project_experience", "skill_gap"))
        all_q = q["technical"] + q["hr_behavioral"] + q["project_experience"] + q["skill_gap"]
        q_counts.append(len(all_q))
        signatures.add(tuple(all_q))
        missing = c["skills"]["missing_required"][:3]
        if missing:
            gap_text = " ".join(q["skill_gap"])
            gap_cov.append(sum(_contains(gap_text, s) for s in missing) / len(missing))
        matched = c["skills"]["matched_required"] + c["skills"]["matched_preferred"] + c["skills"]["all"]
        if matched:
            tech_text = " ".join(q["technical"])
            tech_rel.append(any(_contains(tech_text, s) for s in matched))
        anchors = [p.get("name") for p in c.get("projects", []) if p.get("name")] + \
                  [e.get("company") for e in c.get("experience", []) if e.get("company")] + \
                  [e.get("job_title") for e in c.get("experience", []) if e.get("job_title")]
        if anchors:
            proj_text = " ".join(q["project_experience"])
            proj_pers.append(any(_contains(proj_text, a) for a in anchors))
        jd_rel.append(sum(any(_contains(x, term) for term in jd_terms) for x in all_q) / len(all_q))
    results["meta"]["interview_source_counts"] = dict(sources)
    results["interview_questions"] = {
        "candidates_with_valid_output": len(cands) - invalid,
        "all_four_categories_present": round(complete / max(1, len(cands)) * 100, 2),
        "mean_questions_per_candidate": _mean(q_counts),
        "missing_skill_coverage": _mean(100 * x for x in gap_cov),
        "technical_mentions_candidate_skill": _mean(100.0 * x for x in tech_rel),
        "project_questions_reference_resume": _mean(100.0 * x for x in proj_pers),
        "questions_mentioning_job_title_or_skill": _mean(100 * x for x in jd_rel),
        "unique_question_sets": f"{len(signatures)}/{len(cands)}",
        "sources": dict(sources),
    }

    # 6. Performance -----------------------------------------------------------
    results["performance"] = {
        "total_seconds": round(total_time, 2),
        "seconds_per_resume": round(total_time / max(1, len(resumes)), 3),
        "stage_seconds": stage_times,
    }

    # Per-candidate CSV + JSON + Markdown --------------------------------------
    report_dir.mkdir(parents=True, exist_ok=True)
    with open(report_dir / "candidates.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "filename", "tier", "format", "input_source", "final", "semantic",
                    "required", "preferred", "experience", "matched_required", "missing_required",
                    "interview_source", "parse_error"])
        for c in cands:
            t = truth[c["filename"]]
            s = c["scores"]
            w.writerow([c["rank"], c["filename"], t["tier"], t["format"], c.get("input_source"), s["final"],
                        s["semantic"], s["required_skills"], s["preferred_skills"], s["experience"],
                        "; ".join(c["skills"]["matched_required"]), "; ".join(c["skills"]["missing_required"]),
                        (c.get("interview_questions") or {}).get("source"), c.get("parse_error") or ""])
    sample = next((c for c in cands if c["skills"]["missing_required"] and c.get("interview_questions")), cands[0])
    results["sample_interview_questions"] = {"filename": sample["filename"], "rank": sample["rank"],
                                             "missing_required": sample["skills"]["missing_required"],
                                             "questions": sample.get("interview_questions")}
    (report_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (report_dir / "evaluation_report.md").write_text(render_markdown(results), encoding="utf-8")
    return results


def state_raw_text(state: Dict[str, Any], filename: str) -> str:
    for c in state.get("candidates", []):
        if c.get("filename") == filename:
            return c.get("raw_text") or ""
    return ""


def _mean(values) -> float:
    vals = [float(v) for v in values]
    return round(statistics.mean(vals), 2) if vals else 0.0


def _pf(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def render_markdown(r: Dict[str, Any]) -> str:
    m, d, o, s, k, q, p = (r["meta"], r["data_transfer"], r["ocr"], r["screening"], r["ranking"],
                           r["interview_questions"], r["performance"])
    lines = [
        "# TalentLens — Integration Test & Evaluation Report",
        "",
        f"Generated {m['generated_at']} · {m['resumes']} resumes · Python {m['python']} · {m['platform']}",
        f"Embedding model: `{m['embedding_model']}` · OCR: {m['ocr']} · Interview question sources: {m['interview_source_counts']}",
        "",
        "## 1. Data transfer between agents",
        "",
        f"- Resumes in → candidates out: **{d['input_resumes']} → {d['output_candidates']}** ({_pf(d['passed'])})",
        f"- Contract violations: **{len(d['contract_violations'])}**",
        f"- Input-flow warnings: {len(d['integration_warnings'])}",
        f"- Unreadable resumes (kept in output, flagged): {len(d['unreadable_resumes'])}",
    ]
    lines += [f"  - {v}" for v in d["contract_violations"][:10]]
    lines += [
        "",
        "## 2. OCR output quality",
        "",
        f"- Scanned / image resumes: {o['files']} (processed {o['processed']}, failed {o['failed']})",
    ]
    if o["processed"]:
        lines += [
            f"- Mean word accuracy: **{o['mean_word_accuracy']}%** · char accuracy: **{o['mean_char_accuracy']}%** · Tesseract confidence: {o['mean_confidence']}",
            f"- Skill recall after OCR: **{o['mean_skill_recall']}%** · name correct: {o['name_accuracy']}% · email correct: {o['email_accuracy']}%",
            "",
            "| Degradation | Mean word accuracy |",
            "|---|---|",
            *[f"| {k} | {v}% |" for k, v in o["word_accuracy_by_degradation"].items()],
        ]
    else:
        lines.append("- OCR engine not available on this machine: OCR files were routed to the OCR Agent, "
                     "returned a clear error, and were kept in the ranking as unreadable (no crash).")
    lines += [
        "",
        "## 3. Screening accuracy",
        "",
        f"- JD required skills parsed: {s['jd_required_skills_parsed']} ({_pf(s['jd_required_correct'])})",
        f"- JD preferred skills parsed: {s['jd_preferred_skills_parsed']} ({_pf(s['jd_preferred_correct'])})",
        f"- Skill extraction on {s['evaluated_on']}: precision **{s['skill_extraction_precision']}%**, "
        f"recall **{s['skill_extraction_recall']}%**, F1 **{s['skill_extraction_f1']}%**",
        f"- Matched-required list exactly equal to ground truth: **{s['matched_required_exact_match_rate']}%** of candidates",
        "",
        "## 4. Matching scores and rankings",
        "",
        f"- Final score = weighted sum of components: {_pf(not k['score_formula_mismatches'])} "
        f"({len(k['score_formula_mismatches'])} mismatches)",
        f"- Spearman correlation, score vs. true relevance: **{k['spearman_score_vs_relevance']}**",
        f"- Cross-tier pairs ordered correctly: **{k['pairwise_order_accuracy']}%**",
        f"- NDCG@10: **{k['ndcg_at_10']}**",
        *[f"- {key.replace('_', ' ').capitalize()}: **{val}%**" for key, val in k.items() if key.startswith("precision_at")],
        f"- Tier means strictly decreasing (strong > good > partial > irrelevant): {_pf(k['tier_means_monotonic'])}",
        "",
        "",
        f"Excluding the {d['output_candidates'] - r['ranking_readable_only']['candidates']} unreadable resumes "
        f"({r['ranking_readable_only']['candidates']} readable): Spearman **{r['ranking_readable_only']['spearman_score_vs_relevance']}**, "
        f"pairwise order **{r['ranking_readable_only']['pairwise_order_accuracy']}%**, NDCG@10 **{r['ranking_readable_only']['ndcg_at_10']}**, "
        f"precision@{r['ranking_readable_only']['n_strong']} strong **{r['ranking_readable_only']['precision_at_n_strong']}%**",
        "",
        "| Tier | Mean final score | Range |",
        "|---|---|---|",
        *[f"| {t} | {k['mean_score_by_tier'][t]} | {k['score_range_by_tier'].get(t)} |" for t in TIER_ORDER],
        "",
        f"Top 10 by tier: {', '.join(k['top10_tiers'])}",
        "",
        "## 5. Interview question relevance",
        "",
        f"- Valid structured output: {q['candidates_with_valid_output']} candidates; all four categories present: **{q['all_four_categories_present']}%**",
        f"- Mean questions per candidate: {q['mean_questions_per_candidate']}",
        f"- Missing required skills covered by skill-gap questions: **{q['missing_skill_coverage']}%**",
        f"- Technical questions that name one of the candidate's skills: **{q['technical_mentions_candidate_skill']}%**",
        f"- Project/experience questions that name the candidate's own project, employer or role: **{q['project_questions_reference_resume']}%**",
        f"- Questions mentioning the job title or a JD skill: {q['questions_mentioning_job_title_or_skill']}%",
        f"- Distinct question sets (personalisation): {q['unique_question_sets']}",
        "",
        f"Sample (`{r['sample_interview_questions']['filename']}`, rank {r['sample_interview_questions']['rank']}, "
        f"missing {r['sample_interview_questions']['missing_required']}):",
        "",
    ]
    for cat, items in (r["sample_interview_questions"]["questions"] or {}).items():
        if isinstance(items, list):
            lines.append(f"- **{cat}**")
            lines += [f"  - {x}" for x in items]
    lines += [
        "",
        "## 6. Performance",
        "",
        f"- Total pipeline time: **{p['total_seconds']} s** ({p['seconds_per_resume']} s per resume)",
        "",
        "| Stage | Seconds |",
        "|---|---|",
        *[f"| {n} | {t} |" for n, t in p["stage_seconds"].items()],
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "evaluation" / "test_data"))
    ap.add_argument("--out", default=str(ROOT / "evaluation" / "reports"))
    args = ap.parse_args()
    res = evaluate(Path(args.data), Path(args.out))
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    print(render_markdown(res))
