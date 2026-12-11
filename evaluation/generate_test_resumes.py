"""
Generate the 100-resume integration test set with known ground truth.

    python evaluation/generate_test_resumes.py [--out evaluation/test_data] [--count 100]

Each resume is built from a fixed random seed, so the set is reproducible.
Candidates fall into four relevance tiers for the ML Engineer job description:

    strong     (3) all required skills, most preferred skills, ML work history
    good       (2) most required skills, some preferred
    partial    (1) a few required skills (e.g. backend / data roles)
    irrelevant (0) no required skills (non-technical roles)

File formats are mixed to exercise the whole input flow:
    80% .txt, 10% image (.png/.jpg, some skewed / noisy / low contrast),
    10% scanned PDF (image-only, no text layer -> must go through OCR).

manifest.json records, per file: tier, planted skills, the expected matched /
missing required skills, the format, the degradation applied, and the exact
source text (used to measure OCR accuracy).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

JOB_TITLE = "AI/ML Engineer"
JOB_DESCRIPTION = """Job Title: AI/ML Engineer

We are hiring an AI/ML Engineer to build and deploy NLP and machine learning systems.

Responsibilities:
- Design, train and evaluate machine learning models for text understanding
- Build NLP pipelines that process millions of documents
- Deploy models as containerised services and monitor them in production
- Work with data engineers to build reliable SQL data pipelines
- Collaborate with product teams to ship LLM-powered features

Requirements:
- Python (required)
- Machine Learning (required)
- NLP (required)
- PyTorch (required)
- Docker (required)
- SQL (required)
- 3+ years of experience in ML

Preferred:
- AWS
- Kubernetes
- LangChain
"""

REQUIRED = ["Python", "Machine Learning", "NLP", "PyTorch", "Docker", "SQL"]
PREFERRED = ["AWS", "Kubernetes", "LangChain"]
IMPLIES = {"PostgreSQL": "SQL"}

TIERS = {
    "strong": 3,
    "good": 2,
    "partial": 1,
    "irrelevant": 0,
}

FIRST = ["Aarav", "Diya", "Rohan", "Isha", "Kabir", "Meera", "Arjun", "Priya", "Vikram", "Ananya",
         "Neha", "Rahul", "Sneha", "Karan", "Pooja", "Aditya", "Riya", "Siddharth", "Tanvi", "Nikhil",
         "Emily", "James", "Sofia", "Lucas", "Chen", "Fatima", "Omar", "Hana", "Mateo", "Zara"]
LAST = ["Sharma", "Patel", "Iyer", "Gupta", "Reddy", "Nair", "Kulkarni", "Joshi", "Mehta", "Rao",
        "Deshpande", "Kapoor", "Singh", "Bose", "Menon", "Smith", "Garcia", "Wang", "Khan", "Silva"]

ML_EXTRA = ["TensorFlow", "Scikit-learn", "Pandas", "NumPy", "Hugging Face", "BERT", "Transformer",
            "FastAPI", "Git", "MLflow", "Deep Learning", "Computer Vision", "FAISS", "Linux"]
BACKEND_EXTRA = ["Java", "Spring Boot", "PostgreSQL", "Redis", "REST API", "Git", "Linux", "Flask",
                 "Django", "MongoDB", "Kafka", "Microservices", "JavaScript", "React"]
NONTECH_SKILLS = ["Financial Reporting", "Tally", "Budgeting", "Adobe Photoshop", "Figma", "Branding",
                  "Negotiation", "Customer Relationship Management", "Event Planning", "Public Speaking",
                  "Recruitment", "Payroll", "Content Writing", "Social Media Marketing"]

ML_ROLES = [
    ("Machine Learning Engineer", ["Trained and deployed text classification models with PyTorch",
                                   "Built NLP pipelines processing 2M documents per day",
                                   "Packaged models in Docker and served them behind FastAPI"]),
    ("Data Scientist", ["Developed churn prediction models using machine learning",
                        "Wrote SQL queries to build feature tables",
                        "Evaluated models with cross validation and A/B tests"]),
    ("NLP Engineer", ["Fine-tuned BERT models for named entity recognition",
                      "Built semantic search over support tickets",
                      "Monitored model drift in production"]),
]
BACKEND_ROLES = [
    ("Backend Developer", ["Built REST APIs for an e-commerce platform",
                           "Optimised PostgreSQL queries and indexes",
                           "Containerised services with Docker"]),
    ("Data Analyst", ["Created SQL dashboards for sales reporting",
                      "Automated weekly reports with Python scripts",
                      "Presented insights to business stakeholders"]),
    ("Software Engineer", ["Maintained Java microservices",
                           "Wrote unit and integration tests",
                           "Handled on-call production support"]),
]
NONTECH_ROLES = [
    ("Accountant", ["Prepared monthly financial statements", "Managed vendor payments and reconciliations",
                    "Assisted with annual audits"]),
    ("Graphic Designer", ["Designed brand identity for retail clients", "Created social media creatives",
                          "Worked with marketing on campaign visuals"]),
    ("Sales Executive", ["Exceeded quarterly sales targets by 20%", "Managed key client accounts",
                         "Negotiated contracts with distributors"]),
    ("HR Coordinator", ["Coordinated campus recruitment drives", "Processed payroll for 300 employees",
                        "Organised employee engagement events"]),
]
COMPANIES = ["Infosys", "TCS", "Wipro", "Accenture", "Zoho", "Freshworks", "Flipkart", "Swiggy",
             "Razorpay", "Deloitte", "Capgemini", "Mindtree", "Persistent Systems", "Tech Mahindra"]
DEGREES_TECH = ["B.Tech Computer Science", "M.Tech Artificial Intelligence", "B.E. Information Technology",
                "M.Sc Data Science"]
DEGREES_NONTECH = ["B.Com Accounting", "BBA Marketing", "B.Des Communication Design", "MBA Human Resources"]
COLLEGES = ["IIT Bombay", "NIT Trichy", "VIT Vellore", "Pune University", "BITS Pilani", "Anna University",
            "Christ University", "Symbiosis Institute"]
ML_PROJECTS = [("Resume Ranker", ["Python", "NLP", "FAISS"]),
               ("Fake News Detector", ["PyTorch", "BERT"]),
               ("Document QA Bot", ["LangChain", "Python"]),
               ("Sales Forecasting", ["Python", "Scikit-learn", "SQL"])]
BACKEND_PROJECTS = [("Inventory API", ["Java", "Spring Boot", "PostgreSQL"]),
                    ("Chat App", ["JavaScript", "React", "Redis"]),
                    ("Expense Tracker", ["Python", "Flask", "SQL"])]


def _pick_skills(rng: random.Random, tier: str) -> list[str]:
    if tier == "strong":
        req = list(REQUIRED)
        pref = rng.sample(PREFERRED, rng.choice([2, 3]))
        extra = rng.sample(ML_EXTRA, 4)
    elif tier == "good":
        req = rng.sample(REQUIRED, rng.choice([4, 5]))
        if "Python" not in req:
            req[0] = "Python"
        pref = rng.sample(PREFERRED, rng.choice([0, 1]))
        extra = rng.sample(ML_EXTRA, 3)
    elif tier == "partial":
        req = rng.sample(["Python", "SQL", "Docker"], rng.choice([1, 2, 3]))
        pref = rng.sample(["AWS", "Kubernetes"], rng.choice([0, 1]))
        extra = rng.sample(BACKEND_EXTRA, 5)
    else:
        req, pref = [], []
        extra = rng.sample(NONTECH_SKILLS, 5)
    skills = list(dict.fromkeys(req + pref + extra))
    rng.shuffle(skills)
    return skills


def _resume_text(rng: random.Random, name: str, tier: str, skills: list[str]) -> str:
    email = f"{name.lower().replace(' ', '.')}@example.com"
    phone = f"+91 9{rng.randint(100000000, 999999999)}"
    if tier in ("strong", "good"):
        roles, degrees, projects = ML_ROLES, DEGREES_TECH, ML_PROJECTS
        summary = "Machine learning practitioner focused on NLP and production model deployment."
    elif tier == "partial":
        roles, degrees, projects = BACKEND_ROLES, DEGREES_TECH, BACKEND_PROJECTS
        summary = "Software professional building backend services and data reports."
    else:
        roles, degrees, projects = NONTECH_ROLES, DEGREES_NONTECH, []
        summary = "Business professional with a record of delivering results for clients."

    years = {"strong": rng.randint(4, 8), "good": rng.randint(2, 5),
             "partial": rng.randint(1, 6), "irrelevant": rng.randint(1, 8)}[tier]
    n_jobs = 2 if years >= 3 else 1
    chosen_roles = rng.sample(roles, n_jobs)
    end_year = 2026
    exp_lines = []
    for title, bullets in chosen_roles:
        current = end_year == 2026
        last_year = end_year if current else end_year - 1
        start = last_year - max(1, years // n_jobs) + (1 if not current else 0)
        end = "Present" if current else f"Dec {last_year}"
        exp_lines += [title, rng.choice(COMPANIES), f"Jan {start} – {end}"]
        exp_lines += [f"- {b}" for b in rng.sample(bullets, 2)]
        exp_lines.append("")
        end_year = start

    proj_lines = []
    for pname, tech in rng.sample(projects, min(2, len(projects))):
        proj_lines += [pname, f"Built {pname.lower()} as an end-to-end project.",
                       f"Technologies: {', '.join(tech)}", ""]

    grad = end_year - rng.randint(0, 1)
    parts = [
        name,
        f"{email} | {phone} | linkedin.com/in/{name.lower().replace(' ', '')}",
        "",
        "SUMMARY",
        f"{summary} {years} years of experience.",
        "",
        "TECHNICAL SKILLS" if tier != "irrelevant" else "SKILLS",
        ", ".join(skills),
        "",
        "EDUCATION",
        rng.choice(degrees),
        f"{rng.choice(COLLEGES)}, {grad}",
        f"CGPA: {rng.uniform(6.5, 9.6):.1f}/10",
        "",
        "EXPERIENCE",
        *exp_lines,
    ]
    if proj_lines:
        parts += ["PROJECTS", *proj_lines]
    return "\n".join(parts).strip() + "\n"


# ─── Image rendering (for OCR test cases) ─────────────────────────────────────

def _font(size: int):
    from PIL import ImageFont
    for path in ("C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/System/Library/Fonts/Supplemental/Arial.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def _render(text: str, degradation: str, rng: random.Random):
    from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

    font = _font(30)
    lines = text.splitlines()
    width, line_h = 1700, 42
    img = Image.new("L", (width, 120 + line_h * len(lines)), 255)
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        draw.text((80, 60 + i * line_h), line, fill=0, font=font)

    if degradation == "skew":
        img = img.rotate(rng.choice([-2.5, 2.0]), expand=True, fillcolor=255)
    elif degradation == "noise":
        px = img.load()
        for _ in range(img.width * img.height // 60):
            x, y = rng.randrange(img.width), rng.randrange(img.height)
            px[x, y] = rng.choice([0, 110, 200])
    elif degradation == "low_contrast":
        img = ImageEnhance.Contrast(img).enhance(0.35)
    elif degradation == "blur":
        img = img.filter(ImageFilter.GaussianBlur(1.2))
    elif degradation == "small":
        img = img.resize((img.width // 2, img.height // 2))
    return img


def generate(out_dir: Path, count: int = 100, seed: int = 42) -> dict:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("resume_*"):
        old.unlink()

    tier_names = list(TIERS)
    degradations = ["clean", "skew", "noise", "low_contrast", "blur", "small"]
    used_names: set[str] = set()
    entries = []
    for i in range(count):
        tier = tier_names[i % 4]
        while True:
            name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
            if name not in used_names:
                used_names.add(name)
                break
        skills = _pick_skills(rng, tier)
        text = _resume_text(rng, name, tier, skills)

        # Every 10th file is an image, every 10th (offset 5) a scanned PDF.
        if i % 10 == 3:
            fmt, ext = "image", rng.choice([".png", ".jpg"])
        elif i % 10 == 8:
            fmt, ext = "scanned_pdf", ".pdf"
        else:
            fmt, ext = "text", ".txt"
        degradation = degradations[(i // 10) % len(degradations)] if fmt != "text" else "none"

        stem = f"resume_{i + 1:03d}_{name.lower().replace(' ', '_')}"
        path = out_dir / f"{stem}{ext}"
        if fmt == "text":
            path.write_text(text, encoding="utf-8")
        else:
            img = _render(text, degradation, rng)
            if ext == ".pdf":
                img.convert("RGB").save(path, "PDF", resolution=200)
            elif ext == ".jpg":
                img.convert("RGB").save(path, "JPEG", quality=70)
            else:
                img.save(path)

        # A skill also counts when a more specific one implies it
        # (the matcher treats "PostgreSQL" as covering "SQL", by design).
        implied = {imp for sk, imp in IMPLIES.items() if sk in skills}
        planted_req = [s for s in REQUIRED if s in skills or s in implied]
        planted_pref = [s for s in PREFERRED if s in skills]
        entries.append({
            "filename": path.name,
            "name": name,
            "tier": tier,
            "relevance": TIERS[tier],
            "format": fmt,
            "degradation": degradation,
            "skills": skills,
            "expected_matched_required": planted_req,
            "expected_missing_required": [s for s in REQUIRED if s not in planted_req],
            "expected_matched_preferred": planted_pref,
            "source_text": text,
        })

    manifest = {
        "job_title": JOB_TITLE,
        "job_description": JOB_DESCRIPTION,
        "expected_required_skills": REQUIRED,
        "expected_preferred_skills": PREFERRED,
        "seed": seed,
        "resumes": entries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(Path(__file__).parent / "test_data"))
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    m = generate(Path(args.out), args.count, args.seed)
    fmts = {}
    for r in m["resumes"]:
        fmts[r["format"]] = fmts.get(r["format"], 0) + 1
    print(f"Generated {len(m['resumes'])} resumes in {args.out}: {fmts}")
