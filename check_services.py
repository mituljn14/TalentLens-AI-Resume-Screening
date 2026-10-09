"""Quick system connectivity test."""
import urllib.request
import urllib.error
import json
import sys

# Force UTF-8 output on Windows
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

SERVICES = [
    ("FastAPI",   "http://localhost:8000/api/health"),
    ("Streamlit", "http://localhost:8501"),
    ("LangFlow",  "http://localhost:7860/api/v1/flows/"),
]

print("=" * 55)
print("  AI Resume Screening -- System Status")
print("=" * 55)

for name, url in SERVICES:
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            print(f"  [OK]  {name:10s}: HTTP {r.status} -- RUNNING")
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            print(f"  [!!]  {name:10s}: HTTP {e.code} -- Auth required (running)")
        else:
            print(f"  [XX]  {name:10s}: HTTP {e.code}")
    except Exception as e:
        print(f"  [XX]  {name:10s}: {type(e).__name__} -- NOT RUNNING")

# Upload flow
print()
print("Uploading resume_screening_flow to LangFlow ...")
try:
    req = urllib.request.Request(
        "http://localhost:8000/api/langflow/upload-flow",
        method="POST", data=b"", headers={"Content-Length": "0"},
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        data = json.loads(r.read())
        print(f"  [OK]  Flow upload: {data.get('status')} -- {list(data.keys())}")
except urllib.error.HTTPError as e:
    body = e.read().decode(errors="replace")
    print(f"  [!!]  Upload HTTP {e.code}: {body[:400]}")
except Exception as e:
    print(f"  [XX]  Upload error: {e}")

# Final health
print()
print("FastAPI /api/health:")
try:
    with urllib.request.urlopen("http://localhost:8000/api/health", timeout=5) as r:
        h = json.loads(r.read())
        for k, v in h.get("services", {}).items():
            tag = "[OK]" if v == "ok" else "[!!]"
            print(f"  {tag}  {k}: {v}")
        if h.get("langflow_flow_found"):
            print(f"  [OK]  flow 'resume_screening_flow': FOUND")
        elif "langflow_flow_found" in h:
            print(f"  [!!]  flow 'resume_screening_flow': NOT YET LOADED")
        print(f"\n  Available flows: {h.get('available_flows', [])}")
except Exception as e:
    print(f"  [XX]  {e}")

print()
print("=" * 55)
print("  Open in your browser NOW:")
print("  Streamlit UI : http://localhost:8501")
print("  FastAPI docs : http://localhost:8000/docs")
print("  LangFlow UI  : http://localhost:7860")
print("=" * 55)
