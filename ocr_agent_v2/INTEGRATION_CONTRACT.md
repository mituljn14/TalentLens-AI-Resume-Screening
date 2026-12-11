# OCR Agent Integration Contract (Handoff to Asmi Zilpilwar)

**Module Owner:** Vishwesh Babu T J  
**Module Name:** OCR Agent Only (`ocr_agent`)  
**Scope Boundary:** Strictly extracts clean raw text from scanned or image-based resumes. Does **not** parse candidate fields (name, skills, education, experience). Downstream structuring/parsing must be handled before or inside the Resume Screening and Interview Question modules.

---

## 1. Quick Integration Usage

```python
from ocr_agent import OCRAgent

ocr = OCRAgent()  # Auto-detects Tesseract on Windows, macOS, and Linux

# 1) Single file from disk (PDF or Image)
result = ocr.extract_from_file("uploads/candidate_01.pdf")
if result["status"] == "success":
    raw_resume_text = result["raw_text"]
    confidence = result["average_confidence"]
else:
    print("OCR error:", result["error"])

# 2) In-memory uploaded file (e.g., Streamlit / FastAPI / Flask)
result = ocr.extract_from_bytes(uploaded_file.read(), file_name=uploaded_file.name)

# 3) Batch evaluation (e.g., testing 100 resumes in a directory)
batch_report = ocr.extract_batch("dataset/scanned_resumes/")
```

---

## 2. Supported Input Formats

- **Scanned PDFs:** `.pdf` (multi-page supported, rendered at 300 DPI via PyMuPDF)
- **Image Files:** `.png`, `.jpg`, `.jpeg`, `.tiff`, `.tif` (multi-frame supported), `.bmp`, `.webp`
- **Input Modes:** Disk file path (`str` / `Path`), raw bytes (`extract_from_bytes`), or directory/list (`extract_batch`)

---

## 3. Standard JSON Output Schema

```json
{
  "status": "success",
  "file_name": "candidate_01.pdf",
  "page_count": 2,
  "average_confidence": 91.4,
  "word_count": 412,
  "raw_text": "ARJUN KUMAR\nSoftware Developer...",
  "pages": [
    {
      "page_number": 1,
      "raw_text": "ARJUN KUMAR\n...",
      "confidence": 92.1,
      "word_count": 230,
      "strategy_used": "standard",
      "skew_angle_deg": -2.5,
      "upscaled": true
    }
  ],
  "warnings": [],
  "error": null
}
```

### Error Handling Guarantee
- `extract_from_file()` and `extract_from_bytes()` **never crash the calling pipeline** on missing, corrupted, or unsupported files.
- Instead, they return `"status": "error"`, `"raw_text": ""`, and a descriptive `"error"` message so Asmi's 100-resume batch tests continue uninterrupted.

---

## 4. Quality & Warning Thresholds

- If a page's OCR confidence falls below `70.0%` or produces fewer than 25 words on the `standard` pass, the agent automatically retries using `faded_or_shadowed` (illumination normalization + adaptive Gaussian threshold) and `blurry_photo` (median denoise + unsharp mask + Otsu threshold), keeping whichever result scores highest.
- If the best available confidence is still below `60.0%`, a human-readable message is appended to `warnings` so the evaluation team can inspect low-quality scans.
