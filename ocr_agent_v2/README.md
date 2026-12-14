# AI Resume Screener — OCR Agent Module

**Author:** Vishwesh Babu T J  
**Assigned Module:** OCR Agent Only  

## Overview
This self-contained Python package implements the **OCR Agent** for the AI Resume Screener team project. It accepts scanned PDFs or image-based resume files, applies adaptive OpenCV preprocessing to handle unclear scans, uneven lighting, low resolution, and skewed pages, extracts readable raw text via Tesseract OCR, and returns clean raw text ready for downstream pipeline integration.

> **Scope Note:** Per project work distribution, this module performs **OCR text extraction only**. It intentionally does not parse resumes into structured fields such as name, skills, education, or experience.

## Package Structure
```text
vishwesh_ocr_agent_project/
├── ocr_agent/
│   ├── __init__.py          # Public API exports
│   ├── agent.py             # Core OCRAgent class, Tesseract runner, multi-pass fallback
│   ├── loader.py            # PDF (300 DPI) & image/bytes loader with format validation
│   ├── preprocessor.py      # Upscaling, grayscale, deskewing, shadow removal, CLAHE, thresholding
│   └── cleaner.py           # Raw text formatting cleanup (non-parsing)
├── samples/                 # Ready-to-test synthetic scanned resume images
│   ├── sample_clean_resume.png
│   ├── sample_skewed_resume.png
│   └── sample_shadowed_noisy_resume.png
├── run_ocr.py               # Single-file & batch CLI runner
├── demo_integration_for_asmi.py # Plug-and-play integration snippet for Asmi
├── test_ocr_agent.py        # Automated unittest suite
├── requirements.txt         # Python dependencies
├── INTEGRATION_CONTRACT.md  # Handoff interface for Asmi Zilpilwar
└── README.md
```

## Quick Run
1. Ensure the Tesseract OCR engine is installed on your machine (Windows UB Mannheim installer, `brew install tesseract` on macOS, or `sudo apt install tesseract-ocr` on Ubuntu).
2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run automated verification tests:
   ```bash
   python -m unittest test_ocr_agent.py -v
   ```
4. Extract text from a sample resume or folder:
   ```bash
   python run_ocr.py samples/sample_skewed_resume.png
   python run_ocr.py samples/ --output-dir ocr_outputs/
   ```
