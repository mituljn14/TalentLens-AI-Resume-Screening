"""
Integration Example for Asmi Zilpilwar (Integration, Testing & Evaluation Module)

Demonstrates how to plug Vishwesh's OCR Agent into the AI Resume Screener workflow:
  1. Single scanned/image resume from disk
  2. Uploaded resume bytes (Streamlit / FastAPI / Flask upload stream)
  3. Batch folder processing for ~100 resumes with OCR quality metrics

Note: This module outputs clean RAW TEXT only (no candidate field parsing).
"""

from __future__ import annotations

from pathlib import Path
from ocr_agent import OCRAgent


def demo_single_file(file_path: str) -> None:
    ocr = OCRAgent()
    result = ocr.extract_from_file(file_path)

    if result["status"] == "success":
        print(
            f"[OK] {result['file_name']} | Pages: {result['page_count']} | "
            f"Words: {result['word_count']} | Confidence: {result['average_confidence']}%"
        )
        raw_text_for_pipeline = result["raw_text"]
        print("Preview:", raw_text_for_pipeline[:200].replace("\n", " "))
    else:
        print(f"[ERROR] {result['file_name']}: {result['error']}")


def demo_uploaded_bytes(file_path: str) -> None:
    ocr = OCRAgent()
    p = Path(file_path)
    raw_bytes = p.read_bytes()

    result = ocr.extract_from_bytes(raw_bytes, file_name=p.name)
    print(
        f"[BYTES] {result['file_name']} -> status={result['status']}, "
        f"confidence={result['average_confidence']}%"
    )


def demo_batch_folder(folder_path: str) -> None:
    ocr = OCRAgent()
    batch_report = ocr.extract_batch(folder_path)
    print(
        f"[BATCH] Total={batch_report['total_files']} | "
        f"Succeeded={batch_report['succeeded']} | "
        f"Failed={batch_report['failed']} | "
        f"Avg Confidence={batch_report['average_confidence']}%"
    )


if __name__ == "__main__":
    sample_file = Path(__file__).parent / "samples" / "sample_clean_resume.png"
    sample_folder = Path(__file__).parent / "samples"

    print("=== 1. Single File Integration ===")
    demo_single_file(str(sample_file))

    print("\n=== 2. In-Memory Bytes Integration ===")
    demo_uploaded_bytes(str(sample_file))

    print("\n=== 3. Batch Folder Integration ===")
    demo_batch_folder(str(sample_folder))
