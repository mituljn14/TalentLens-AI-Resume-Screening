"""
Command-line runner for the OCR Agent module.
Supports both single-file extraction and batch folder processing.

Examples:
    python run_ocr.py samples/sample_clean_resume.png
    python run_ocr.py samples/ --output-dir outputs/
    python run_ocr.py scanned_resume.pdf --tesseract-cmd "C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ocr_agent import OCRAgent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Vishwesh's OCR Agent on a single resume file or a folder of resumes."
    )
    parser.add_argument(
        "input_path",
        help="Path to a scanned PDF/image resume OR a directory containing resume files.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional directory where extracted .txt files and summary JSON will be saved.",
    )
    parser.add_argument(
        "--tesseract-cmd",
        default=None,
        help="Optional full path to tesseract executable if not in system PATH.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="DPI used when rendering scanned PDF pages (default: 300).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    target = Path(args.input_path)
    if not target.exists():
        print(f"Error: Path not found -> {target}", file=sys.stderr)
        return 1

    agent = OCRAgent(tesseract_cmd=args.tesseract_cmd, dpi=args.dpi)
    out_dir = Path(args.output_dir) if args.output_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    if target.is_dir():
        report = agent.extract_batch(target)
        print(
            f"Batch Complete | Total: {report['total_files']} | "
            f"Succeeded: {report['succeeded']} | Failed: {report['failed']} | "
            f"Avg Confidence: {report['average_confidence']}%"
        )
        for item in report["results"]:
            status_tag = "OK" if item["status"] == "success" else "ERR"
            print(
                f"  [{status_tag}] {item['file_name']} | pages={item['page_count']} | "
                f"words={item['word_count']} | conf={item['average_confidence']}%"
            )
            if out_dir and item["status"] == "success":
                txt_path = out_dir / f"{Path(item['file_name']).stem}_extracted.txt"
                txt_path.write_text(item["raw_text"], encoding="utf-8")

        if out_dir:
            report_path = out_dir / "ocr_batch_report.json"
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"Saved batch report and extracted text files to: {out_dir}")
        return 0 if report["failed"] == 0 else 2

    result = agent.extract_from_file(target)
    if result["status"] != "success":
        print(f"OCR Failed for {result['file_name']}: {result['error']}", file=sys.stderr)
        return 1

    print(f"File: {result['file_name']}")
    print(f"Pages: {result['page_count']} | Words: {result['word_count']} | Confidence: {result['average_confidence']}%")
    if result["warnings"]:
        for w in result["warnings"]:
            print(f"Warning: {w}")
    print("-" * 60)
    print(result["raw_text"])

    if out_dir:
        txt_path = out_dir / f"{target.stem}_extracted.txt"
        json_path = out_dir / f"{target.stem}_ocr_result.json"
        txt_path.write_text(result["raw_text"], encoding="utf-8")
        json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print("-" * 60)
        print(f"Saved text to: {txt_path}")
        print(f"Saved JSON to: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
