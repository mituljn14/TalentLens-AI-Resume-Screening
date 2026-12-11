"""
Automated Unit & Integration-Contract Test Suite for Vishwesh's OCR Agent.
Runs cleanly using Python's built-in unittest framework (no extra test runner needed).

Run:
    python -m unittest test_ocr_agent.py -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ocr_agent import OCRAgent
from ocr_agent.cleaner import clean_raw_ocr_text
from ocr_agent.loader import load_resume_pages, load_resume_pages_from_bytes
from ocr_agent.preprocessor import (
    deskew_image,
    estimate_skew_angle,
    preprocess_page,
    upscale_if_needed,
)


def _create_synthetic_resume_image(
    width: int = 1200,
    height: int = 1600,
    skew_deg: float = 0.0,
    add_noise: bool = False,
    add_shadow: bool = False,
) -> np.ndarray:
    """Create a realistic synthetic scanned resume image for deterministic testing."""
    pil_img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(pil_img)

    lines = [
        "ARJUN KUMAR",
        "Software Developer | Chennai, India | arjun.kumar@email.com",
        "---------------------------------------------------------------------",
        "PROFESSIONAL SUMMARY",
        "Electronics and software engineer experienced in Python, Machine Learning,",
        "and backend APIs. Skilled in building clean modular pipelines.",
        "",
        "TECHNICAL SKILLS",
        "- Languages: Python, SQL, C++",
        "- Frameworks: PyTorch, OpenCV, Scikit-Learn, FastAPI",
        "- Tools: Git, Linux, Docker, Tesseract OCR",
        "",
        "EDUCATION",
        "B.E. in Electronics and Communication Engineering (2019 - 2023)",
        "",
        "PROJECTS",
        "1. Automated Document Scanner - Built preprocessing & OCR workflow.",
        "2. Customer Support NLP Bot - Implemented intent classification model.",
    ]

    y = 80
    for idx, line in enumerate(lines):
        draw.text((80, y), line, fill=(20, 20, 20))
        if line.strip() and not line.startswith("---"):
            draw.text((81, y), line, fill=(20, 20, 20))
            draw.rectangle(
                [80, y + 16, min(width - 100, 80 + len(line) * 11), y + 24],
                fill=(35, 35, 35),
            )
        y += 62 if idx in (0, 2) else 52

    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    if skew_deg != 0.0:
        center = (width / 2.0, height / 2.0)
        rot_mat = cv2.getRotationMatrix2D(center, skew_deg, 1.0)
        img_bgr = cv2.warpAffine(
            img_bgr, rot_mat, (width, height), borderValue=(255, 255, 255)
        )

    if add_shadow:
        gradient = np.linspace(0.55, 1.0, width, dtype=np.float32)
        shadow_mask = np.tile(gradient, (height, 1))[:, :, np.newaxis]
        img_bgr = np.clip(img_bgr.astype(np.float32) * shadow_mask, 0, 255).astype(np.uint8)

    if add_noise:
        rng = np.random.default_rng(42)
        noise = rng.normal(0, 18, img_bgr.shape).astype(np.int16)
        img_bgr = np.clip(img_bgr.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return img_bgr


class TestPreprocessor(unittest.TestCase):
    def test_upscale_small_image(self):
        small = np.full((600, 800, 3), 255, dtype=np.uint8)
        resized, upscaled = upscale_if_needed(small, min_width=1600)
        self.assertTrue(upscaled)
        self.assertEqual(resized.shape[1], 1600)
        self.assertEqual(resized.shape[0], 1200)

    def test_deskew_corrects_tilted_page(self):
        tilted = _create_synthetic_resume_image(skew_deg=5.0)
        gray = cv2.cvtColor(tilted, cv2.COLOR_BGR2GRAY)
        detected = estimate_skew_angle(gray, max_angle=12.0)
        self.assertAlmostEqual(detected, -5.0, delta=1.5)

        corrected, applied = deskew_image(gray, max_angle=12.0)
        self.assertEqual(corrected.shape, gray.shape)
        self.assertAlmostEqual(applied, -5.0, delta=1.5)
        residual = estimate_skew_angle(corrected, max_angle=12.0)
        self.assertLessEqual(abs(residual), 1.0)

    def test_deskew_robust_under_shadow_and_noise(self):
        tilted_shadowed = _create_synthetic_resume_image(
            skew_deg=-3.0, add_shadow=True, add_noise=True
        )
        gray = cv2.cvtColor(tilted_shadowed, cv2.COLOR_BGR2GRAY)
        detected = estimate_skew_angle(gray, max_angle=12.0)
        self.assertAlmostEqual(detected, 3.0, delta=1.5)

    def test_all_preprocessing_strategies_run(self):
        noisy_shadow = _create_synthetic_resume_image(
            width=900, height=1200, skew_deg=-3.0, add_noise=True, add_shadow=True
        )
        for strategy in ("standard", "faded_or_shadowed", "blurry_photo"):
            out = preprocess_page(noisy_shadow, strategy=strategy, deskew=True)
            self.assertEqual(out.strategy, strategy)
            self.assertTrue(out.upscaled)
            self.assertEqual(out.image.ndim, 2)


class TestRawTextCleaner(unittest.TestCase):
    def test_cleans_artifacts_and_preserves_raw_text_only(self):
        messy = (
            "JOHN DOE\r\n"
            "Software   Engi-\nneering   Intern\x0c"
            "\u2022 Python   and   Machine Learning\n"
            "||||||\n\n\n\n"
            "B.E.   ECE   (2023)\n"
        )
        cleaned = clean_raw_ocr_text(messy)
        self.assertIn("JOHN DOE", cleaned)
        self.assertIn("Engineering Intern", cleaned)
        self.assertIn("- Python and Machine Learning", cleaned)
        self.assertNotIn("||||||", cleaned)
        self.assertNotIn("\n\n\n", cleaned)
        self.assertIsInstance(cleaned, str)


class TestLoader(unittest.TestCase):
    def test_load_png_from_disk_and_bytes(self):
        img = _create_synthetic_resume_image(width=800, height=1000)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "resume_01.png"
            cv2.imwrite(str(p), img)

            pages_disk = load_resume_pages(p)
            self.assertEqual(len(pages_disk), 1)
            self.assertEqual(pages_disk[0].shape, (1000, 800, 3))

            pages_bytes = load_resume_pages_from_bytes(p.read_bytes(), file_name="resume_01.png")
            self.assertEqual(len(pages_bytes), 1)

    def test_rejects_unsupported_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "resume.docx"
            p.write_text("dummy", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_resume_pages(p)


class TestOCRAgentPipeline(unittest.TestCase):
    def test_fallback_picks_higher_confidence_strategy(self):
        img = _create_synthetic_resume_image(width=900, height=1200, add_shadow=True)
        agent = OCRAgent(min_confidence_for_fallback=75.0)

        mock_outputs = [
            ("garbled txt", 42.0, 2),
            ("ARJUN KUMAR\nPython Machine Learning OpenCV FastAPI " * 8, 91.5, 50),
            ("ARJUN KUMAR\nPython Machine Learning", 78.0, 6),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "shadowed_resume.png"
            cv2.imwrite(str(p), img)

            with patch.object(agent, "_run_tesseract_single", side_effect=mock_outputs):
                payload = agent.extract_from_file(p)

        self.assertEqual(payload["status"], "success")
        self.assertEqual(payload["page_count"], 1)
        self.assertEqual(payload["average_confidence"], 91.5)
        self.assertEqual(payload["pages"][0]["strategy_used"], "faded_or_shadowed")
        self.assertIn("ARJUN KUMAR", payload["raw_text"])

        # Verify JSON serializability & strict non-parsing schema (no candidate fields)
        serialized = json.dumps(payload)
        parsed = json.loads(serialized)
        for forbidden_field in ("candidate_name", "skills", "education", "experience"):
            self.assertNotIn(forbidden_field, parsed)

    def test_batch_processing_handles_mixed_valid_and_invalid_files(self):
        img = _create_synthetic_resume_image(width=800, height=1000)
        agent = OCRAgent()

        with tempfile.TemporaryDirectory() as tmp:
            valid_img = Path(tmp) / "candidate_01.png"
            corrupt_img = Path(tmp) / "candidate_02.png"
            cv2.imwrite(str(valid_img), img)
            corrupt_img.write_bytes(b"not-a-valid-png")

            with patch.object(
                agent,
                "_run_tesseract_single",
                return_value=("CANDIDATE ONE RESUME RAW TEXT " * 6, 89.0, 30),
            ):
                report = agent.extract_batch(tmp)

        self.assertEqual(report["total_files"], 2)
        self.assertEqual(report["succeeded"], 1)
        self.assertEqual(report["failed"], 1)
        self.assertEqual(report["average_confidence"], 89.0)


if __name__ == "__main__":
    unittest.main()
