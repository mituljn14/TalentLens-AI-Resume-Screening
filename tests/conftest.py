"""
Pytest configuration and shared fixtures.
"""
import sys
import os
from pathlib import Path

# Ensure all component paths are available during tests
BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR / "langflow" / "components"))
sys.path.insert(0, str(BASE_DIR / "database"))
sys.path.insert(0, str(BASE_DIR / "backend"))

# Use a test-specific SQLite DB to avoid touching production data
os.environ.setdefault("DATABASE_URL", "sqlite:///./database/test_screening.db")
