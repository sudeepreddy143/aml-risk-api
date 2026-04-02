import subprocess
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session", autouse=True)
def ensure_model():
    model_path = PROJECT / "models" / "model.pkl"
    if not model_path.is_file():
        subprocess.run(
            [sys.executable, str(PROJECT / "app" / "train.py")],
            cwd=str(PROJECT),
            check=True,
        )
