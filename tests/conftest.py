from pathlib import Path
import sys
import pytest
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CLEAN
from src.risk_scoring import load_bundle


@pytest.fixture(scope="session")
def bundle():
    return load_bundle()


@pytest.fixture
def applicant(bundle):
    return pd.DataFrame([bundle[1]["reference"]])


@pytest.fixture(scope="session")
def cohort():
    return pd.read_parquet(CLEAN)
