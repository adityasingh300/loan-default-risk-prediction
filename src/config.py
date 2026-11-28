from pathlib import Path
import json
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports"
MET = REPORT / "metrics"
FIG = REPORT / "figures"
MODEL = ROOT / "models"
DATA = ROOT / "data"
DB = DATA / "database" / "lending_club.db"
CLEAN = DATA / "processed" / "loans.parquet"
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def prepare():
    for folder in (MET, FIG, MODEL, DB.parent, CLEAN.parent, ROOT / "screenshots"):
        folder.mkdir(parents=True, exist_ok=True)


def dump(path, obj):
    def convert(x):
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x).__name__)

    path.write_text(
        json.dumps(obj, indent=2, default=convert, allow_nan=False), encoding="utf-8"
    )


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))
