"""Stream one explicitly identified source or one archive member at a time."""

from contextlib import contextmanager
import gzip
from pathlib import Path
import zipfile
import pandas as pd
from .config import ROOT


def locate(kind, supplied=None):
    if supplied:
        path = Path(supplied).expanduser()
        path = path if path.is_absolute() else ROOT / path
        if path.is_file():
            return path
        raise FileNotFoundError(f"Missing {kind} data at {path}")
    # Prune the development environment and generated files before descending.
    import os

    for parent in (ROOT / "data" / "raw", ROOT):
        if not parent.exists():
            continue
        for folder, directories, names in os.walk(parent):
            directories[:] = sorted(
                d
                for d in directories
                if not d.startswith(".")
                and d
                not in {
                    "__pycache__",
                    "models",
                    "reports",
                    "notebooks",
                    "dashboard",
                    "tests",
                    "src",
                    "database",
                    "processed",
                }
            )
            for name in sorted(names):
                lower = name.lower()
                if not lower.endswith((".csv", ".csv.gz", ".zip")):
                    continue
                path = Path(folder) / name
                if lower.endswith(".zip"):
                    if members(path, kind):
                        return path
                elif lower.startswith(kind):
                    return path
    raise FileNotFoundError(
        f"Place the {kind} CSV, CSV.GZ or ZIP in data/raw, or pass --{kind} PATH."
    )


def members(path, kind):
    with zipfile.ZipFile(path) as z:
        return [
            s
            for s in z.namelist()
            if Path(s).name.lower().startswith(kind)
            and s.lower().endswith((".csv", ".csv.gz"))
        ]


@contextmanager
def source(path, kind):
    if path.suffix.lower() == ".zip":
        matches = members(path, kind)
        if len(matches) != 1:
            raise ValueError(f"Expected one {kind} CSV in {path}, found {len(matches)}")
        with zipfile.ZipFile(path) as z, z.open(matches[0]) as stream:
            if matches[0].lower().endswith(".gz"):
                with gzip.GzipFile(fileobj=stream) as inner:
                    yield inner
            else:
                yield stream
    else:
        opener = gzip.open if path.suffix.lower() == ".gz" else open
        with opener(path, "rb") as stream:
            yield stream


def schema(path, kind):
    with source(path, kind) as stream:
        return pd.read_csv(stream, nrows=0).columns.tolist()
