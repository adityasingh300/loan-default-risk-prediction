"""Build the local LendingClub research project from its two source files."""

import argparse
from contextlib import contextmanager
from importlib.metadata import version
import logging
import os
import platform
from src.config import ROOT, REPORT, prepare


@contextmanager
def single_writer():
    # OS locks release automatically when a terminated process closes its file.
    stream = (ROOT / ".pipeline.lock").open("a+b")
    try:
        if os.name == "nt":
            import msvcrt

            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        stream.close()
        raise RuntimeError(
            "Another project build is active. Wait for it to finish."
        ) from exc
    try:
        yield
    finally:
        stream.close()


def run(args):
    from src.database import import_data
    from src.analysis import analyze
    from src.train import train
    from src.figures import figures
    from src.reporting import write_reports
    from src.presentation import deck
    from src.notebooks import notebooks

    prepare()
    with single_writer():
        marker = ROOT / ".build-incomplete"
        marker.write_text(
            "A complete successful build clears this file. Rerun main.py after an interrupted build.",
            encoding="utf-8",
        )
        logging.info("Scanning source files and building the %s cohort", args.mode)
        d, info = import_data(args.mode, args.accepted, args.rejected)
        logging.info("Analyzing %s mature resolved loans", f"{len(d):,}")
        tables = analyze(d, info)
        meta = train(d, info)
        logging.info("Rendering analytical figures, reports and PowerPoint")
        figures(d, tables, meta)
        write_reports(meta)
        deck(meta)
        logging.info("Executing seven notebooks")
        notebooks()
        packages = [
            "numpy",
            "pandas",
            "scipy",
            "statsmodels",
            "scikit-learn",
            "matplotlib",
            "seaborn",
            "streamlit",
            "plotly",
            "joblib",
            "pyarrow",
            "python-pptx",
            "pytest",
            "notebook",
            "nbclient",
            "nbformat",
            "ipykernel",
            "PyYAML",
            "threadpoolctl",
            "pillow",
        ]
        (REPORT / "runtime_versions.txt").write_text(
            "# Python "
            + platform.python_version()
            + "\n"
            + "\n".join(f"{p}=={version(p)}" for p in packages)
            + "\n",
            encoding="utf-8",
        )
        marker.unlink()
        logging.info(
            "Completed. %s test ROC-AUC %.3f. Open reports/final_report.html.",
            meta["model"],
            meta["test"]["roc_auc"],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["fast", "full"], default="fast")
    parser.add_argument("--accepted", help="Accepted CSV, CSV.GZ or ZIP")
    parser.add_argument("--rejected", help="Rejected CSV, CSV.GZ or ZIP")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        run(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Build failed: {exc}\n")


if __name__ == "__main__":
    main()
