"""Profile source populations and materialize one auditable analytical cohort."""

from contextlib import closing
from collections import Counter
import sqlite3
import os
import pandas as pd
from .config import ROOT, DB, CLEAN, MET, CFG, dump, prepare
from .data_loader import locate, schema, source
from .preprocessing import RAW, REQUIRED, FEATURES, clean


def exclusion(c):
    if c in FEATURES:
        return "Borrower input"
    if c in ("fico_range_low", "fico_range_high", "emp_length", "earliest_cr_line"):
        return "Used to derive a borrower input"
    if c == "issue_d":
        return "Split, maturity, and observable credit-age reference only"
    if c == "loan_status":
        return "Target only"
    if c in (
        "grade",
        "sub_grade",
        "term",
        "int_rate",
        "installment",
        "funded_amnt",
        "funded_amnt_inv",
        "verification_status",
        "initial_list_status",
    ):
        return (
            "Offer, pricing or verification field excluded from borrower-only scoring"
        )
    if c.startswith(
        (
            "last_",
            "out_prncp",
            "total_pymnt",
            "total_rec",
            "recover",
            "collection_recovery",
            "hardship",
            "settlement",
            "debt_settlement",
            "next_pymnt",
            "deferral",
            "payment_plan",
            "orig_projected",
            "pymnt_plan",
        )
    ):
        return "Servicing, updated credit, hardship or settlement field unavailable at scoring"
    if c in (
        "id",
        "member_id",
        "url",
        "zip_code",
        "addr_state",
        "title",
        "desc",
        "emp_title",
    ):
        return "Identifier, geography or free text excluded"
    return "Outside the minimal borrower input schema; unused"


def import_data(mode, accepted=None, rejected=None):
    prepare()
    path = locate("accepted", accepted or CFG["accepted_path"])
    rej = locate("rejected", rejected or CFG["rejected_path"])
    cols = schema(path, "accepted")
    if REQUIRED - set(cols):
        raise ValueError(
            f"Accepted file lacks required fields: {sorted(REQUIRED - set(cols))}"
        )
    rc = schema(rej, "rejected")
    if not {"Application Date", "Amount Requested"}.issubset(rc):
        raise ValueError("Rejected source lacks Application Date or Amount Requested")
    tmp = DB.with_name("lending_club.building.db")
    if tmp.exists():
        tmp.unlink()
    counts, rejected_years, raw_missing = Counter(), Counter(), Counter()
    selected = duplicates = invalid_id = total = rejected_rows = 0
    fraction = CFG["fast_fraction"] if mode == "fast" else 1
    if not 0 < fraction <= 1:
        raise ValueError("fast_fraction must be in (0, 1]")
    with closing(sqlite3.connect(tmp)) as con:
        con.execute("PRAGMA temp_store=FILE")
        with source(path, "accepted") as f:
            for part in pd.read_csv(
                f,
                usecols=[c for c in RAW if c in cols],
                dtype="string",
                chunksize=CFG["chunk_size"],
            ):
                total += len(part)
                ids = part.id.str.fullmatch(r"\d+", na=False)
                invalid_id += int((~ids).sum())
                part = part.loc[ids]
                counts.update(
                    part.loan_status.fillna("Missing").value_counts().to_dict()
                )
                if fraction < 1:
                    keys = pd.util.hash_pandas_object(
                        part.id.astype(str) + str(CFG["seed"]), index=False
                    )
                    part = part.loc[(keys % 1000000) < round(fraction * 1000000)]
                if part.empty:
                    continue
                selected += len(part)
                raw_missing.update(part.isna().sum().to_dict())
                clean(part).to_sql(
                    "loans", con, index=False, if_exists="append", chunksize=1000
                )
        duplicates = con.execute(
            "SELECT COUNT(*)-COUNT(DISTINCT id) FROM loans"
        ).fetchone()[0]
        if duplicates:
            con.execute(
                "DELETE FROM loans WHERE rowid NOT IN (SELECT MIN(rowid) FROM loans GROUP BY id)"
            )
        con.executescript((ROOT / "sql/create_tables.sql").read_text())
        with source(rej, "rejected") as f:
            for part in pd.read_csv(
                f,
                usecols=["Application Date"],
                dtype="string",
                chunksize=CFG["chunk_size"] * 4,
            ):
                rejected_rows += len(part)
                rejected_years.update(
                    part["Application Date"]
                    .str[:4]
                    .fillna("Unknown")
                    .value_counts()
                    .to_dict()
                )
        pd.DataFrame(counts.items(), columns=["loan_status", "loans"]).to_sql(
            "source_status", con, index=False
        )
        pd.DataFrame(rejected_years.items(), columns=["year", "applications"]).to_sql(
            "rejected_yearly", con, index=False
        )
        cutoff = str(
            pd.Period(CFG["observation_month"], freq="M") - CFG["max_term_months"]
        )
        query = (ROOT / "sql/data_extraction.sql").read_text()
        d = pd.read_sql_query(query, con, params={"maturity_cutoff": cutoff})
        if d.empty:
            raise ValueError("No resolved loans satisfy the maturity rule")
        d.loan_default = d.loan_default.astype(int)
        con.execute(
            "CREATE VIEW cohort AS "
            + query.replace(":maturity_cutoff", "'" + cutoff + "'").strip().rstrip(";")
        )
        quality = (
            pd.read_sql_query(
                "SELECT COUNT(*) AS retained, MIN(issue_d) AS earliest, MAX(issue_d) AS latest, SUM(loan_default IS NULL) AS other_status FROM loans",
                con,
            )
            .iloc[0]
            .to_dict()
        )
        missing = pd.read_sql_query(
            "SELECT "
            + ",".join(f'SUM("{c}" IS NULL) AS "{c}"' for c in RAW)
            + " FROM loans",
            con,
        ).iloc[0]
        pd.DataFrame(
            {
                "source_field": RAW,
                "sample_missing_before": [
                    raw_missing[c] if c in cols else selected for c in RAW
                ],
                "missing_after_cleaning": missing.values,
                "rows_before": selected,
                "rows_after": quality["retained"],
            }
        ).to_csv(MET / "missing_values.csv", index=False)
        con.commit()
    os.replace(tmp, DB)
    d.to_parquet(CLEAN, index=False)
    info = dict(
        mode=mode,
        accepted_file=path.name,
        rejected_file=rej.name,
        accepted_columns=len(cols),
        rejected_columns=rc,
        scanned_rows=total,
        valid_accepted_ids=total - invalid_id,
        invalid_id_rows=invalid_id,
        selected=selected,
        duplicate_ids_removed=duplicates,
        sample_fraction=fraction,
        cohort_rows=len(d),
        maturity_cutoff=cutoff,
        rejected_rows=rejected_rows,
        full_status_counts=dict(counts),
        excluded_after_sampling=int(quality["retained"]) - len(d),
        snapshot_reference=CFG["observation_month"],
        **quality,
    )
    dump(MET / "data_quality.json", info)
    pd.DataFrame(
        {
            "source_field": cols,
            "role_or_reason": [exclusion(c) for c in cols],
            "imported": [c in RAW for c in cols],
        }
    ).to_csv(MET / "feature_audit.csv", index=False)
    return d, info
