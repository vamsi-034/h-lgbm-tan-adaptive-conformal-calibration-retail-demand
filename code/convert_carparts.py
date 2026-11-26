#!/usr/bin/env python3
"""Parse the Monash Car Parts .tsf archive into long format (series_id, date, sales)
and test candidate filtering rules against data/carparts.csv without modifying it.
"""
import argparse
import io
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_tsf_lines(lines: list[str]) -> tuple[list[str], pd.DataFrame]:
    """Parse @header metadata and @data series rows from a Monash .tsf file."""
    header = []
    data_start = None
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.lower() == "@data":
            data_start = idx + 1
            break
        if stripped.startswith("#") or stripped.startswith("@"):
            header.append(stripped)

    if data_start is None:
        raise ValueError("Invalid .tsf file: missing @data marker.")

    rows = []
    for line in lines[data_start:]:
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split(":")
        if len(parts) < 3:
            continue
        series_name = parts[0].strip()
        start_str = parts[1].strip().replace(" 00-00-00", "")
        vals_str = ":".join(parts[2:])
        vals = [np.nan if v.strip() == "?" else float(v.strip()) for v in vals_str.split(",")]
        dates = pd.date_range(start=pd.to_datetime(start_str), periods=len(vals), freq="MS")
        for d, v in zip(dates, vals):
            rows.append((series_name, d, int(v) if not np.isnan(v) and v == int(v) else v))

    df = pd.DataFrame(rows, columns=["series_id", "date", "sales"])
    return header, df


def load_tsf_from_path(source_path: Path) -> tuple[list[str], pd.DataFrame]:
    if source_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(source_path) as zf:
            tsf_members = [n for n in zf.namelist() if n.endswith(".tsf")]
            if not tsf_members:
                raise FileNotFoundError(f"No .tsf entry inside {source_path}")
            raw_text = zf.read(tsf_members[0]).decode("utf-8", errors="replace")
    else:
        raw_text = source_path.read_text(encoding="utf-8", errors="replace")
    return parse_tsf_lines(raw_text.splitlines())


def find_default_source() -> Path:
    candidates = [
        REPO_ROOT / "code" / "car_parts_data" / "car_parts_dataset_without_missing_values.tsf",
        Path(r"C:\Users\asus\Downloads\car_parts_dataset_without_missing_values.zip"),
        REPO_ROOT / "code" / "car_parts_dataset_without_missing_values.zip",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Could not locate car_parts_dataset_without_missing_values (.tsf or .zip). Pass --source."
    )


def verify_against_carparts(tsf_df: pd.DataFrame, target_csv: Path) -> dict:
    """Compare value vectors and test candidate filtering rules against target_csv."""
    cp = pd.read_csv(target_csv)
    cp["date"] = pd.to_datetime(cp["date"])
    cp = cp.sort_values(["series_id", "date"])

    tsf_sorted = tsf_df.sort_values(["series_id", "date"])
    tsf_vecs = {sid: tuple(g["sales"].astype(float).tolist()) for sid, g in tsf_sorted.groupby("series_id", sort=False)}
    cp_vecs = {sid: tuple(g["sales"].astype(float).tolist()) for sid, g in cp.groupby("series_id", sort=False)}

    tsf_counter = Counter(tsf_vecs.values())
    cp_counter = Counter(cp_vecs.values())

    exact_matches = sum(v in tsf_counter for v in cp_vecs.values())
    tsf_sorted_vecs = set(tuple(sorted(v)) for v in tsf_vecs.values())
    multiset_matches = sum(tuple(sorted(v)) in tsf_sorted_vecs for v in cp_vecs.values())

    arr_tsf = {sid: np.asarray(v, dtype=float) for sid, v in tsf_vecs.items()}
    candidate_rules = {
        "all_series": lambda a: True,
        "zero_frac > 0.50": lambda a: np.mean(a == 0) > 0.50,
        "zero_frac > 0.50 & sum > 0": lambda a: np.mean(a == 0) > 0.50 and np.sum(a) > 0,
        "non_zero_months >= 3": lambda a: np.sum(a > 0) >= 3,
        "non_zero_months >= 5 & zero_frac > 0.50": lambda a: np.sum(a > 0) >= 5 and np.mean(a == 0) > 0.50,
        "non_zero_months >= 10 & zero_frac > 0.50": lambda a: np.sum(a > 0) >= 10 and np.mean(a == 0) > 0.50,
        "total_sales >= 10 & zero_frac > 0.50": lambda a: np.sum(a) >= 10 and np.mean(a == 0) > 0.50,
        "total_sales >= 20 & zero_frac > 0.50": lambda a: np.sum(a) >= 20 and np.mean(a == 0) > 0.50,
    }
    rule_results = {}
    for name, pred in candidate_rules.items():
        matched_vecs = [tuple(arr_tsf[sid].tolist()) for sid, a in arr_tsf.items() if pred(a)]
        rule_results[name] = {
            "count": len(matched_vecs),
            "matches_1046_count": len(matched_vecs) == len(cp_vecs),
            "exact_vector_set_match": Counter(matched_vecs) == cp_counter,
        }

    return {
        "tsf_n_series": len(tsf_vecs),
        "tsf_n_months": tsf_df.groupby("series_id").size().unique().tolist(),
        "tsf_value_min": float(tsf_df["sales"].min()),
        "tsf_value_max": float(tsf_df["sales"].max()),
        "tsf_value_mean": float(tsf_df["sales"].mean()),
        "tsf_zero_frac": float((tsf_df["sales"] == 0).mean()),
        "cp_n_series": len(cp_vecs),
        "cp_n_months": cp.groupby("series_id").size().unique().tolist(),
        "cp_value_min": float(cp["sales"].min()),
        "cp_value_max": float(cp["sales"].max()),
        "cp_value_mean": float(cp["sales"].mean()),
        "cp_zero_frac": float((cp["sales"] == 0).mean()),
        "exact_vector_matches_in_tsf": exact_matches,
        "sorted_multiset_matches_in_tsf": multiset_matches,
        "rule_results": rule_results,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=None, help="Path to .tsf or .zip file")
    ap.add_argument("--out-csv", type=Path, default=None, help="Optional path to save parsed long-format CSV (must NOT be data/carparts.csv)")
    ap.add_argument("--verify-against", type=Path, default=REPO_ROOT / "data" / "carparts.csv")
    args = ap.parse_args()

    src = args.source or find_default_source()
    print(f"Parsing Monash .tsf source: {src}")
    header, tsf_df = load_tsf_from_path(src)
    print("\n--- Source Header Metadata ---")
    for h in header:
        print(" ", h)

    if args.out_csv is not None:
        if args.out_csv.resolve() == (REPO_ROOT / "data" / "carparts.csv").resolve():
            raise PermissionError("Refusing to overwrite data/carparts.csv per rev2 rules.")
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        tsf_df.to_csv(args.out_csv, index=False)
        print(f"\nSaved long-format CSV ({len(tsf_df)} rows) to {args.out_csv}")

    if args.verify_against.exists():
        rep = verify_against_carparts(tsf_df, args.verify_against)
        print("\n--- Provenance & Matching Check ---")
        print(f"Source .tsf : {rep['tsf_n_series']} series, lengths={rep['tsf_n_months']}, "
              f"mean={rep['tsf_value_mean']:.4f}, max={rep['tsf_value_max']:.0f}, zero_frac={rep['tsf_zero_frac']:.4f}")
        print(f"Repo CSV    : {rep['cp_n_series']} series, lengths={rep['cp_n_months']}, "
              f"mean={rep['cp_value_mean']:.4f}, max={rep['cp_value_max']:.0f}, zero_frac={rep['cp_zero_frac']:.4f}")
        print(f"Exact series-vector matches : {rep['exact_vector_matches_in_tsf']} / {rep['cp_n_series']}")
        print(f"Sorted-multiset matches     : {rep['sorted_multiset_matches_in_tsf']} / {rep['cp_n_series']}")
        print("\nCandidate rules tested on .tsf:")
        for rname, rinfo in rep["rule_results"].items():
            print(f"  {rname:<40s} -> count={rinfo['count']:4d}, "
                  f"count==1046={rinfo['matches_1046_count']}, exact_match={rinfo['exact_vector_set_match']}")


if __name__ == "__main__":
    main()
