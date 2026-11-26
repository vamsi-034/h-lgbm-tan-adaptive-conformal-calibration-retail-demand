#!/usr/bin/env python3
"""Download Monash/Zenodo 4656022 (Car Parts with missing values), apply the
Snyder, Ord & Beaumont (2012, IJF 28(2), 485-496) 1,046-series filter to
complete series, and write data/carparts_snyder1046.csv.
"""
import argparse
import io
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent


def download_zenodo_zip(cache_dir: Path) -> tuple[Path, str]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    primary_url = "https://zenodo.org/api/records/4656022/files/car_parts_dataset_with_missing_values.zip/content"
    primary_dest = cache_dir / "car_parts_dataset_with_missing_values.zip"
    fallback_url = "https://zenodo.org/api/records/4656021/files/car_parts_dataset_with_missing_values.zip/content"

    if primary_dest.exists() and primary_dest.stat().st_size > 1000:
        return primary_dest, "4656022 (cached)"

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    for rec_id, url in [("4656022", primary_url), ("4656021", fallback_url)]:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read()
            if len(raw) < 1000:
                raise ValueError(f"Response too small ({len(raw)} bytes) from {url}")
            primary_dest.write_bytes(raw)
            return primary_dest, rec_id
        except Exception as exc:
            print(f"[download] Failed record {rec_id}: {exc}")
    raise RuntimeError("Could not download car_parts_dataset_with_missing_values.zip from Zenodo 4656022 or 4656021.")


def parse_tsf_with_nan(zip_path: Path) -> tuple[list[str], list[tuple[str, pd.DatetimeIndex, np.ndarray]]]:
    with zipfile.ZipFile(zip_path) as zf:
        tsf_files = [n for n in zf.namelist() if n.endswith(".tsf")]
        if not tsf_files:
            raise FileNotFoundError(f"No .tsf file found in {zip_path}")
        lines = zf.read(tsf_files[0]).decode("utf-8", errors="replace").splitlines()

    header = []
    data_start = None
    for idx, line in enumerate(lines):
        s = line.strip()
        if s.lower() == "@data":
            data_start = idx + 1
            break
        if s.startswith("#") or s.startswith("@"):
            header.append(s)

    if data_start is None:
        raise ValueError("Invalid .tsf file: missing @data marker.")

    series_records = []
    for line in lines[data_start:]:
        s = line.strip()
        if not s:
            continue
        parts = s.split(":")
        if len(parts) < 3:
            continue
        name = parts[0].strip()
        start_str = parts[1].strip().replace(" 00-00-00", "")
        vals_str = ":".join(parts[2:])
        vals = np.array(
            [np.nan if v.strip() in ("?", "NA", "nan", "") else float(v.strip()) for v in vals_str.split(",")],
            dtype=float,
        )
        dates = pd.date_range(start=pd.to_datetime(start_str), periods=len(vals), freq="MS")
        if len(dates) != 51 or dates[0] != pd.Timestamp("1998-01-01") or dates[-1] != pd.Timestamp("2002-03-01"):
            raise ValueError(f"Unexpected date span for {name}: {dates[0]} .. {dates[-1]} (len={len(dates)})")
        series_records.append((name, dates, vals))

    return header, series_records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip-path", type=Path, default=None, help="Optional local path to car_parts_dataset_with_missing_values.zip")
    ap.add_argument("--move-legacy", action="store_true", help="Move data/carparts.csv to data/legacy/carparts_unknown_source.csv")
    args = ap.parse_args()

    cache_dir = REPO_ROOT / "code" / "car_parts_data"
    if args.zip_path is not None:
        zip_path, source_rec = args.zip_path, f"local:{args.zip_path}"
    else:
        zip_path, source_rec = download_zenodo_zip(cache_dir)

    print(f"Source archive: {zip_path} (Zenodo record: {source_rec})")
    header, records = parse_tsf_with_nan(zip_path)
    print("\n--- Header ---")
    for h in header:
        print(" ", h)

    n_total = len(records)
    n_nan = int(sum(np.isnan(v).sum() for _, _, v in records))
    complete = [(name, dates, v) for name, dates, v in records if not np.isnan(v).any()]
    n_complete = len(complete)

    print(f"\nCounts check:")
    print(f"  Total series    : {n_total} (expected 2674)")
    print(f"  Total NaN cells : {n_nan} (expected ~6122)")
    print(f"  Complete series : {n_complete} (expected 2509)")

    if n_total != 2674 or n_complete != 2509:
        print("  STOPPING: Count mismatch vs expected values!")
        print("  First 10 series names:", [r[0] for r in records[:10]])
        raise SystemExit(1)

    # Snyder, Ord & Beaumont (2012) rule:
    # (a) >= 10 months with positive demand
    # (b) >= 1 positive demand in first 15 months AND >= 1 in last 15 months
    selected = []
    for name, dates, v in complete:
        cond_a = int((v > 0).sum()) >= 10
        cond_b = int((v[:15] > 0).sum()) >= 1 and int((v[-15:] > 0).sum()) >= 1
        if cond_a and cond_b:
            selected.append((name, dates, v.astype(int)))

    n_selected = len(selected)
    print(f"  Snyder 2012 subset : {n_selected} (expected 1046)")
    if n_selected != 1046:
        print("  STOPPING: Snyder subset count mismatch!")
        print("  First 10 selected names:", [r[0] for r in selected[:10]])
        raise SystemExit(1)

    rows = []
    for name, dates, v in selected:
        for d, val in zip(dates, v):
            rows.append((name, d.strftime("%Y-%m-%d"), int(val)))
    out_df = pd.DataFrame(rows, columns=["series_id", "date", "sales"])

    out_path = REPO_ROOT / "data" / "carparts_snyder1046.csv"
    out_df.to_csv(out_path, index=False)
    print(f"\nSaved {out_path} ({len(out_df)} rows, {out_df['series_id'].nunique()} series)")

    # Statistics
    sales = out_df["sales"].values
    pos = sales[sales > 0]
    cv2_pop = float((pos.std(ddof=0) / pos.mean()) ** 2)
    cv2_sample = float((pos.std(ddof=1) / pos.mean()) ** 2)
    pos_counts = out_df.groupby("series_id")["sales"].apply(lambda x: int((x > 0).sum()))
    zero_rates = out_df.groupby("series_id")["sales"].apply(lambda x: float((x == 0).mean()))
    n_gt50_zero = int((zero_rates > 0.50).sum())

    print("\n--- New Data Statistics (carparts_snyder1046.csv) ---")
    print(f"  Rows                     : {len(out_df)}")
    print(f"  Overall zero share       : {(sales == 0).mean():.6f} ({(sales == 0).mean()*100:.2f}%)")
    print(f"  CV^2 positive (ddof=1/0) : {cv2_sample:.4f} / {cv2_pop:.4f}")
    print(f"  Pos months per series    : min={pos_counts.min()}, max={pos_counts.max()}")
    print(f"  Series >50% zeros        : {n_gt50_zero} / {n_selected}")
    print(f"  Sales mean / max         : {sales.mean():.4f} / {sales.max()}")

    if args.move_legacy:
        legacy_dir = REPO_ROOT / "data" / "legacy"
        legacy_dir.mkdir(parents=True, exist_ok=True)
        old_csv = REPO_ROOT / "data" / "carparts.csv"
        legacy_csv = legacy_dir / "carparts_unknown_source.csv"
        if old_csv.exists():
            shutil.move(str(old_csv), str(legacy_csv))
            print(f"Moved {old_csv} -> {legacy_csv}")
        readme_path = legacy_dir / "README.md"
        readme_path.write_text(
            "# Legacy Car Parts CSV (`carparts_unknown_source.csv`)\n\n"
            "- This file's provenance could not be verified against the public Monash Car Parts dataset "
            "(Zenodo 4656021 / 4656022, R `expsmooth::carparts`): 0/1,046 series vectors matched, and "
            "its maximum value (91) exceeds the public dataset maximum (52).\n"
            "- It is **not used** in `rev3` or later.\n"
            "- It is preserved strictly as a historical record of the first submission and `rev2` audit.\n",
            encoding="utf-8",
        )
        print(f"Wrote {readme_path}")


if __name__ == "__main__":
    main()
