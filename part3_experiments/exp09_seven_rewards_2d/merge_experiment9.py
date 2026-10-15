"""Merge several experiment9_results_* folders (e.g. one per terminal) into experiment9_results_merged/.

    py merge_experiment9.py

Copies every episode / learning-curve CSV and writes one experiment9_summary.csv, ready to upload.
"""
import sys as _sys
from pathlib import Path as _Path
# make the shared modules in <repo>/environment importable (added for the repository layout)
_ENV = _Path(__file__).resolve().parent / "environment"
_sys.path.insert(0, str(_ENV))
import csv, glob, shutil
from pathlib import Path
out = Path("experiment9_results_merged"); out.mkdir(exist_ok=True)
rows, seen = [], set()
for d in sorted(glob.glob("experiment9_results*")):
    if Path(d).resolve() == out.resolve() or not Path(d).is_dir():
        continue
    for f in Path(d).glob("*.csv"):
        if f.name == "experiment9_summary.csv":
            with f.open(newline="", encoding="utf-8") as h:
                for r in csv.DictReader(h):
                    if r["run_id"] not in seen:
                        seen.add(r["run_id"]); rows.append(r)
        else:
            shutil.copy2(f, out / f.name)
if rows:
    with (out / "experiment9_summary.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"merged {len(rows)} runs -> {out}/experiment9_summary.csv")
