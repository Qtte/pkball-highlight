#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Build task1 label distribution report from rally index CSV. "
            "Useful after filtering rows (e.g., camera_cut removal) without editing template JSONs."
        )
    )
    p.add_argument(
        "--index-csv",
        default="highlight_dataset2/task1_v2_rally_index_all.csv",
        help="Input rally index CSV.",
    )
    p.add_argument(
        "--report-json",
        default="highlight_dataset2/task1_v2_label_distribution.json",
        help="Output JSON report path.",
    )
    p.add_argument(
        "--report-csv",
        default="highlight_dataset2/task1_v2_label_distribution.csv",
        help="Output CSV report path.",
    )
    return p.parse_args()


def to_int(raw: str, default: int = 0) -> int:
    try:
        return int(raw)
    except Exception:
        return int(default)


def main() -> None:
    args = parse_args()
    in_csv = Path(args.index_csv)
    if not in_csv.exists():
        raise FileNotFoundError(f"index csv not found: {in_csv}")

    with in_csv.open("r", encoding="utf-8-sig", newline="") as f:
        rows: List[Dict[str, str]] = list(csv.DictReader(f))

    term_global = Counter()
    intensity_global = Counter()
    highlight_global = Counter()
    by_match: Dict[str, Dict[str, Counter]] = defaultdict(lambda: {
        "termination": Counter(),
        "intensity_score": Counter(),
        "highlight_label": Counter(),
    })

    for r in rows:
        mid = str(r.get("match_id", "")).strip()
        term = str(r.get("termination", "unknown")).strip().lower()
        intensity = to_int(str(r.get("intensity_score", "0")).strip(), 0)
        highlight = to_int(str(r.get("highlight_label", "0")).strip(), 0)

        term_global[term] += 1
        intensity_global[intensity] += 1
        highlight_global[highlight] += 1
        by_match[mid]["termination"][term] += 1
        by_match[mid]["intensity_score"][intensity] += 1
        by_match[mid]["highlight_label"][highlight] += 1

    report = {
        "generated_at_utc": dt.datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
        "source_index_csv": str(in_csv.resolve()),
        "totals": {
            "rows": len(rows),
            "termination_distribution": dict(term_global),
            "intensity_score_distribution": dict(intensity_global),
            "highlight_label_distribution": dict(highlight_global),
        },
        "match_distributions": {
            k: {
                "termination_distribution": dict(v["termination"]),
                "intensity_score_distribution": dict(v["intensity_score"]),
                "highlight_label_distribution": dict(v["highlight_label"]),
            }
            for k, v in sorted(by_match.items())
        },
    }

    out_json = Path(args.report_json)
    out_csv = Path(args.report_csv)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scope", "file", "label_type", "label_value", "count"])
        for k, v in sorted(term_global.items()):
            w.writerow(["global", "", "termination", k, v])
        for k, v in sorted(intensity_global.items()):
            w.writerow(["global", "", "intensity_score", k, v])
        for k, v in sorted(highlight_global.items()):
            w.writerow(["global", "", "highlight_label", k, v])
        for mid, dd in sorted(by_match.items()):
            for k, v in sorted(dd["termination"].items()):
                w.writerow(["match", mid, "termination", k, v])
            for k, v in sorted(dd["intensity_score"].items()):
                w.writerow(["match", mid, "intensity_score", k, v])
            for k, v in sorted(dd["highlight_label"].items()):
                w.writerow(["match", mid, "highlight_label", k, v])

    print(f"rows={len(rows)}")
    print(f"highlight_label_dist={dict(highlight_global)}")
    print(f"[Output] {out_json.resolve()}")
    print(f"[Output] {out_csv.resolve()}")


if __name__ == "__main__":
    main()
