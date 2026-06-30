#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Remap Task1 manifest into binary labels using termination/intensity rules.\n"
            "Rule:\n"
            "  termination in {unforced_error, serve_error} and intensity_score <= 1 -> 0\n"
            "  otherwise -> 1"
        )
    )
    p.add_argument("--input-manifest", default="cache/task1_v2_v1/manifest.csv")
    p.add_argument("--output-dir", default="cache/task1_v2_binary_term_intensity")
    return p.parse_args()


def to_int(raw: str, default: int = 0) -> int:
    try:
        return int(raw)
    except Exception:
        return int(default)


def map_row(row: Dict[str, str]) -> str:
    term = str(row.get("termination", "")).strip().lower()
    intensity = to_int(str(row.get("intensity_score", "0")), 0)
    if term in {"unforced_error", "serve_error"} and intensity <= 1:
        return "0"
    return "1"


def main() -> None:
    args = parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    in_path = (repo_root / args.input_manifest).resolve() if not Path(args.input_manifest).is_absolute() else Path(args.input_manifest)
    out_dir = (repo_root / args.output_dir).resolve() if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not in_path.exists():
        raise FileNotFoundError(f"input manifest not found: {in_path}")

    with in_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows: List[Dict[str, str]] = list(csv.DictReader(f))
        fieldnames = list(rows[0].keys()) if rows else []

    if not rows:
        raise RuntimeError(f"empty manifest: {in_path}")

    if "target_label" not in fieldnames:
        fieldnames = fieldnames + ["target_label"]
    if "binary_rule_name" not in fieldnames:
        fieldnames = fieldnames + ["binary_rule_name"]

    kept: List[Dict[str, str]] = []
    excluded: List[Dict[str, str]] = []

    for r in rows:
        y = map_row(r)
        rr = dict(r)
        rr["binary_rule_name"] = "normal_if_(term_in_unforced_or_serve_and_intensity_le1)_else_highlight"
        rr["target_label"] = y
        kept.append(rr)

    out_manifest = out_dir / "manifest.csv"
    with out_manifest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in kept:
            w.writerow(r)

    out_excluded = out_dir / "excluded_rows.csv"
    with out_excluded.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in excluded:
            w.writerow(r)

    def stats(rows_in: List[Dict[str, str]]) -> Dict[str, object]:
        by_split: Dict[str, Counter] = defaultdict(Counter)
        by_match: Dict[str, Counter] = defaultdict(Counter)
        y_count: Counter = Counter()
        for r in rows_in:
            y = str(r.get("target_label", "")).strip()
            s = str(r.get("split", "")).strip()
            m = str(r.get("match_id", "")).strip()
            y_count[y] += 1
            by_split[s][y] += 1
            by_match[m][y] += 1
        return {
            "label_counts": dict(y_count),
            "split_label_counts": {k: dict(v) for k, v in sorted(by_split.items())},
            "match_label_counts": {k: dict(v) for k, v in sorted(by_match.items())},
        }

    meta = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_manifest": str(in_path),
        "output_manifest": str(out_manifest),
        "output_excluded_csv": str(out_excluded),
        "rule": {
            "y0": "termination in {unforced_error, serve_error} and intensity_score <= 1",
            "y1": "otherwise",
        },
        "counts": {
            "input_rows": len(rows),
            "kept_rows": len(kept),
            "excluded_rows": len(excluded),
        },
        "kept_stats": stats(kept),
        "excluded_termination_counts": dict(Counter(str(r.get("termination", "")).strip().lower() for r in excluded)),
    }

    out_meta = out_dir / "meta.json"
    out_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"input_rows={len(rows)} kept_rows={len(kept)} excluded_rows={len(excluded)}")
    print(f"[Output] {out_manifest}")
    print(f"[Output] {out_excluded}")
    print(f"[Output] {out_meta}")


if __name__ == "__main__":
    main()
