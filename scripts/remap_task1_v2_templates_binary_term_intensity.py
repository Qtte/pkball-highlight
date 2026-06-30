#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


TERMINATION_ALIASES = {
    "1": "active_point",
    1: "active_point",
    "active_point": "active_point",
    "active point": "active_point",
    "activepoint": "active_point",
    "2": "forced_error",
    2: "forced_error",
    "forced_error": "forced_error",
    "forced error": "forced_error",
    "3": "unforced_error",
    3: "unforced_error",
    "unforced_error": "unforced_error",
    "unforced error": "unforced_error",
    "4": "serve_error",
    4: "serve_error",
    "serve_error": "serve_error",
    "serve error": "serve_error",
    "5": "unknown",
    5: "unknown",
    "unknown": "unknown",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Rewrite task1_v2 template JSONs with binary highlight labels.\n"
            "Rule:\n"
            "  highlight_label=0 iff termination in {unforced_error, serve_error} AND intensity_score <= 1\n"
            "  otherwise highlight_label=1\n"
            "Also normalizes termination aliases and recomputes intensity_score from intensity flags."
        )
    )
    p.add_argument(
        "--inputs",
        nargs="+",
        default=["highlight_dataset3/*template*.json"],
        help="Input files or glob patterns.",
    )
    p.add_argument(
        "--report-json",
        default="highlight_dataset3/task1_v2_label_distribution.json",
        help="Output JSON report path.",
    )
    p.add_argument(
        "--report-csv",
        default="highlight_dataset3/task1_v2_label_distribution.csv",
        help="Output CSV report path.",
    )
    p.add_argument("--dry-run", action="store_true", help="Do not overwrite input files.")
    return p.parse_args()


def normalize_termination(raw: Any) -> str:
    if raw is None:
        return "unknown"
    if raw in TERMINATION_ALIASES:
        return TERMINATION_ALIASES[raw]
    key = str(raw).strip().lower()
    return TERMINATION_ALIASES.get(key, "unknown")


def normalize_intensity(raw: Any) -> int:
    try:
        val = int(raw)
    except Exception:
        return 0
    return max(0, min(4, int(val)))


def to_bool_flag(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v) != 0.0
    if isinstance(v, str):
        key = v.strip().lower()
        return key in {"1", "true", "t", "yes", "y"}
    return False


def compute_intensity_score(row: Dict[str, Any]) -> int:
    intensity = row.get("intensity")
    if isinstance(intensity, dict):
        return int(sum(1 for v in intensity.values() if to_bool_flag(v)))
    if isinstance(intensity, (list, tuple)):
        return int(sum(1 for v in intensity if to_bool_flag(v)))
    return normalize_intensity(row.get("intensity_score"))


def infer_binary_label(termination: str, intensity_score: int) -> int:
    if termination in {"unforced_error", "serve_error"} and int(intensity_score) <= 1:
        return 0
    return 1


def load_rounds(payload: Any) -> Tuple[List[Dict[str, Any]], str]:
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)], "list"
    if isinstance(payload, dict):
        for key in ["rallies", "rounds", "items", "data"]:
            v = payload.get(key)
            if isinstance(v, list):
                return [x for x in v if isinstance(x, dict)], key
    raise ValueError("Unsupported JSON structure: expected list or dict with rallies/rounds/items/data")


def iter_inputs(patterns: Iterable[str]) -> List[Path]:
    out: List[Path] = []
    for pattern in patterns:
        for raw in glob.glob(pattern):
            p = Path(raw)
            if not p.is_file():
                continue
            if p.suffix.lower() != ".json":
                continue
            if p.name.lower().endswith(".bak"):
                continue
            out.append(p.resolve())
    return sorted(set(out))


def main() -> None:
    args = parse_args()

    input_files = iter_inputs(args.inputs)
    if not input_files:
        raise SystemExit("No input files matched.")

    totals = {
        "rows": 0,
        "termination_changes": 0,
        "intensity_score_changes": 0,
        "highlight_label_changes": 0,
    }
    global_term = Counter()
    global_intensity = Counter()
    global_highlight = Counter()
    file_rows: List[Dict[str, Any]] = []

    for path in input_files:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        rounds, rounds_key = load_rounds(payload)

        t_changes = 0
        i_changes = 0
        h_changes = 0
        file_term = Counter()
        file_intensity = Counter()
        file_highlight = Counter()

        for row in rounds:
            raw_term = row.get("termination")
            term = normalize_termination(raw_term)
            if raw_term != term:
                row["termination"] = term
                t_changes += 1

            raw_intensity = row.get("intensity_score")
            intensity = compute_intensity_score(row)
            if raw_intensity != intensity:
                row["intensity_score"] = intensity
                i_changes += 1

            expected = infer_binary_label(term, intensity)
            if row.get("highlight_label") != expected:
                row["highlight_label"] = expected
                h_changes += 1

            file_term[term] += 1
            file_intensity[intensity] += 1
            file_highlight[row["highlight_label"]] += 1

        if not bool(args.dry_run):
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        file_rows.append(
            {
                "file": str(path),
                "rounds_key": rounds_key,
                "rows": len(rounds),
                "termination_changes": t_changes,
                "intensity_score_changes": i_changes,
                "highlight_label_changes": h_changes,
                "termination_distribution": dict(file_term),
                "intensity_score_distribution": dict(file_intensity),
                "highlight_label_distribution": dict(file_highlight),
            }
        )

        totals["rows"] += len(rounds)
        totals["termination_changes"] += t_changes
        totals["intensity_score_changes"] += i_changes
        totals["highlight_label_changes"] += h_changes
        global_term.update(file_term)
        global_intensity.update(file_intensity)
        global_highlight.update(file_highlight)

    report = {
        "generated_at_utc": dt.datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
        "dry_run": bool(args.dry_run),
        "rule": {
            "y0": "termination in {unforced_error, serve_error} and intensity_score <= 1",
            "y1": "otherwise",
        },
        "inputs": [str(p) for p in input_files],
        "totals": {
            **totals,
            "termination_distribution": dict(global_term),
            "intensity_score_distribution": dict(global_intensity),
            "highlight_label_distribution": dict(global_highlight),
        },
        "files": file_rows,
    }

    report_json = Path(args.report_json)
    report_csv = Path(args.report_csv)
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_csv.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    with report_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scope", "file", "label_type", "label_value", "count"])
        for k, v in sorted(global_term.items()):
            w.writerow(["global", "", "termination", k, v])
        for k, v in sorted(global_intensity.items()):
            w.writerow(["global", "", "intensity_score", k, v])
        for k, v in sorted(global_highlight.items()):
            w.writerow(["global", "", "highlight_label", k, v])
        for row in file_rows:
            fp = row["file"]
            for k, v in sorted(row["termination_distribution"].items()):
                w.writerow(["file", fp, "termination", k, v])
            for k, v in sorted(row["intensity_score_distribution"].items()):
                w.writerow(["file", fp, "intensity_score", k, v])
            for k, v in sorted(row["highlight_label_distribution"].items()):
                w.writerow(["file", fp, "highlight_label", k, v])

    print(f"Processed files: {len(input_files)}")
    print(f"Total rows: {totals['rows']}")
    print(f"termination changes: {totals['termination_changes']}")
    print(f"intensity_score changes: {totals['intensity_score_changes']}")
    print(f"highlight_label changes: {totals['highlight_label_changes']}")
    print(f"Rule y0: {report['rule']['y0']}")
    print(f"Rule y1: {report['rule']['y1']}")
    print(f"[Output] {report_json.resolve()}")
    print(f"[Output] {report_csv.resolve()}")


if __name__ == "__main__":
    main()
