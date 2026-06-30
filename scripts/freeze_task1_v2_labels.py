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


TERMINATION_CLOSED_SET = {
    "active_point",
    "forced_error",
    "unforced_error",
    "serve_error",
    "unknown",
}

TERMINATION_ALIASES = {
    "1": "active_point",
    1: "active_point",
    "active_point": "active_point",
    "activepoint": "active_point",
    "active point": "active_point",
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


def normalize_termination(raw: Any) -> str:
    if raw is None:
        return "unknown"
    if raw in TERMINATION_ALIASES:
        return TERMINATION_ALIASES[raw]
    as_str = str(raw).strip().lower()
    return TERMINATION_ALIASES.get(as_str, "unknown")


def normalize_intensity(raw: Any) -> int:
    try:
        value = int(raw)
    except Exception:
        return 0
    return max(0, min(4, value))


def infer_highlight_label(termination: str, intensity_score: int) -> int:
    if termination in {"active_point", "forced_error"}:
        return 2 if intensity_score >= 1 else 1
    if termination in {"unforced_error", "serve_error"}:
        return 1 if intensity_score >= 1 else 0
    return 1


def load_rounds(payload: Any) -> Tuple[List[Dict[str, Any]], str]:
    if isinstance(payload, list):
        return payload, "list"
    if isinstance(payload, dict):
        if isinstance(payload.get("rallies"), list):
            return payload["rallies"], "rallies"
        if isinstance(payload.get("rounds"), list):
            return payload["rounds"], "rounds"
    raise ValueError("Unsupported JSON structure; expected list or dict with rallies/rounds.")


def iter_inputs(patterns: Iterable[str]) -> List[Path]:
    files: List[Path] = []
    for pattern in patterns:
        files.extend(Path(p) for p in glob.glob(pattern))
    unique = sorted({p.resolve() for p in files})
    return unique


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Normalize task1_v2 labels and emit distribution report."
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=["highlight_dataset/*template*.json"],
        help="Input JSON files or glob patterns.",
    )
    parser.add_argument(
        "--report-json",
        default="highlight_dataset/task1_v2_label_distribution.json",
        help="Output JSON report path.",
    )
    parser.add_argument(
        "--report-csv",
        default="highlight_dataset/task1_v2_label_distribution.csv",
        help="Output CSV report path.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check and report only; do not overwrite files.",
    )
    args = parser.parse_args()

    input_files = iter_inputs(args.inputs)
    if not input_files:
        raise SystemExit("No input files matched.")

    global_termination = Counter()
    global_intensity = Counter()
    global_highlight = Counter()
    per_file_rows = []

    total_rounds = 0
    total_term_changes = 0
    total_intensity_changes = 0
    total_highlight_changes = 0

    for path in input_files:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        rounds, _ = load_rounds(payload)
        file_term_changes = 0
        file_int_changes = 0
        file_hl_changes = 0
        file_termination = Counter()
        file_intensity = Counter()
        file_highlight = Counter()

        for row in rounds:
            raw_term = row.get("termination")
            norm_term = normalize_termination(raw_term)
            if raw_term != norm_term:
                file_term_changes += 1
                row["termination"] = norm_term

            raw_intensity = row.get("intensity_score")
            norm_intensity = normalize_intensity(raw_intensity)
            if raw_intensity != norm_intensity:
                file_int_changes += 1
                row["intensity_score"] = norm_intensity

            expected_hl = infer_highlight_label(norm_term, norm_intensity)
            if row.get("highlight_label") != expected_hl:
                file_hl_changes += 1
                row["highlight_label"] = expected_hl

            file_termination[norm_term] += 1
            file_intensity[norm_intensity] += 1
            file_highlight[row["highlight_label"]] += 1

        if not args.dry_run:
            with path.open("w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
                f.write("\n")

        rounds_count = len(rounds)
        per_file_rows.append(
            {
                "file": str(path),
                "rounds": rounds_count,
                "termination_changes": file_term_changes,
                "intensity_score_changes": file_int_changes,
                "highlight_label_changes": file_hl_changes,
                "termination_distribution": dict(file_termination),
                "intensity_score_distribution": dict(file_intensity),
                "highlight_label_distribution": dict(file_highlight),
            }
        )

        total_rounds += rounds_count
        total_term_changes += file_term_changes
        total_intensity_changes += file_int_changes
        total_highlight_changes += file_hl_changes
        global_termination.update(file_termination)
        global_intensity.update(file_intensity)
        global_highlight.update(file_highlight)

    report = {
        "generated_at_utc": dt.datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
        "dry_run": bool(args.dry_run),
        "termination_closed_set": sorted(TERMINATION_CLOSED_SET),
        "inputs": [str(p) for p in input_files],
        "totals": {
            "rounds": total_rounds,
            "termination_changes": total_term_changes,
            "intensity_score_changes": total_intensity_changes,
            "highlight_label_changes": total_highlight_changes,
            "termination_distribution": dict(global_termination),
            "intensity_score_distribution": dict(global_intensity),
            "highlight_label_distribution": dict(global_highlight),
        },
        "files": per_file_rows,
    }

    report_json_path = Path(args.report_json)
    report_json_path.parent.mkdir(parents=True, exist_ok=True)
    with report_json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")

    report_csv_path = Path(args.report_csv)
    report_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with report_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scope", "file", "label_type", "label_value", "count"])
        for k, v in sorted(global_termination.items()):
            writer.writerow(["global", "", "termination", k, v])
        for k, v in sorted(global_intensity.items()):
            writer.writerow(["global", "", "intensity_score", k, v])
        for k, v in sorted(global_highlight.items()):
            writer.writerow(["global", "", "highlight_label", k, v])
        for row in per_file_rows:
            file_path = row["file"]
            for k, v in sorted(row["termination_distribution"].items()):
                writer.writerow(["file", file_path, "termination", k, v])
            for k, v in sorted(row["intensity_score_distribution"].items()):
                writer.writerow(["file", file_path, "intensity_score", k, v])
            for k, v in sorted(row["highlight_label_distribution"].items()):
                writer.writerow(["file", file_path, "highlight_label", k, v])

    print(f"Processed files: {len(input_files)}")
    print(f"Total rounds: {total_rounds}")
    print(f"termination changes: {total_term_changes}")
    print(f"intensity_score changes: {total_intensity_changes}")
    print(f"highlight_label changes: {total_highlight_changes}")
    print(f"Report JSON: {report_json_path}")
    print(f"Report CSV: {report_csv_path}")


if __name__ == "__main__":
    main()
