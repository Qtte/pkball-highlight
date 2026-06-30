import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Sync edited rallies JSON fields after manual boundary updates. "
            "Recomputes duration and top-level rally/rally_clip arrays."
        )
    )
    parser.add_argument("--input-json", required=True, help="Input rallies JSON path.")
    parser.add_argument(
        "--output-json",
        default=None,
        help="Output JSON path. Default: overwrite input.",
    )
    parser.add_argument(
        "--sort-by-start",
        action="store_true",
        help="Sort rallies by start_sec before saving.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Raise error when end < start or clip_end < clip_start.",
    )
    return parser.parse_args()


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def round_value(x: float, decimals: int) -> float:
    return round(float(x), int(decimals))


def main():
    args = parse_args()
    in_path = Path(args.input_json)
    out_path = Path(args.output_json) if args.output_json else in_path
    if not in_path.exists():
        raise FileNotFoundError(f"Input JSON not found: {in_path}")

    payload: Dict[str, Any] = json.loads(in_path.read_text(encoding="utf-8"))
    rows: List[Dict[str, Any]] = payload.get("rallies", [])
    if not isinstance(rows, list):
        raise ValueError("Invalid JSON: rallies must be a list")

    params = payload.get("params", {}) if isinstance(payload.get("params"), dict) else {}
    decimals = int(as_float(params.get("round_decimals", 3), 3))
    pre_pad = as_float(params.get("pre_pad_seconds", 0.0), 0.0)
    post_pad = as_float(params.get("post_pad_seconds", 0.0), 0.0)
    video_duration = as_float(payload.get("video_duration_sec", 0.0), 0.0)

    fixed_rows: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            continue

        start = as_float(row.get("start_sec", 0.0), 0.0)
        end = as_float(row.get("end_sec", start), start)
        if end < start:
            if args.strict:
                raise ValueError(f"Row {idx}: end_sec < start_sec")
            start, end = end, start

        clip_start = row.get("clip_start_sec", None)
        clip_end = row.get("clip_end_sec", None)
        if clip_start is None or clip_end is None:
            clip_start_v = max(0.0, start - pre_pad)
            clip_end_v = end + post_pad
        else:
            clip_start_v = as_float(clip_start, start)
            clip_end_v = as_float(clip_end, end)

        if video_duration > 0:
            clip_start_v = max(0.0, min(clip_start_v, video_duration))
            clip_end_v = max(0.0, min(clip_end_v, video_duration))

        if clip_end_v < clip_start_v:
            if args.strict:
                raise ValueError(f"Row {idx}: clip_end_sec < clip_start_sec")
            clip_start_v, clip_end_v = clip_end_v, clip_start_v

        row_fixed = dict(row)
        row_fixed["start_sec"] = round_value(start, decimals)
        row_fixed["end_sec"] = round_value(end, decimals)
        row_fixed["duration_sec"] = round_value(max(0.0, end - start), decimals)
        row_fixed["clip_start_sec"] = round_value(clip_start_v, decimals)
        row_fixed["clip_end_sec"] = round_value(clip_end_v, decimals)
        row_fixed["clip_duration_sec"] = round_value(
            max(0.0, clip_end_v - clip_start_v), decimals
        )

        if "rally_id" not in row_fixed:
            row_fixed["rally_id"] = len(fixed_rows)
        fixed_rows.append(row_fixed)

    if args.sort_by_start:
        fixed_rows.sort(key=lambda x: as_float(x.get("start_sec", 0.0), 0.0))

    for rid, row in enumerate(fixed_rows):
        row["rally_id"] = int(rid)

    payload["rallies"] = fixed_rows
    payload["num_rallies"] = len(fixed_rows)
    payload["rally"] = [
        [
            round_value(as_float(r["start_sec"]), decimals),
            round_value(as_float(r["end_sec"]), decimals),
        ]
        for r in fixed_rows
    ]
    payload["rally_clip"] = [
        [
            round_value(as_float(r["clip_start_sec"]), decimals),
            round_value(as_float(r["clip_end_sec"]), decimals),
        ]
        for r in fixed_rows
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved synced rally json: {out_path}")
    print(f"Rallies: {len(fixed_rows)}")


if __name__ == "__main__":
    main()
