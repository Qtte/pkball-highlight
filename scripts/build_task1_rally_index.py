#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import glob
import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


VIDEO_EXTS = [".mp4", ".mkv", ".mov", ".avi", ".webm"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Build task1_v2 rally-level index from highlight_dataset templates, "
            "trajectory jsons, and source videos."
        )
    )
    p.add_argument(
        "--label-inputs",
        nargs="+",
        default=["highlight_dataset/*template*.json"],
        help="Template JSON files or glob patterns.",
    )
    p.add_argument(
        "--trajectory-dir",
        default="trajectory2d",
        help="Directory containing per-match trajectory jsons.",
    )
    p.add_argument(
        "--trajectory-kind",
        choices=["player_tracks_only", "roundreset_or_player", "any"],
        default="player_tracks_only",
        help=(
            "Minimum trajectory level treated as ready: "
            "player_tracks_only (strict), "
            "roundreset_or_player (allow roundreset), any (allow raw bytetrack)."
        ),
    )
    p.add_argument(
        "--video-dir",
        default="mp4",
        help="Directory containing source videos.",
    )
    p.add_argument(
        "--output-all-csv",
        default="highlight_dataset/task1_v2_rally_index_all.csv",
        help="Output CSV path for all rallies.",
    )
    p.add_argument(
        "--output-ready-csv",
        default="highlight_dataset/task1_v2_rally_index_ready.csv",
        help="Output CSV path for ready-only rallies (trajectory+video available).",
    )
    p.add_argument(
        "--output-all-jsonl",
        default="highlight_dataset/task1_v2_rally_index_all.jsonl",
        help="Output JSONL path for all rallies.",
    )
    p.add_argument(
        "--output-ready-jsonl",
        default="highlight_dataset/task1_v2_rally_index_ready.jsonl",
        help="Output JSONL path for ready-only rallies.",
    )
    p.add_argument(
        "--output-summary-json",
        default="highlight_dataset/task1_v2_rally_index_summary.json",
        help="Output summary JSON path.",
    )
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--test-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=9)
    p.add_argument(
        "--exclude-camera-cut",
        action="store_true",
        help="Skip rallies where camera_cut.occurred is true (or camera_cut itself is truthy).",
    )
    return p.parse_args()


def iter_input_files(patterns: Iterable[str]) -> List[Path]:
    files: List[Path] = []
    for pattern in patterns:
        for raw in glob.glob(pattern):
            p = Path(raw)
            if not p.is_file():
                continue
            if p.suffix.lower() != ".json":
                continue
            if p.name.lower().endswith(".bak"):
                continue
            files.append(p.resolve())
    uniq = sorted({p for p in files})
    return uniq


def load_rounds(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, dict):
        for key in ["rallies", "rounds", "items", "data"]:
            v = payload.get(key)
            if isinstance(v, list):
                return [x for x in v if isinstance(x, dict)]
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    raise ValueError("Unsupported label JSON structure.")


def to_float(raw: Any, default: float = 0.0) -> float:
    try:
        return float(raw)
    except Exception:
        return float(default)


def to_int(raw: Any, default: int = 0) -> int:
    try:
        return int(raw)
    except Exception:
        return int(default)


def to_bool(raw: Any, default: bool = False) -> bool:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return default
    s = str(raw).strip().lower()
    if s in {"1", "true", "yes", "y"}:
        return True
    if s in {"0", "false", "no", "n"}:
        return False
    return default


def is_camera_cut_rally(rally: Dict[str, Any]) -> bool:
    raw = rally.get("camera_cut", False)
    if isinstance(raw, dict):
        return to_bool(raw.get("occurred", False), False)
    return to_bool(raw, False)


def guess_match_id(payload: Dict[str, Any], path: Path) -> str:
    raw = payload.get("match_id")
    if raw is not None and str(raw).strip():
        return str(raw).strip().lower()
    name = path.stem.lower()
    for token in name.split("."):
        if token.startswith("match_"):
            return token
    # fallback for names like match_01_template
    parts = name.replace("-", "_").split("_")
    for i in range(len(parts) - 1):
        if parts[i] == "match":
            return f"match_{parts[i+1]}"
    return path.stem.lower()


def find_video_for_match(video_dir: Path, match_id: str) -> Optional[Path]:
    exact = video_dir / f"{match_id}.mp4"
    if exact.exists():
        return exact.resolve()

    candidates: List[Path] = []
    for ext in VIDEO_EXTS:
        candidates.extend(video_dir.glob(f"{match_id}*{ext}"))
    candidates = [p for p in candidates if p.is_file()]
    if not candidates:
        return None
    candidates.sort(key=lambda p: (len(p.name), p.name.lower()))
    return candidates[0].resolve()


def trajectory_priority(file_name: str) -> int:
    name = file_name.lower()
    if not name.endswith(".json"):
        return -1
    if "quality" in name:
        return -1
    if "player_tracks_only.v3" in name:
        return 100
    if "player_tracks_only" in name:
        return 90
    if "roundreset.v3" in name:
        return 80
    if "roundreset" in name:
        return 70
    if "trajectory2d.bytetrack" in name:
        return 60
    return 10


def min_priority_for_kind(kind: str) -> int:
    mode = str(kind).strip().lower()
    if mode == "player_tracks_only":
        return 90
    if mode == "roundreset_or_player":
        return 70
    if mode == "any":
        return 10
    return 90


def find_trajectory_for_match(
    trajectory_dir: Path,
    match_id: str,
    trajectory_kind: str,
) -> Tuple[Optional[Path], str]:
    files = [p for p in trajectory_dir.glob(f"{match_id}*.json") if p.is_file()]
    if not files:
        return None, ""

    min_priority = min_priority_for_kind(trajectory_kind)
    ranked: List[Tuple[int, int, str, Path]] = []
    for p in files:
        pr = trajectory_priority(p.name)
        if pr < min_priority:
            continue
        ranked.append((pr, -len(p.name), p.name.lower(), p.resolve()))
    if not ranked:
        return None, ""

    ranked.sort(reverse=True)
    chosen = ranked[0][3]
    return chosen, chosen.name


def load_trajectory_fps(path: Optional[Path], default_fps: float) -> float:
    if path is None or not path.exists():
        return default_fps
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default_fps
    fps = payload.get("fps", payload.get("video_fps", default_fps))
    return to_float(fps, default_fps) if to_float(fps, default_fps) > 0 else default_fps


def assign_group_splits(
    groups: List[str],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Dict[str, str]:
    uniq = list(dict.fromkeys(groups))
    rng = random.Random(seed)
    rng.shuffle(uniq)

    n = len(uniq)
    if n == 0:
        return {}
    if n < 3:
        return {g: "train" for g in uniq}

    num_test = max(1, int(round(n * test_ratio)))
    num_val = max(1, int(round(n * val_ratio)))

    while num_test + num_val > n - 1:
        if num_val >= num_test and num_val > 1:
            num_val -= 1
        elif num_test > 1:
            num_test -= 1
        else:
            break

    test_groups = set(uniq[:num_test])
    val_groups = set(uniq[num_test : num_test + num_val])

    out: Dict[str, str] = {}
    for g in uniq:
        if g in test_groups:
            out[g] = "test"
        elif g in val_groups:
            out[g] = "val"
        else:
            out[g] = "train"
    return out


def csv_value_from_row(row: Dict[str, Any], key: str) -> Any:
    value = row.get(key)
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


def write_csv(path: Path, rows: List[Dict[str, Any]], columns: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([csv_value_from_row(row, c) for c in columns])


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    if args.val_ratio < 0 or args.test_ratio < 0 or (args.val_ratio + args.test_ratio) >= 1:
        raise ValueError("Require val_ratio >=0, test_ratio >=0, and val_ratio+test_ratio < 1.")

    repo_root = Path(__file__).resolve().parents[1]
    traj_dir = (repo_root / args.trajectory_dir).resolve()
    video_dir = (repo_root / args.video_dir).resolve()

    input_files = iter_input_files(args.label_inputs)
    if not input_files:
        raise SystemExit("No label files found.")

    rows: List[Dict[str, Any]] = []
    match_summary: Dict[str, Dict[str, Any]] = {}
    camera_cut_removed_total = 0

    for label_path in input_files:
        payload = json.loads(label_path.read_text(encoding="utf-8"))
        match_id = guess_match_id(payload if isinstance(payload, dict) else {}, label_path)

        rounds = load_rounds(payload)
        metadata = payload.get("metadata", {}) if isinstance(payload, dict) else {}
        meta_fps = to_float(metadata.get("fps", 30.0), 30.0)
        if meta_fps <= 0:
            meta_fps = 30.0

        video_path = find_video_for_match(video_dir, match_id)
        traj_path, traj_name = find_trajectory_for_match(
            traj_dir,
            match_id,
            trajectory_kind=str(args.trajectory_kind),
        )
        fps = load_trajectory_fps(traj_path, meta_fps)

        match_camera_cut_removed = 0
        match_kept = 0

        for idx, rally in enumerate(rounds, start=1):
            if bool(args.exclude_camera_cut) and is_camera_cut_rally(rally):
                match_camera_cut_removed += 1
                camera_cut_removed_total += 1
                continue

            start_time = to_float(
                rally.get("start_time", rally.get("start_seconds", rally.get("start", 0.0))),
                0.0,
            )
            end_time = to_float(
                rally.get("end_time", rally.get("end_seconds", rally.get("end", start_time))),
                start_time,
            )
            if end_time < start_time:
                end_time = start_time
            duration = max(0.0, end_time - start_time)

            rally_id = str(rally.get("rally_id", f"{match_id}_r{idx:03d}"))
            hits = rally.get("hit_timestamps", [])
            if not isinstance(hits, list):
                hits = []
            hit_ts = [to_float(x) for x in hits]

            trajectory_ready = traj_path is not None and traj_path.exists()
            video_ready = video_path is not None and video_path.exists()

            status = "ready" if (trajectory_ready and video_ready) else "missing_trajectory_or_video"
            if not trajectory_ready:
                status = "missing_trajectory"
            elif not video_ready:
                status = "missing_video"

            row = {
                "sample_id": f"{match_id}:{rally_id}",
                "match_id": match_id,
                "rally_order": int(idx),
                "rally_id": rally_id,
                "start_time": round(start_time, 6),
                "end_time": round(end_time, 6),
                "duration_seconds": round(duration, 6),
                "start_frame": int(round(start_time * fps)),
                "end_frame": int(round(end_time * fps)),
                "fps_for_frames": float(fps),
                "num_hits": int(len(hit_ts)),
                "hit_timestamps": hit_ts,
                "highlight_label": to_int(rally.get("highlight_label", 0), 0),
                "termination": str(rally.get("termination", "unknown")),
                "intensity_score": to_int(rally.get("intensity_score", 0), 0),
                "hard_case": to_bool(rally.get("hard_case", False), False),
                "label_json": str(label_path),
                "video_path": str(video_path) if video_path else "",
                "trajectory_json": str(traj_path) if traj_path else "",
                "trajectory_file_name": traj_name,
                "trajectory_ready": bool(trajectory_ready),
                "video_ready": bool(video_ready),
                "sample_status": status,
                "split": "",
            }
            rows.append(row)
            match_kept += 1

        match_summary[match_id] = {
            "label_file": str(label_path),
            "video_path": str(video_path) if video_path else "",
            "trajectory_path": str(traj_path) if traj_path else "",
            "trajectory_file_name": traj_name,
            "num_rallies_raw": int(len(rounds)),
            "num_rallies": int(match_kept),
            "camera_cut_removed": int(match_camera_cut_removed),
        }

    ready_match_ids = sorted(
        {
            str(r["match_id"])
            for r in rows
            if bool(r["trajectory_ready"]) and bool(r["video_ready"])
        }
    )
    split_map = assign_group_splits(
        groups=ready_match_ids,
        val_ratio=float(args.val_ratio),
        test_ratio=float(args.test_ratio),
        seed=int(args.seed),
    )

    for row in rows:
        if bool(row["trajectory_ready"]) and bool(row["video_ready"]):
            row["split"] = split_map.get(str(row["match_id"]), "train")

    all_rows = sorted(
        rows,
        key=lambda r: (
            str(r["match_id"]),
            int(r.get("rally_order", 0)),
            float(r.get("start_time", 0.0)),
            str(r["rally_id"]),
        ),
    )
    ready_rows = [r for r in all_rows if str(r["sample_status"]) == "ready"]

    columns = [
        "sample_id",
        "match_id",
        "rally_order",
        "rally_id",
        "start_time",
        "end_time",
        "duration_seconds",
        "start_frame",
        "end_frame",
        "fps_for_frames",
        "num_hits",
        "hit_timestamps",
        "highlight_label",
        "termination",
        "intensity_score",
        "hard_case",
        "label_json",
        "video_path",
        "trajectory_json",
        "trajectory_file_name",
        "trajectory_ready",
        "video_ready",
        "sample_status",
        "split",
    ]

    out_all_csv = (repo_root / args.output_all_csv).resolve()
    out_ready_csv = (repo_root / args.output_ready_csv).resolve()
    out_all_jsonl = (repo_root / args.output_all_jsonl).resolve()
    out_ready_jsonl = (repo_root / args.output_ready_jsonl).resolve()
    out_summary_json = (repo_root / args.output_summary_json).resolve()

    write_csv(out_all_csv, all_rows, columns)
    write_csv(out_ready_csv, ready_rows, columns)
    write_jsonl(out_all_jsonl, all_rows)
    write_jsonl(out_ready_jsonl, ready_rows)

    split_counts: Dict[str, int] = {}
    for r in ready_rows:
        sp = str(r.get("split", ""))
        split_counts[sp] = split_counts.get(sp, 0) + 1

    status_counts: Dict[str, int] = {}
    for r in all_rows:
        st = str(r.get("sample_status", ""))
        status_counts[st] = status_counts.get(st, 0) + 1

    summary = {
        "trajectory_kind": str(args.trajectory_kind),
        "exclude_camera_cut": bool(args.exclude_camera_cut),
        "camera_cut_removed_total": int(camera_cut_removed_total),
        "num_label_files": len(input_files),
        "num_rallies_all": len(all_rows),
        "num_rallies_ready": len(ready_rows),
        "ready_match_ids": ready_match_ids,
        "split_counts_ready": split_counts,
        "status_counts_all": status_counts,
        "match_summary": match_summary,
        "outputs": {
            "all_csv": str(out_all_csv),
            "ready_csv": str(out_ready_csv),
            "all_jsonl": str(out_all_jsonl),
            "ready_jsonl": str(out_ready_jsonl),
        },
    }
    out_summary_json.parent.mkdir(parents=True, exist_ok=True)
    out_summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Label files: {len(input_files)}")
    print(f"Rallies (all): {len(all_rows)}")
    print(f"Rallies (ready): {len(ready_rows)}")
    print(f"Ready match ids: {ready_match_ids}")
    print(f"Split counts (ready): {split_counts}")
    print(f"Status counts (all): {status_counts}")
    print(f"[Output] {out_all_csv}")
    print(f"[Output] {out_ready_csv}")
    print(f"[Output] {out_all_jsonl}")
    print(f"[Output] {out_ready_jsonl}")
    print(f"[Output] {out_summary_json}")


if __name__ == "__main__":
    main()
