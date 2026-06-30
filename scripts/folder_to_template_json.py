import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts import folder_to_rallies_json as frj
from scripts import split_rallies as sr


DEFAULT_METADATA = {
    "source": "bilibili",
    "url": "https://www.bilibili.com/video/xxxxx",
    "type": "doubles",
    "court_type": "indoor",
    "region": "domestic",
}

DEFAULT_HOMOGRAPHY = {
    "pixel_points": [[120, 85], [1380, 85], [1380, 890], [120, 890]],
    "court_points": [[0.0, 0.0], [6.1, 0.0], [6.1, 13.41], [0.0, 13.41]],
    "note": "TL, TR, BR, BL order, unit: meters",
}

DEFAULT_INTENSITY = {
    "fast_exchange": True,
    "kitchen_approach": True,
    "wide_movement": False,
    "momentum_shift": False,
}

DEFAULT_TERMINATION = "active_point"
DEFAULT_INTENSITY_SCORE = 2
DEFAULT_HIGHLIGHT_LABEL = 2


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Batch workflow: video folder -> YAMNet hit timestamps -> template JSON "
            "(match-level annotation format)."
        )
    )
    parser.add_argument("--video-dir", required=True, help="Input video folder path.")
    parser.add_argument(
        "--output-dir",
        default="annotations",
        help="Output folder for template-format JSON files.",
    )
    parser.add_argument("--recursive", action="store_true", help="Recursively scan video-dir.")
    parser.add_argument(
        "--exts",
        default=".mp4,.mkv,.mov,.avi,.webm",
        help="Comma-separated video extensions.",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=0,
        help="Optional cap for number of videos. <=0 means no limit.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing JSON.")

    # Audio hit inference config (same defaults as segment_highlights.py)
    parser.add_argument("--checkpoint", default="hit_ckpt_transfer_from50_20260324_e10.pt")
    parser.add_argument("--v3-backbone", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--patch-hop-seconds", type=float, default=0.12)
    parser.add_argument("--expand-seconds", type=float, default=0.24)
    parser.add_argument("--highpass-hz", type=float, default=0.0)
    parser.add_argument("--threshold", type=float, default=0.33)
    parser.add_argument("--event-min-gap-seconds", type=float, default=0.18)

    parser.add_argument("--candidate-boost", action="store_true")
    parser.add_argument("--no-candidate-boost", action="store_false", dest="candidate_boost")
    parser.set_defaults(candidate_boost=True)
    parser.add_argument("--candidate-quantile", type=float, default=0.999)
    parser.add_argument("--candidate-min-quantile", type=float, default=0.975)
    parser.add_argument("--candidate-min-gap-seconds", type=float, default=0.08)
    parser.add_argument("--candidate-max-peaks", type=int, default=300)
    parser.add_argument(
        "--candidate-score-mode",
        choices=["onset", "energy", "hybrid"],
        default="hybrid",
    )
    parser.add_argument("--candidate-energy-weight", type=float, default=1.0)
    parser.add_argument("--candidate-onset-weight", type=float, default=2.5)
    parser.add_argument("--candidate-max-region-ms", type=float, default=200.0)

    parser.add_argument("--candidate-auto-relax", action="store_true")
    parser.add_argument(
        "--no-candidate-auto-relax",
        action="store_false",
        dest="candidate_auto_relax",
    )
    parser.set_defaults(candidate_auto_relax=True)
    parser.add_argument("--candidate-min-peaks", type=int, default=48)
    parser.add_argument("--candidate-offset-seconds", type=float, default=0.18)
    parser.add_argument("--candidate-highpass-hz", type=float, default=2200.0)
    parser.add_argument("--candidate-radius-seconds", type=float, default=0.30)

    # Rally clustering
    parser.add_argument("--max-hit-gap-seconds", type=float, default=3.5)
    parser.add_argument("--min-hits-per-rally", type=int, default=4)
    parser.add_argument("--min-rally-duration", type=float, default=2.5)
    parser.add_argument("--round-decimals", type=int, default=3)

    # Optional debug outputs
    parser.add_argument(
        "--save-hit-events-csv",
        action="store_true",
        help="Save per-video inferred hit events CSV.",
    )
    parser.add_argument(
        "--save-rallies-csv",
        action="store_true",
        help="Save per-video clustered rallies CSV.",
    )
    parser.add_argument(
        "--summary-json",
        default="run_summary.json",
        help="Summary file name under output-dir.",
    )
    return parser.parse_args()


def validate_args(args):
    if args.threshold < 0 or args.threshold > 1:
        raise ValueError("--threshold must be in [0, 1]")
    if args.event_min_gap_seconds <= 0:
        raise ValueError("--event-min-gap-seconds must be > 0")
    if args.max_hit_gap_seconds <= 0:
        raise ValueError("--max-hit-gap-seconds must be > 0")
    if args.min_hits_per_rally <= 0:
        raise ValueError("--min-hits-per-rally must be > 0")
    if args.min_rally_duration <= 0:
        raise ValueError("--min-rally-duration must be > 0")
    if args.round_decimals < 0:
        raise ValueError("--round-decimals must be >= 0")
    if args.candidate_quantile <= 0 or args.candidate_quantile >= 1:
        raise ValueError("--candidate-quantile must be in (0,1)")
    if args.candidate_min_quantile <= 0 or args.candidate_min_quantile >= 1:
        raise ValueError("--candidate-min-quantile must be in (0,1)")
    if args.candidate_min_quantile > args.candidate_quantile:
        raise ValueError("--candidate-min-quantile must be <= --candidate-quantile")


def collect_videos(video_dir: Path, recursive: bool, exts: List[str]) -> List[Path]:
    if recursive:
        files = [p for p in video_dir.rglob("*") if p.is_file()]
    else:
        files = [p for p in video_dir.glob("*") if p.is_file()]
    ext_set = {e.lower() for e in exts}
    videos = [p for p in files if p.suffix.lower() in ext_set]
    videos.sort()
    return videos


def sanitize_match_id(video_path: Path) -> str:
    stem = video_path.stem.strip().replace(" ", "_")
    if not stem:
        stem = "unknown"
    if stem.startswith("match_"):
        return stem
    return f"match_{stem}"


def get_video_meta(video_path: Path) -> Tuple[float, str]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 30.0, "1920x1080"
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()

    if fps <= 0:
        fps = 30.0
    if width <= 0 or height <= 0:
        resolution = "1920x1080"
    else:
        resolution = f"{width}x{height}"
    return fps, resolution


def make_payload(video_path: Path, rallies: List[Dict[str, float]], args) -> Dict:
    match_id = sanitize_match_id(video_path)
    fps, resolution = get_video_meta(video_path)

    metadata = dict(DEFAULT_METADATA)
    metadata["fps"] = int(round(fps))
    metadata["resolution"] = resolution

    rows = []
    for idx, row in enumerate(rallies, start=1):
        start_t = round(float(row["start_sec"]), int(args.round_decimals))
        end_t = round(float(row["end_sec"]), int(args.round_decimals))
        hit_ts = [round(float(t), int(args.round_decimals)) for t in row["hit_times"]]
        rows.append(
            {
                "rally_id": f"{match_id}_r{idx:03d}",
                "start_time": start_t,
                "end_time": end_t,
                "hit_timestamps": hit_ts,
                "termination": DEFAULT_TERMINATION,
                "intensity": dict(DEFAULT_INTENSITY),
                "intensity_score": DEFAULT_INTENSITY_SCORE,
                "highlight_label": DEFAULT_HIGHLIGHT_LABEL,
                "notes": "",
            }
        )

    payload = {
        "match_id": match_id,
        "metadata": metadata,
        "homography": dict(DEFAULT_HOMOGRAPHY),
        "rallies": rows,
    }
    return payload


def format_seconds_mmss(seconds: float, decimals: int = 3) -> str:
    if not math.isfinite(float(seconds)):
        return ""
    dec = max(0, int(decimals))
    scale = 10 ** dec
    sign = "-" if float(seconds) < 0 else ""
    total_units = int(round(abs(float(seconds)) * scale))
    minutes, rem = divmod(total_units, 60 * scale)
    sec_int, frac = divmod(rem, scale)
    if dec > 0:
        return f"{sign}{minutes:02d}:{sec_int:02d}.{frac:0{dec}d}"
    return f"{sign}{minutes:02d}:{sec_int:02d}"


def save_hit_events_csv(hit_events: List[Dict[str, float]], output_csv: Path):
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["time_sec", "time_mmss", "p_hit"])
        writer.writeheader()
        for ev in hit_events:
            t_sec = float(ev["time_sec"])
            writer.writerow(
                {
                    "time_sec": f"{t_sec:.6f}",
                    "time_mmss": format_seconds_mmss(t_sec, 3),
                    "p_hit": f"{float(ev['p_hit']):.6f}",
                }
            )


def main():
    args = parse_args()
    validate_args(args)

    video_dir = Path(args.video_dir)
    output_dir = Path(args.output_dir)
    if not video_dir.exists() or not video_dir.is_dir():
        raise FileNotFoundError(f"video-dir not found or not a directory: {video_dir}")

    exts = [e.strip().lower() for e in args.exts.split(",") if e.strip()]
    videos = collect_videos(video_dir, recursive=bool(args.recursive), exts=exts)
    if args.max_videos > 0:
        videos = videos[: args.max_videos]
    if not videos:
        raise RuntimeError(f"No videos found in {video_dir} with exts: {', '.join(exts)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Input] video_dir={video_dir} files={len(videos)}")
    print(f"[Output] output_dir={output_dir}")

    run_start = time.time()
    records = []

    for idx, video_path in enumerate(videos, start=1):
        rel = video_path.relative_to(video_dir)
        out_subdir = output_dir / rel.parent
        match_id = sanitize_match_id(video_path)
        json_path = out_subdir / f"{match_id}.json"
        hit_csv_path = out_subdir / f"{match_id}.hit_events.csv"
        rally_csv_path = out_subdir / f"{match_id}.rallies_debug.csv"

        if json_path.exists() and not args.overwrite:
            print(f"[{idx}/{len(videos)}] skip existing: {json_path}")
            records.append(
                {
                    "video": str(video_path),
                    "match_id": match_id,
                    "status": "skipped_exists",
                    "output_json": str(json_path),
                    "num_hit_events": None,
                    "num_rallies": None,
                    "elapsed_sec": 0.0,
                    "error": "",
                }
            )
            continue

        out_subdir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        print(f"[{idx}/{len(videos)}] processing: {video_path}")
        try:
            infer_args = frj.make_infer_args(video_path=video_path, args=args)
            hit_events = frj.infer_hit_events_resilient(infer_args)
            rallies = sr.cluster_rallies(
                hit_events=hit_events,
                max_gap_seconds=float(args.max_hit_gap_seconds),
                min_hits=int(args.min_hits_per_rally),
                min_duration=float(args.min_rally_duration),
            )

            payload = make_payload(video_path=video_path, rallies=rallies, args=args)
            json_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            if args.save_hit_events_csv:
                save_hit_events_csv(hit_events, hit_csv_path)
            if args.save_rallies_csv:
                sr.save_rallies_csv(rallies, rally_csv_path, decimals=int(args.round_decimals))

            elapsed = time.time() - t0
            print(
                f"    saved {json_path.name} | hits={len(hit_events)} rallies={len(rallies)} "
                f"elapsed={elapsed:.1f}s"
            )
            records.append(
                {
                    "video": str(video_path),
                    "match_id": match_id,
                    "status": "ok",
                    "output_json": str(json_path),
                    "num_hit_events": len(hit_events),
                    "num_rallies": len(rallies),
                    "elapsed_sec": round(elapsed, 3),
                    "error": "",
                }
            )
        except Exception as exc:
            elapsed = time.time() - t0
            print(f"    failed: {exc}")
            records.append(
                {
                    "video": str(video_path),
                    "match_id": match_id,
                    "status": "failed",
                    "output_json": str(json_path),
                    "num_hit_events": None,
                    "num_rallies": None,
                    "elapsed_sec": round(elapsed, 3),
                    "error": str(exc),
                }
            )

    total_elapsed = time.time() - run_start
    summary = {
        "video_dir": str(video_dir),
        "output_dir": str(output_dir),
        "num_videos": len(videos),
        "ok": sum(1 for r in records if r["status"] == "ok"),
        "failed": sum(1 for r in records if r["status"] == "failed"),
        "skipped_exists": sum(1 for r in records if r["status"] == "skipped_exists"),
        "elapsed_sec": round(total_elapsed, 3),
        "records": records,
    }

    summary_path = output_dir / args.summary_json
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[Done] ok={summary['ok']} failed={summary['failed']} skipped={summary['skipped_exists']} "
        f"elapsed={total_elapsed:.1f}s"
    )
    print(f"[Summary] {summary_path}")


if __name__ == "__main__":
    main()


