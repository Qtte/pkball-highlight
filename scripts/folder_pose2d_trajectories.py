import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import List


def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch wrapper for extract_pose2d_trajectories.py"
    )
    parser.add_argument("--video-dir", required=True, help="Input video folder.")
    parser.add_argument(
        "--output-dir",
        default="trajectory2d_outputs",
        help="Output folder for per-video trajectory json.",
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
        help="Optional cap for number of videos. <=0 means full set.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")

    parser.add_argument("--yolo-weights", default="yolov8n.pt")
    parser.add_argument("--tracker-yaml", default="bytetrack.yaml")
    parser.add_argument(
        "--id-assign-mode",
        choices=["clean_detection", "bytetrack"],
        default="clean_detection",
    )
    parser.add_argument("--min-area-ratio", type=float, default=0.0008)
    parser.add_argument("--max-persons", type=int, default=3)
    parser.add_argument("--cut-threshold-ratio", type=float, default=0.10)
    parser.add_argument("--max-match-distance-ratio", type=float, default=0.25)
    parser.add_argument("--pose-config", required=True)
    parser.add_argument("--pose-checkpoint", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--det-conf", type=float, default=0.25)
    parser.add_argument("--clean-min-conf", type=float, default=0.18)
    parser.add_argument("--det-iou", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--frame-step", type=int, default=1)

    parser.add_argument("--footpoint-mode", choices=["ankle", "bbox"], default="ankle")
    parser.add_argument("--left-ankle-index", type=int, default=15)
    parser.add_argument("--right-ankle-index", type=int, default=16)
    parser.add_argument("--ankle-score-thr", type=float, default=0.2)
    parser.add_argument("--strict-ankle-midpoint", action="store_true")
    parser.add_argument(
        "--no-strict-ankle-midpoint",
        action="store_false",
        dest="strict_ankle_midpoint",
    )
    parser.set_defaults(strict_ankle_midpoint=True)
    parser.add_argument("--smooth-window", type=int, default=5)

    parser.add_argument("--homography-json", default=None)
    parser.add_argument("--court-width", type=float, default=6.1)
    parser.add_argument("--court-length", type=float, default=13.41)

    parser.add_argument("--summary-json", default="run_summary.json")

    parser.add_argument(
        "--post-refine-quality",
        action="store_true",
        help="Run refine_pose_trajectory_quality.py after each successful extraction.",
    )
    parser.add_argument(
        "--refine-court-margin-meters",
        type=float,
        default=0.5,
        help="Court margin used by post refine script.",
    )
    parser.add_argument(
        "--no-refine-drop-outside-court",
        action="store_true",
        help="Keep out-of-court points in post refine stage.",
    )
    parser.add_argument(
        "--refine-kp-presence-thr",
        type=float,
        default=0.2,
        help="Keypoint presence threshold for post refine stats.",
    )
    parser.add_argument(
        "--refine-jump-threshold-mps",
        type=float,
        default=8.0,
        help="Jump threshold (m/s) for court coordinates.",
    )
    parser.add_argument(
        "--refine-jump-threshold-pps",
        type=float,
        default=420.0,
        help="Jump threshold (pixels/s) for pixel_fallback coordinates.",
    )
    parser.add_argument(
        "--refine-max-recommended-tracks",
        type=int,
        default=2,
        help="Max recommended player tracks in post refine report.",
    )
    return parser.parse_args()


def collect_videos(video_dir: Path, recursive: bool, exts: List[str]) -> List[Path]:
    files = list(video_dir.rglob("*")) if recursive else list(video_dir.glob("*"))
    ext_set = {e.lower() for e in exts}
    videos = [p for p in files if p.is_file() and p.suffix.lower() in ext_set]
    videos.sort()
    return videos


def main():
    args = parse_args()
    video_dir = Path(args.video_dir)
    output_dir = Path(args.output_dir)
    script_path = Path(__file__).resolve().parent / "extract_pose2d_trajectories.py"
    refine_script_path = Path(__file__).resolve().parent / "refine_pose_trajectory_quality.py"

    if not video_dir.exists() or not video_dir.is_dir():
        raise FileNotFoundError(f"video-dir not found or not a directory: {video_dir}")
    if not script_path.exists():
        raise FileNotFoundError(f"missing script: {script_path}")
    if args.post_refine_quality and not refine_script_path.exists():
        raise FileNotFoundError(f"missing post refine script: {refine_script_path}")

    exts = [e.strip().lower() for e in args.exts.split(",") if e.strip()]
    videos = collect_videos(video_dir=video_dir, recursive=bool(args.recursive), exts=exts)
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
        out_sub = output_dir / rel.parent
        out_json = out_sub / f"{video_path.stem}.trajectory2d.json"

        if out_json.exists() and not args.overwrite:
            print(f"[{idx}/{len(videos)}] skip existing: {out_json}")
            records.append(
                {
                    "video": str(video_path),
                    "status": "skipped_exists",
                    "output_json": str(out_json),
                    "elapsed_sec": 0.0,
                    "error": "",
                }
            )
            continue

        out_sub.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        print(f"[{idx}/{len(videos)}] processing: {video_path}")

        cmd = [
            sys.executable,
            str(script_path),
            "--video",
            str(video_path),
            "--output-json",
            str(out_json),
            "--yolo-weights",
            str(args.yolo_weights),
            "--tracker-yaml",
            str(args.tracker_yaml),
            "--id-assign-mode",
            str(args.id_assign_mode),
            "--min-area-ratio",
            str(args.min_area_ratio),
            "--max-persons",
            str(args.max_persons),
            "--cut-threshold-ratio",
            str(args.cut_threshold_ratio),
            "--max-match-distance-ratio",
            str(args.max_match_distance_ratio),
            "--pose-config",
            str(args.pose_config),
            "--pose-checkpoint",
            str(args.pose_checkpoint),
            "--device",
            str(args.device),
            "--det-conf",
            str(args.det_conf),
            "--clean-min-conf",
            str(args.clean_min_conf),
            "--det-iou",
            str(args.det_iou),
            "--imgsz",
            str(args.imgsz),
            "--max-frames",
            str(args.max_frames),
            "--frame-step",
            str(args.frame_step),
            "--footpoint-mode",
            str(args.footpoint_mode),
            "--left-ankle-index",
            str(args.left_ankle_index),
            "--right-ankle-index",
            str(args.right_ankle_index),
            "--ankle-score-thr",
            str(args.ankle_score_thr),
            "--strict-ankle-midpoint" if args.strict_ankle_midpoint else "--no-strict-ankle-midpoint",
            "--smooth-window",
            str(args.smooth_window),
            "--court-width",
            str(args.court_width),
            "--court-length",
            str(args.court_length),
        ]
        if args.homography_json:
            cmd.extend(["--homography-json", str(args.homography_json)])

        try:
            subprocess.run(cmd, check=True)
            elapsed = time.time() - t0
            refine_status = "not_enabled"
            refine_error = ""
            quality_json = ""

            if args.post_refine_quality:
                quality_path = out_json.with_suffix(".quality.json")
                quality_json = str(quality_path)
                refine_cmd = [
                    sys.executable,
                    str(refine_script_path),
                    "--input-json",
                    str(out_json),
                    "--output-json",
                    str(out_json),
                    "--quality-json",
                    str(quality_path),
                    "--court-margin-meters",
                    str(args.refine_court_margin_meters),
                    "--kp-presence-thr",
                    str(args.refine_kp_presence_thr),
                    "--jump-threshold-mps",
                    str(args.refine_jump_threshold_mps),
                    "--jump-threshold-pps",
                    str(args.refine_jump_threshold_pps),
                    "--max-recommended-tracks",
                    str(args.refine_max_recommended_tracks),
                ]
                if args.no_refine_drop_outside_court:
                    refine_cmd.append("--no-drop-outside-court")
                else:
                    refine_cmd.append("--drop-outside-court")

                try:
                    subprocess.run(refine_cmd, check=True)
                    refine_status = "ok"
                except subprocess.CalledProcessError as refine_exc:
                    refine_status = "failed"
                    refine_error = f"exit_code={refine_exc.returncode}"

            status = "ok" if refine_status in {"ok", "not_enabled"} else "failed"
            records.append(
                {
                    "video": str(video_path),
                    "status": status,
                    "output_json": str(out_json),
                    "quality_json": quality_json,
                    "refine_status": refine_status,
                    "elapsed_sec": round(elapsed, 3),
                    "error": refine_error,
                }
            )
            print(
                f"    saved {out_json.name} elapsed={elapsed:.1f}s "
                f"refine={refine_status}"
            )
        except subprocess.CalledProcessError as exc:
            elapsed = time.time() - t0
            records.append(
                {
                    "video": str(video_path),
                    "status": "failed",
                    "output_json": str(out_json),
                    "elapsed_sec": round(elapsed, 3),
                    "error": f"exit_code={exc.returncode}",
                }
            )
            print(f"    failed: exit_code={exc.returncode}")

    total_elapsed = time.time() - run_start
    summary = {
        "video_dir": str(video_dir),
        "output_dir": str(output_dir),
        "num_videos": len(videos),
        "ok": sum(1 for r in records if r["status"] == "ok"),
        "failed": sum(1 for r in records if r["status"] == "failed"),
        "skipped_exists": sum(1 for r in records if r["status"] == "skipped_exists"),
        "refine_ok": sum(1 for r in records if r.get("refine_status") == "ok"),
        "refine_failed": sum(1 for r in records if r.get("refine_status") == "failed"),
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
