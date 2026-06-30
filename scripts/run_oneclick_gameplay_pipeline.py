import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "One-click workflow: extract 2D trajectories (ankle midpoint) -> "
            "map to court coordinates -> filter gameplay intervals."
        )
    )

    parser.add_argument("--video", required=True, help="Input video path.")
    parser.add_argument("--output-dir", default="trajectory2d_outputs", help="Output directory.")

    # Extraction outputs
    parser.add_argument(
        "--trajectory-json-out",
        default=None,
        help="Output trajectory JSON path. Default: <output-dir>/<video-stem>.cleanid.trajectory2d.json",
    )

    # Model paths
    parser.add_argument("--yolo-weights", default="./weights/yolov8n.pt")
    parser.add_argument("--pose-config", required=True)
    parser.add_argument("--pose-checkpoint", required=True)
    parser.add_argument("--device", default="cuda:0")

    # Tracking + detection params (extract step)
    parser.add_argument(
        "--id-assign-mode",
        choices=["clean_detection", "bytetrack"],
        default="clean_detection",
    )
    parser.add_argument("--tracker-yaml", default="bytetrack.yaml")
    parser.add_argument("--det-conf", type=float, default=0.25)
    parser.add_argument("--clean-min-conf", type=float, default=0.18)
    parser.add_argument("--det-iou", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--frame-step", type=int, default=1)

    parser.add_argument("--min-area-ratio", type=float, default=0.0008)
    parser.add_argument("--max-persons", type=int, default=3)
    parser.add_argument("--cut-threshold-ratio", type=float, default=0.10)
    parser.add_argument("--max-match-distance-ratio", type=float, default=0.25)

    # Footpoint (default: strict ankle midpoint)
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

    # Homography and mapping mode
    parser.add_argument(
        "--homography-json",
        default=None,
        help=(
            "If provided, extraction directly outputs court coordinates and workflow skips GUI picking. "
            "If not provided, workflow opens corner-picking window (or uses --pixel-points)."
        ),
    )
    parser.add_argument("--pixel-points", default=None, help="Skip GUI pick, format: x1,y1;x2,y2;x3,y3;x4,y4")
    parser.add_argument("--court-points", default=None, help="Court points format: x1,y1;x2,y2;x3,y3;x4,y4")
    parser.add_argument("--court-width", type=float, default=6.1)
    parser.add_argument("--court-length", type=float, default=13.41)
    parser.add_argument("--frame-index", type=int, default=0, help="Frame index for GUI corner picking.")

    # Mapping outputs (used when homography is not passed)
    parser.add_argument(
        "--court-trajectory-json-out",
        default=None,
        help="Output mapped trajectory JSON path.",
    )
    parser.add_argument(
        "--homography-out",
        default=None,
        help="Output homography JSON path when GUI/point mode is used.",
    )

    # Filter outputs and params
    parser.add_argument(
        "--gameplay-csv-out",
        default=None,
        help="Output gameplay intervals CSV path.",
    )
    parser.add_argument("--debug-json", default=None)

    parser.add_argument("--time-step-seconds", type=float, default=0.0)
    parser.add_argument("--interp-max-gap-seconds", type=float, default=0.7)
    parser.add_argument("--min-y-separation", type=float, default=1.0)
    parser.add_argument("--max-speed-mps", type=float, default=8.0)
    parser.add_argument("--cut-step-meters", type=float, default=2.0)
    parser.add_argument("--cut-guard-seconds", type=float, default=0.8)
    parser.add_argument("--max-gap-fill-seconds", type=float, default=0.8)
    parser.add_argument("--min-segment-seconds", type=float, default=3.0)

    return parser.parse_args()


def run_cmd(cmd):
    print("[CMD]", " ".join(str(c) for c in cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()

    scripts_dir = Path(__file__).resolve().parent
    extract_script = scripts_dir / "extract_pose2d_trajectories.py"
    pick_script = scripts_dir / "pick_court_and_filter.py"
    filter_script = scripts_dir / "filter_gameplay_intervals.py"

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = video_path.stem
    traj_out = Path(args.trajectory_json_out) if args.trajectory_json_out else out_dir / f"{stem}.cleanid.trajectory2d.json"

    # Step 1: Extract trajectories
    extract_cmd = [
        sys.executable,
        str(extract_script),
        "--video",
        str(video_path),
        "--output-json",
        str(traj_out),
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
        extract_cmd.extend(["--homography-json", str(args.homography_json)])

    run_cmd(extract_cmd)

    # Step 2a: If homography is already provided, run filter directly.
    if args.homography_json:
        gameplay_csv = Path(args.gameplay_csv_out) if args.gameplay_csv_out else out_dir / f"{stem}.cleanid.gameplay.csv"
        debug_json = Path(args.debug_json) if args.debug_json else out_dir / f"{stem}.cleanid.gameplay.debug.json"

        filter_cmd = [
            sys.executable,
            str(filter_script),
            "--trajectory-json",
            str(traj_out),
            "--output-csv",
            str(gameplay_csv),
            "--time-step-seconds",
            str(args.time_step_seconds),
            "--interp-max-gap-seconds",
            str(args.interp_max_gap_seconds),
            "--min-y-separation",
            str(args.min_y_separation),
            "--max-speed-mps",
            str(args.max_speed_mps),
            "--cut-step-meters",
            str(args.cut_step_meters),
            "--cut-guard-seconds",
            str(args.cut_guard_seconds),
            "--max-gap-fill-seconds",
            str(args.max_gap_fill_seconds),
            "--min-segment-seconds",
            str(args.min_segment_seconds),
            "--debug-json",
            str(debug_json),
        ]
        run_cmd(filter_cmd)

        print(f"[Done] trajectory={traj_out}")
        print(f"[Done] gameplay_csv={gameplay_csv}")
        print(f"[Done] debug_json={debug_json}")
        return

    # Step 2b: No homography file provided: pick corners (GUI or --pixel-points), map + filter.
    court_traj_out = (
        Path(args.court_trajectory_json_out)
        if args.court_trajectory_json_out
        else out_dir / f"{stem}.cleanid.trajectory2d.court.json"
    )
    gameplay_csv = Path(args.gameplay_csv_out) if args.gameplay_csv_out else out_dir / f"{stem}.cleanid.court.gameplay.csv"
    debug_json = Path(args.debug_json) if args.debug_json else out_dir / f"{stem}.cleanid.court.gameplay.debug.json"
    homo_out = Path(args.homography_out) if args.homography_out else out_dir / f"{stem}.cleanid.trajectory2d.court.homography.json"

    pick_cmd = [
        sys.executable,
        str(pick_script),
        "--video",
        str(video_path),
        "--trajectory-json",
        str(traj_out),
        "--output-trajectory-json",
        str(court_traj_out),
        "--output-csv",
        str(gameplay_csv),
        "--homography-json",
        str(homo_out),
        "--frame-index",
        str(args.frame_index),
        "--court-width",
        str(args.court_width),
        "--court-length",
        str(args.court_length),
        "--time-step-seconds",
        str(args.time_step_seconds),
        "--interp-max-gap-seconds",
        str(args.interp_max_gap_seconds),
        "--min-y-separation",
        str(args.min_y_separation),
        "--max-speed-mps",
        str(args.max_speed_mps),
        "--cut-step-meters",
        str(args.cut_step_meters),
        "--cut-guard-seconds",
        str(args.cut_guard_seconds),
        "--max-gap-fill-seconds",
        str(args.max_gap_fill_seconds),
        "--min-segment-seconds",
        str(args.min_segment_seconds),
        "--debug-json",
        str(debug_json),
    ]
    if args.pixel_points:
        pick_cmd.extend(["--pixel-points", str(args.pixel_points)])
    if args.court_points:
        pick_cmd.extend(["--court-points", str(args.court_points)])

    run_cmd(pick_cmd)

    print(f"[Done] trajectory={traj_out}")
    print(f"[Done] court_trajectory={court_traj_out}")
    print(f"[Done] homography={homo_out}")
    print(f"[Done] gameplay_csv={gameplay_csv}")
    print(f"[Done] debug_json={debug_json}")


if __name__ == "__main__":
    main()
