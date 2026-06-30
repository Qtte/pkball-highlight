import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np


POINT_LABELS = ["TL", "TR", "BR", "BL"]
DEFAULT_COURT_POINTS = [
    [0.0, 0.0],
    [6.1, 0.0],
    [6.1, 13.41],
    [0.0, 13.41],
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Interactively select 4 court corners from a video frame, project an existing "
            "trajectory JSON into court coordinates, then run gameplay-interval filtering."
        )
    )
    parser.add_argument("--video", required=True, help="Input video path for corner picking.")
    parser.add_argument(
        "--trajectory-json",
        required=True,
        help="Existing trajectory JSON (e.g., match_01.trajectory2d.json).",
    )
    parser.add_argument(
        "--output-trajectory-json",
        default=None,
        help="Output transformed trajectory JSON. Default: <trajectory-stem>.court.json",
    )
    parser.add_argument(
        "--output-csv",
        default=None,
        help="Output gameplay interval CSV. Default: <output-trajectory-stem>.gameplay.csv",
    )
    parser.add_argument(
        "--homography-json",
        default=None,
        help="Optional path to save selected homography JSON.",
    )
    parser.add_argument(
        "--frame-index",
        type=int,
        default=0,
        help="Video frame index used for interactive corner selection.",
    )

    # Optional non-GUI mode for reproducibility / testing
    parser.add_argument(
        "--pixel-points",
        default=None,
        help=(
            "Optional 4 pixel points to skip GUI, format: "
            "\"x1,y1;x2,y2;x3,y3;x4,y4\" in TL,TR,BR,BL order."
        ),
    )
    parser.add_argument(
        "--court-points",
        default=None,
        help=(
            "Optional 4 court points, format: \"x1,y1;x2,y2;x3,y3;x4,y4\". "
            "Default is standard pickleball court corners in meters."
        ),
    )
    parser.add_argument("--court-width", type=float, default=6.1)
    parser.add_argument("--court-length", type=float, default=13.41)

    # Forwarded filter params
    parser.add_argument("--time-step-seconds", type=float, default=0.0)
    parser.add_argument("--interp-max-gap-seconds", type=float, default=0.7)
    parser.add_argument("--min-y-separation", type=float, default=1.0)
    parser.add_argument("--max-speed-mps", type=float, default=8.0)
    parser.add_argument("--cut-step-meters", type=float, default=2.0)
    parser.add_argument("--cut-guard-seconds", type=float, default=0.8)
    parser.add_argument("--max-gap-fill-seconds", type=float, default=0.8)
    parser.add_argument("--min-segment-seconds", type=float, default=3.0)
    parser.add_argument("--debug-json", default=None)

    return parser.parse_args()


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return arr
    if window <= 1 or arr.size < 2:
        return arr.copy()

    w = max(1, int(window))
    if w % 2 == 0:
        w += 1
    if arr.size < w:
        w = int(arr.size) if int(arr.size) % 2 == 1 else max(1, int(arr.size) - 1)
    if w <= 1:
        return arr.copy()

    pad = w // 2
    kernel = np.ones(w, dtype=np.float32) / float(w)
    padded = np.pad(arr, (pad, pad), mode="edge")
    smoothed = np.convolve(padded, kernel, mode="valid")
    return smoothed.astype(np.float32)


def parse_points_arg(raw: str) -> List[List[float]]:
    chunks = [c.strip() for c in raw.replace(";", " ").split() if c.strip()]
    pts: List[List[float]] = []
    for chunk in chunks:
        if "," not in chunk:
            raise ValueError(f"Invalid point token: {chunk}")
        xs, ys = chunk.split(",", 1)
        pts.append([float(xs), float(ys)])
    if len(pts) != 4:
        raise ValueError(f"Need exactly 4 points, got {len(pts)}")
    return pts


def load_pick_frame(video_path: Path, frame_index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    frame_index = max(0, int(frame_index))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Failed to read frame {frame_index} from: {video_path}")
    return frame


def pick_points_interactive(frame: np.ndarray) -> List[List[float]]:
    points: List[Tuple[int, int]] = []
    window_name = "Select Court Corners (TL->TR->BR->BL)"

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    def redraw() -> None:
        canvas = frame.copy()
        tip = "Left click: add point | u: undo | r: reset | c/Enter: confirm | q/Esc: quit"
        cv2.putText(canvas, tip, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

        for idx, (x, y) in enumerate(points):
            cv2.circle(canvas, (x, y), 7, (0, 255, 0), -1)
            label = f"{idx + 1}:{POINT_LABELS[idx]}"
            cv2.putText(canvas, label, (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        if len(points) >= 2:
            poly = np.asarray(points, dtype=np.int32)
            closed = len(points) == 4
            cv2.polylines(canvas, [poly], closed, (255, 255, 0), 2)

        cv2.imshow(window_name, canvas)

    def on_mouse(event, x, y, _flags, _userdata):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((int(x), int(y)))
            redraw()

    cv2.setMouseCallback(window_name, on_mouse)

    while True:
        redraw()
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("u"), 8):
            if points:
                points.pop()
        elif key == ord("r"):
            points.clear()
        elif key in (ord("c"), 13):
            if len(points) == 4:
                break
        elif key in (ord("q"), 27):
            cv2.destroyWindow(window_name)
            raise RuntimeError("Corner selection cancelled by user.")

    cv2.destroyWindow(window_name)
    return [[float(x), float(y)] for x, y in points]


def to_world(H: np.ndarray, x: float, y: float) -> Tuple[float, float]:
    pt = np.array([[[float(x), float(y)]]], dtype=np.float32)
    out = cv2.perspectiveTransform(pt, H)
    return float(out[0, 0, 0]), float(out[0, 0, 1])


def transform_trajectory(
    in_json: Path,
    out_json: Path,
    H: np.ndarray,
    src_points: Sequence[Sequence[float]],
    dst_points: Sequence[Sequence[float]],
    court_width: float,
    court_length: float,
) -> None:
    payload = json.loads(in_json.read_text(encoding="utf-8"))
    trajectories = payload.get("trajectories", [])
    smooth_window = int(payload.get("smooth_window", 5))

    for traj in trajectories:
        frames = traj.get("frames", [])
        if not isinstance(frames, list) or not frames:
            continue

        raw_x: List[float] = []
        raw_y: List[float] = []

        for fr in frames:
            px = fr.get("pixel_x", fr.get("world_x"))
            py = fr.get("pixel_y", fr.get("world_y"))
            if px is None or py is None:
                raw_x.append(float("nan"))
                raw_y.append(float("nan"))
                continue
            wx, wy = to_world(H, float(px), float(py))
            fr["world_x"] = float(wx)
            fr["world_y"] = float(wy)
            raw_x.append(float(wx))
            raw_y.append(float(wy))

        x_arr = np.asarray(raw_x, dtype=np.float32)
        y_arr = np.asarray(raw_y, dtype=np.float32)
        valid = np.isfinite(x_arr) & np.isfinite(y_arr)

        if np.any(valid):
            idx = np.arange(x_arr.size, dtype=np.float32)
            valid_idx = idx[valid]
            x_fill = np.interp(idx, valid_idx, x_arr[valid]).astype(np.float32)
            y_fill = np.interp(idx, valid_idx, y_arr[valid]).astype(np.float32)

            x_s = moving_average(x_fill, smooth_window)
            y_s = moving_average(y_fill, smooth_window)

            for i, fr in enumerate(frames):
                fr["smoothed_x"] = float(x_s[i]) if valid[i] else None
                fr["smoothed_y"] = float(y_s[i]) if valid[i] else None

    payload["coordinate_system"] = "court"
    payload["court_width"] = float(court_width)
    payload["court_length"] = float(court_length)
    payload["src_points"] = [[float(v) for v in p] for p in src_points]
    payload["dst_points"] = [[float(v) for v in p] for p in dst_points]

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def run_filter(args: argparse.Namespace, transformed_json: Path, out_csv: Path) -> None:
    script = Path(__file__).resolve().parent / "filter_gameplay_intervals.py"
    if not script.exists():
        raise FileNotFoundError(f"Missing script: {script}")

    cmd = [
        sys.executable,
        str(script),
        "--trajectory-json",
        str(transformed_json),
        "--output-csv",
        str(out_csv),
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
    ]
    if args.debug_json:
        cmd.extend(["--debug-json", str(args.debug_json)])

    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()

    video_path = Path(args.video)
    traj_path = Path(args.trajectory_json)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not traj_path.exists():
        raise FileNotFoundError(f"Trajectory JSON not found: {traj_path}")

    out_traj = (
        Path(args.output_trajectory_json)
        if args.output_trajectory_json
        else traj_path.with_name(f"{traj_path.stem}.court.json")
    )
    out_csv = (
        Path(args.output_csv)
        if args.output_csv
        else out_traj.with_name(f"{out_traj.stem}.gameplay.csv")
    )
    homography_path = (
        Path(args.homography_json)
        if args.homography_json
        else out_traj.with_name(f"{out_traj.stem}.homography.json")
    )

    if args.court_points:
        court_points = parse_points_arg(args.court_points)
    else:
        court_points = [list(p) for p in DEFAULT_COURT_POINTS]

    if args.pixel_points:
        pixel_points = parse_points_arg(args.pixel_points)
    else:
        frame = load_pick_frame(video_path, args.frame_index)
        pixel_points = pick_points_interactive(frame)

    src = np.asarray(pixel_points, dtype=np.float32)
    dst = np.asarray(court_points, dtype=np.float32)
    if src.shape != (4, 2) or dst.shape != (4, 2):
        raise ValueError("pixel_points and court_points must both be 4x2")

    H = cv2.getPerspectiveTransform(src, dst)

    homography_payload = {
        "pixel_points": [[float(v) for v in p] for p in pixel_points],
        "court_points": [[float(v) for v in p] for p in court_points],
        "court_width": float(args.court_width),
        "court_length": float(args.court_length),
        "note": "TL, TR, BR, BL order",
    }
    homography_path.parent.mkdir(parents=True, exist_ok=True)
    homography_path.write_text(
        json.dumps(homography_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"[Homography] saved: {homography_path}")

    transform_trajectory(
        in_json=traj_path,
        out_json=out_traj,
        H=H,
        src_points=pixel_points,
        dst_points=court_points,
        court_width=float(args.court_width),
        court_length=float(args.court_length),
    )
    print(f"[Trajectory] saved transformed trajectory: {out_traj}")

    run_filter(args=args, transformed_json=out_traj, out_csv=out_csv)
    print(f"[Gameplay] saved intervals CSV: {out_csv}")


if __name__ == "__main__":
    main()
