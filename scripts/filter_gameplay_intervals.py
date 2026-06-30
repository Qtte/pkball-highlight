import argparse
import csv
import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


@dataclass
class TrackSeries:
    track_id: int
    timestamps: np.ndarray
    world_x: np.ndarray
    world_y: np.ndarray
    median_y: float
    speed_p95: float
    coverage_seconds: float


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Detect valid gameplay intervals from trajectory JSON "
            "(e.g., YOLOv8n+ByteTrack+RTMPose-s output). Useful for filtering "
            "shot-switch and non-rally segments."
        )
    )
    parser.add_argument(
        "--trajectory-json",
        required=True,
        help="Path to trajectory JSON (e.g., *.trajectory2d.json).",
    )
    parser.add_argument(
        "--output-csv",
        default="gameplay_intervals.csv",
        help="Output CSV path for valid intervals.",
    )
    parser.add_argument(
        "--time-step-seconds",
        type=float,
        default=0.0,
        help="Timeline step in seconds. <=0 means auto from trajectory sampling.",
    )
    parser.add_argument(
        "--interp-max-gap-seconds",
        type=float,
        default=0.7,
        help="Interpolation max gap to nearest observed frame.",
    )
    parser.add_argument(
        "--min-y-separation",
        type=float,
        default=1.0,
        help="Minimum near-far world_y separation for a valid gameplay frame.",
    )
    parser.add_argument(
        "--max-speed-mps",
        type=float,
        default=8.0,
        help="Max plausible player speed (m/s) before marking frame invalid.",
    )
    parser.add_argument(
        "--cut-step-meters",
        type=float,
        default=2.0,
        help="If per-step movement exceeds this, treat as shot-cut glitch.",
    )
    parser.add_argument(
        "--cut-guard-seconds",
        type=float,
        default=0.8,
        help="Invalidate frames around detected cut-glitch points.",
    )
    parser.add_argument(
        "--max-gap-fill-seconds",
        type=float,
        default=0.8,
        help="Fill short invalid gaps shorter than this duration.",
    )
    parser.add_argument(
        "--min-segment-seconds",
        type=float,
        default=3.0,
        help="Drop valid intervals shorter than this duration.",
    )
    parser.add_argument(
        "--debug-json",
        default=None,
        help="Optional debug JSON output with pair selection and mask stats.",
    )
    parser.add_argument(
        "--video",
        default=None,
        help="Optional source video path. Needed only when --export-clips is set.",
    )
    parser.add_argument(
        "--export-clips",
        action="store_true",
        help="Export valid intervals as gameplay clips via ffmpeg.",
    )
    parser.add_argument(
        "--clips-dir",
        default=None,
        help="Output directory for exported gameplay clips.",
    )
    parser.add_argument(
        "--ffmpeg-mode",
        choices=["copy", "reencode"],
        default="copy",
        help="Clip export mode.",
    )
    parser.add_argument(
        "--ffmpeg-crf",
        type=int,
        default=20,
        help="CRF for re-encode mode.",
    )
    return parser.parse_args()


def load_trajectory_tracks(path: Path) -> Tuple[List[TrackSeries], Dict[str, float]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    items = payload.get("trajectories", [])
    if not isinstance(items, list) or not items:
        raise RuntimeError(f"No trajectories in: {path}")

    tracks: List[TrackSeries] = []
    for traj in items:
        frames = traj.get("frames", [])
        if not frames:
            continue

        times = []
        xs = []
        ys = []
        for fr in frames:
            t = fr.get("timestamp")
            x = fr.get("smoothed_x", fr.get("world_x"))
            y = fr.get("smoothed_y", fr.get("world_y"))
            if t is None or x is None or y is None:
                continue
            times.append(float(t))
            xs.append(float(x))
            ys.append(float(y))
        if len(times) < 3:
            continue

        order = np.argsort(np.asarray(times))
        t_arr = np.asarray(times, dtype=np.float32)[order]
        x_arr = np.asarray(xs, dtype=np.float32)[order]
        y_arr = np.asarray(ys, dtype=np.float32)[order]

        dt = np.diff(t_arr)
        dx = np.diff(x_arr)
        dy = np.diff(y_arr)
        valid = dt > 1e-6
        if np.any(valid):
            speed = np.sqrt(dx[valid] ** 2 + dy[valid] ** 2) / dt[valid]
            speed_p95 = float(np.quantile(speed, 0.95))
        else:
            speed_p95 = 0.0

        tracks.append(
            TrackSeries(
                track_id=int(traj.get("track_id", len(tracks))),
                timestamps=t_arr,
                world_x=x_arr,
                world_y=y_arr,
                median_y=float(np.median(y_arr)),
                speed_p95=speed_p95,
                coverage_seconds=float(t_arr[-1] - t_arr[0]),
            )
        )

    if len(tracks) < 2:
        raise RuntimeError(f"Need at least 2 valid tracks, got {len(tracks)}")

    meta = {
        "coordinate_system": str(payload.get("coordinate_system", "unknown")),
        "image_width": float(payload.get("image_width", 0)),
        "image_height": float(payload.get("image_height", 0)),
        "fps": float(payload.get("fps", 0)),
        "court_length": float(payload.get("court_length", 13.41)),
        "total_frames": float(payload.get("total_frames", 0)),
    }
    return tracks, meta


def resolve_thresholds(args, meta: Dict[str, float]) -> Dict[str, float]:
    """Resolve filtering thresholds for court coordinates or pixel fallback."""
    coord = str(meta.get("coordinate_system", "unknown")).lower()
    img_w = float(meta.get("image_width", 0.0) or 0.0)
    img_h = float(meta.get("image_height", 0.0) or 0.0)

    resolved = {
        "min_y_separation": float(args.min_y_separation),
        "max_speed_mps": float(args.max_speed_mps),
        "cut_step_meters": float(args.cut_step_meters),
        "cut_guard_seconds": float(args.cut_guard_seconds),
        "max_gap_fill_seconds": float(args.max_gap_fill_seconds),
        "min_segment_seconds": float(args.min_segment_seconds),
        "interp_max_gap_seconds": float(args.interp_max_gap_seconds),
        "auto_scaled_for_pixel": False,
        "coordinate_system": coord,
    }

    if coord != "pixel_fallback":
        return resolved
    if img_w <= 0 or img_h <= 0:
        return resolved

    # Auto-scale only when user keeps default CLI values.
    if abs(float(args.min_y_separation) - 1.0) < 1e-9:
        resolved["min_y_separation"] = max(40.0, 0.10 * img_h)
        resolved["auto_scaled_for_pixel"] = True
    if abs(float(args.max_speed_mps) - 8.0) < 1e-9:
        resolved["max_speed_mps"] = max(200.0, 0.75 * img_h)
        resolved["auto_scaled_for_pixel"] = True
    if abs(float(args.cut_step_meters) - 2.0) < 1e-9:
        resolved["cut_step_meters"] = max(40.0, 0.055 * img_w)
        resolved["auto_scaled_for_pixel"] = True

    return resolved


def pair_overlap_seconds(track_a: TrackSeries, track_b: TrackSeries, bin_size: float = 0.1) -> float:
    bins_a = {int(round(float(t) / bin_size)) for t in track_a.timestamps}
    bins_b = {int(round(float(t) / bin_size)) for t in track_b.timestamps}
    return float(len(bins_a & bins_b)) * bin_size


def select_best_player_pair(tracks: Sequence[TrackSeries]) -> Tuple[TrackSeries, TrackSeries, Dict[str, float]]:
    best_pair = None
    best_score = -1.0
    best_stats: Dict[str, float] = {}
    for i in range(len(tracks)):
        for j in range(i + 1, len(tracks)):
            a = tracks[i]
            b = tracks[j]
            overlap = pair_overlap_seconds(a, b)
            sep = abs(a.median_y - b.median_y)
            movement = min(a.speed_p95 + b.speed_p95, 12.0) / 12.0
            score = overlap * (1.0 + min(sep, 8.0) / 8.0) * (0.7 + 0.3 * movement)
            if score > best_score:
                best_score = score
                best_pair = (a, b)
                best_stats = {
                    "pair_score": float(score),
                    "overlap_seconds": float(overlap),
                    "median_y_sep": float(sep),
                    "movement_factor": float(movement),
                }
    if best_pair is None:
        raise RuntimeError("Failed to select player pair.")

    a, b = best_pair
    # Ensure ordering: far has smaller median_y, near larger median_y.
    if a.median_y <= b.median_y:
        return a, b, best_stats
    return b, a, best_stats


def estimate_time_step(track_a: TrackSeries, track_b: TrackSeries) -> float:
    diffs = []
    for arr in (track_a.timestamps, track_b.timestamps):
        d = np.diff(arr)
        d = d[d > 1e-5]
        if d.size > 0:
            diffs.append(float(np.median(d)))
    if not diffs:
        return 0.2
    step = float(np.median(np.asarray(diffs)))
    return float(np.clip(step, 0.08, 0.25))


def interp_track_on_grid(
    track: TrackSeries, timeline: np.ndarray, max_gap_seconds: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    obs_t = track.timestamps
    obs_x = track.world_x
    obs_y = track.world_y
    if obs_t.size < 2:
        nan = np.full_like(timeline, np.nan, dtype=np.float32)
        return nan, nan, np.zeros_like(timeline, dtype=bool)

    x_interp = np.interp(timeline, obs_t, obs_x).astype(np.float32)
    y_interp = np.interp(timeline, obs_t, obs_y).astype(np.float32)

    right = np.searchsorted(obs_t, timeline, side="left")
    right = np.clip(right, 0, len(obs_t) - 1)
    left = np.clip(right - 1, 0, len(obs_t) - 1)
    dist = np.minimum(np.abs(timeline - obs_t[left]), np.abs(timeline - obs_t[right]))
    valid = dist <= max_gap_seconds

    x_interp = np.where(valid, x_interp, np.nan)
    y_interp = np.where(valid, y_interp, np.nan)
    return x_interp, y_interp, valid


def compute_speed_and_step(
    timeline: np.ndarray, x: np.ndarray, y: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    speed = np.full_like(timeline, np.nan, dtype=np.float32)
    step = np.full_like(timeline, np.nan, dtype=np.float32)
    if timeline.size < 2:
        return speed, step

    dt = np.diff(timeline)
    dx = np.diff(x)
    dy = np.diff(y)
    valid = np.isfinite(dx) & np.isfinite(dy) & (dt > 1e-6)
    dist = np.sqrt(dx**2 + dy**2)
    if np.any(valid):
        step[1:][valid] = dist[valid]
        speed[1:][valid] = dist[valid] / dt[valid]
    return speed, step


def _runs(mask: np.ndarray) -> List[Tuple[int, int, bool]]:
    runs = []
    if mask.size == 0:
        return runs
    start = 0
    cur = bool(mask[0])
    for i in range(1, mask.size):
        v = bool(mask[i])
        if v != cur:
            runs.append((start, i, cur))
            start = i
            cur = v
    runs.append((start, mask.size, cur))
    return runs


def fill_short_false_gaps(mask: np.ndarray, max_gap_steps: int) -> np.ndarray:
    if max_gap_steps <= 0:
        return mask
    out = mask.copy()
    runs = _runs(out)
    for idx, (start, end, value) in enumerate(runs):
        if value:
            continue
        gap_len = end - start
        if gap_len > max_gap_steps:
            continue
        left_true = idx > 0 and runs[idx - 1][2]
        right_true = idx < (len(runs) - 1) and runs[idx + 1][2]
        if left_true and right_true:
            out[start:end] = True
    return out


def remove_short_true_segments(mask: np.ndarray, min_steps: int) -> np.ndarray:
    if min_steps <= 1:
        return mask
    out = mask.copy()
    for start, end, value in _runs(out):
        if value and (end - start) < min_steps:
            out[start:end] = False
    return out


def mask_to_intervals(mask: np.ndarray, timeline: np.ndarray, step: float) -> List[Tuple[float, float]]:
    intervals = []
    for start, end, value in _runs(mask):
        if not value:
            continue
        s = float(timeline[start])
        e = float(timeline[end - 1] + step)
        if e > s:
            intervals.append((s, e))
    return intervals


def _format_seconds_mmss(seconds: float, decimals: int = 3) -> str:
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


def save_intervals_csv(intervals: List[Tuple[float, float]], output_csv: Path):
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "interval_id",
                "start_sec",
                "start_mmss",
                "end_sec",
                "end_mmss",
                "duration_sec",
                "duration_mmss",
            ],
        )
        writer.writeheader()
        for idx, (start, end) in enumerate(intervals):
            duration = float(end - start)
            writer.writerow(
                {
                    "interval_id": idx,
                    "start_sec": f"{start:.6f}",
                    "start_mmss": _format_seconds_mmss(float(start), 3),
                    "end_sec": f"{end:.6f}",
                    "end_mmss": _format_seconds_mmss(float(end), 3),
                    "duration_sec": f"{duration:.6f}",
                    "duration_mmss": _format_seconds_mmss(duration, 3),
                }
            )


def export_interval_clip(
    ffmpeg_bin: str,
    video_path: Path,
    output_path: Path,
    start_sec: float,
    end_sec: float,
    mode: str,
    crf: int,
):
    duration = max(0.01, end_sec - start_sec)
    if mode == "copy":
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-ss",
            f"{start_sec:.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            str(video_path),
            "-c",
            "copy",
            str(output_path),
        ]
    else:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-ss",
            f"{start_sec:.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            str(video_path),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            str(crf),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(output_path),
        ]
    subprocess.run(cmd, check=True)


def validate_args(args):
    if args.time_step_seconds < 0:
        raise ValueError("--time-step-seconds must be >= 0")
    if args.interp_max_gap_seconds <= 0:
        raise ValueError("--interp-max-gap-seconds must be > 0")
    if args.min_y_separation <= 0:
        raise ValueError("--min-y-separation must be > 0")
    if args.max_speed_mps <= 0:
        raise ValueError("--max-speed-mps must be > 0")
    if args.cut_step_meters <= 0:
        raise ValueError("--cut-step-meters must be > 0")
    if args.cut_guard_seconds < 0:
        raise ValueError("--cut-guard-seconds must be >= 0")
    if args.max_gap_fill_seconds < 0:
        raise ValueError("--max-gap-fill-seconds must be >= 0")
    if args.min_segment_seconds <= 0:
        raise ValueError("--min-segment-seconds must be > 0")


def main():
    args = parse_args()
    validate_args(args)

    traj_path = Path(args.trajectory_json)
    out_csv = Path(args.output_csv)
    if not traj_path.exists():
        raise FileNotFoundError(f"Trajectory JSON not found: {traj_path}")

    print("[Stage] Loading trajectories...")
    tracks, meta = load_trajectory_tracks(traj_path)
    thresholds = resolve_thresholds(args, meta)
    if thresholds["coordinate_system"] == "pixel_fallback":
        if thresholds["auto_scaled_for_pixel"]:
            print(
                "[AutoTune] pixel_fallback detected. "
                f"min_y_separation={thresholds['min_y_separation']:.1f}, "
                f"max_speed={thresholds['max_speed_mps']:.1f}, "
                f"cut_step={thresholds['cut_step_meters']:.1f}"
            )
        else:
            print("[Info] pixel_fallback detected. Using user-provided thresholds.")
    far, near, pair_stats = select_best_player_pair(tracks)
    print(
        f"[Pair] far={far.track_id}(median_y={far.median_y:.3f}) "
        f"near={near.track_id}(median_y={near.median_y:.3f}) "
        f"overlap={pair_stats['overlap_seconds']:.2f}s"
    )

    step = float(args.time_step_seconds)
    if step <= 0:
        step = estimate_time_step(far, near)
    t_min = min(float(far.timestamps[0]), float(near.timestamps[0]))
    t_max = max(float(far.timestamps[-1]), float(near.timestamps[-1]))
    timeline = np.arange(t_min, t_max + step * 0.5, step, dtype=np.float32)
    if timeline.size < 3:
        raise RuntimeError("Timeline too short.")
    print(f"[Timeline] step={step:.3f}s points={timeline.size} range=({t_min:.3f}, {t_max:.3f})")

    fx, fy, f_valid = interp_track_on_grid(far, timeline, float(thresholds["interp_max_gap_seconds"]))
    nx, ny, n_valid = interp_track_on_grid(near, timeline, float(thresholds["interp_max_gap_seconds"]))
    f_speed, f_step = compute_speed_and_step(timeline, fx, fy)
    n_speed, n_step = compute_speed_and_step(timeline, nx, ny)

    presence = f_valid & n_valid
    separation = ny - fy
    side_ok = np.isfinite(separation) & (separation >= float(thresholds["min_y_separation"]))
    speed_ok = (
        (np.isnan(f_speed) | (f_speed <= float(thresholds["max_speed_mps"])))
        & (np.isnan(n_speed) | (n_speed <= float(thresholds["max_speed_mps"])))
    )
    valid_mask = presence & side_ok & speed_ok

    # Invalidate around abrupt jumps (likely shot transitions / wrong identity swaps).
    cut_mask = (
        (np.isfinite(f_step) & (f_step > float(thresholds["cut_step_meters"])))
        | (np.isfinite(n_step) & (n_step > float(thresholds["cut_step_meters"])))
    )
    guard_steps = int(round(float(thresholds["cut_guard_seconds"]) / max(step, 1e-6)))
    if guard_steps > 0 and np.any(cut_mask):
        cut_indices = np.where(cut_mask)[0].tolist()
        for idx in cut_indices:
            left = max(0, idx - guard_steps)
            right = min(valid_mask.size, idx + guard_steps + 1)
            valid_mask[left:right] = False

    max_gap_steps = int(round(float(thresholds["max_gap_fill_seconds"]) / max(step, 1e-6)))
    min_seg_steps = max(1, int(round(float(thresholds["min_segment_seconds"]) / max(step, 1e-6))))
    valid_mask = fill_short_false_gaps(valid_mask, max_gap_steps=max_gap_steps)
    valid_mask = remove_short_true_segments(valid_mask, min_steps=min_seg_steps)

    intervals = mask_to_intervals(valid_mask, timeline, step)
    save_intervals_csv(intervals, out_csv)
    valid_ratio = float(np.mean(valid_mask.astype(np.float32)))
    valid_total = sum(end - start for start, end in intervals)
    print(
        f"[Output] {out_csv} intervals={len(intervals)} "
        f"valid_ratio={valid_ratio:.3f} valid_total={valid_total:.2f}s"
    )

    if args.debug_json:
        debug_payload = {
            "trajectory_json": str(traj_path),
            "selected_pair": {"far_track_id": far.track_id, "near_track_id": near.track_id},
            "pair_stats": pair_stats,
            "timeline_step": step,
            "timeline_points": int(timeline.size),
            "total_duration": float(t_max - t_min),
            "valid_ratio": valid_ratio,
            "valid_total_seconds": valid_total,
            "num_intervals": len(intervals),
            "params": {
                "interp_max_gap_seconds": float(thresholds["interp_max_gap_seconds"]),
                "min_y_separation": float(thresholds["min_y_separation"]),
                "max_speed_mps": float(thresholds["max_speed_mps"]),
                "cut_step_meters": float(thresholds["cut_step_meters"]),
                "cut_guard_seconds": float(thresholds["cut_guard_seconds"]),
                "max_gap_fill_seconds": float(thresholds["max_gap_fill_seconds"]),
                "min_segment_seconds": float(thresholds["min_segment_seconds"]),
                "auto_scaled_for_pixel": bool(thresholds["auto_scaled_for_pixel"]),
                "coordinate_system": str(thresholds["coordinate_system"]),
            },
            "meta": meta,
        }
        debug_path = Path(args.debug_json)
        debug_path.parent.mkdir(parents=True, exist_ok=True)
        debug_path.write_text(json.dumps(debug_payload, indent=2), encoding="utf-8")
        print(f"[Output] {debug_path}")

    if args.export_clips:
        if not args.video:
            raise ValueError("--video is required when --export-clips is enabled.")
        video_path = Path(args.video)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise RuntimeError("ffmpeg not found in PATH.")
        clips_dir = Path(args.clips_dir) if args.clips_dir else out_csv.parent / "gameplay_clips"
        clips_dir.mkdir(parents=True, exist_ok=True)
        for idx, (start, end) in enumerate(intervals):
            name = f"gameplay_{idx:03d}_s{start:08.3f}_e{end:08.3f}.mp4"
            out_path = clips_dir / name
            export_interval_clip(
                ffmpeg_bin=ffmpeg_bin,
                video_path=video_path,
                output_path=out_path,
                start_sec=float(start),
                end_sec=float(end),
                mode=args.ffmpeg_mode,
                crf=int(args.ffmpeg_crf),
            )
            print(f"[Clip] {out_path}")


if __name__ == "__main__":
    main()


