#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Refine pose trajectory json with court-aware filtering and quality metrics."
        )
    )
    parser.add_argument("--input-json", required=True, help="Input trajectory2d json.")
    parser.add_argument(
        "--output-json",
        default=None,
        help="Output refined trajectory json. Default: overwrite input.",
    )
    parser.add_argument(
        "--quality-json",
        default=None,
        help="Output quality report json. Default: <output>.quality.json",
    )
    parser.add_argument(
        "--court-width",
        type=float,
        default=6.1,
        help="Fallback court width if missing in input.",
    )
    parser.add_argument(
        "--court-length",
        type=float,
        default=13.41,
        help="Fallback court length if missing in input.",
    )
    parser.add_argument(
        "--court-margin-meters",
        type=float,
        default=0.5,
        help="In-court tolerance margin when coordinate_system is court.",
    )
    parser.add_argument(
        "--drop-outside-court",
        action="store_true",
        help="Drop frame points projected outside court bounds.",
    )
    parser.add_argument(
        "--no-drop-outside-court",
        action="store_false",
        dest="drop_outside_court",
        help="Keep out-of-court points; only report quality stats.",
    )
    parser.set_defaults(drop_outside_court=True)
    parser.add_argument(
        "--kp-presence-thr",
        type=float,
        default=0.2,
        help="Keypoint score threshold for per-frame missing ratio.",
    )
    parser.add_argument(
        "--jump-threshold-mps",
        type=float,
        default=8.0,
        help="Jump threshold when coordinate_system=court.",
    )
    parser.add_argument(
        "--jump-threshold-pps",
        type=float,
        default=420.0,
        help="Jump threshold when coordinate_system=pixel_fallback.",
    )
    parser.add_argument(
        "--frame-step-override",
        type=int,
        default=0,
        help="Optional override for frame_step in metrics. <=0 means use json value or 1.",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=5,
        help="Re-smooth trajectory with moving average window.",
    )
    parser.add_argument(
        "--max-recommended-tracks",
        type=int,
        default=2,
        help="Number of recommended player tracks in report.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Do not write files.")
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
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def inside_court_with_margin(
    world_x: float,
    world_y: float,
    court_width: float,
    court_length: float,
    margin_m: float,
) -> bool:
    margin = float(max(0.0, margin_m))
    return (
        -margin <= float(world_x) <= float(court_width) + margin
        and -margin <= float(world_y) <= float(court_length) + margin
    )


def frame_kp_quality(keypoints_2d: Sequence[Sequence[float]], presence_thr: float) -> tuple[float, float]:
    if not keypoints_2d:
        return 0.0, 1.0
    arr = np.asarray(keypoints_2d, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 3:
        return 0.0, 1.0
    sc = arr[:, 2]
    sc = sc[np.isfinite(sc)]
    if sc.size == 0:
        return 0.0, 1.0
    conf_mean = float(np.mean(sc))
    missing_ratio = float(1.0 - np.mean((sc >= float(presence_thr)).astype(np.float32)))
    return conf_mean, missing_ratio


def compute_track_quality(
    track_id: int,
    frames: Sequence[Dict[str, Any]],
    fps: float,
    frame_step: int,
    coordinate_system: str,
    jump_threshold_mps: float,
    jump_threshold_pps: float,
) -> Dict[str, Any]:
    expected_gap = max(1, int(frame_step))
    if not frames:
        return {
            "track_id": int(track_id),
            "num_points": 0,
            "id_keep_ratio": 0.0,
            "missing_ratio": 1.0,
            "max_missing_streak": 0,
            "foot_midpoint_jump_rate": 0.0,
            "mean_keypoint_conf": 0.0,
            "mean_keypoint_missing_ratio": 1.0,
            "inside_court_ratio": 0.0,
            "world_median_y": 0.0,
            "selection_score": 0.0,
        }

    idx = np.asarray([int(fr["frame_index"]) for fr in frames], dtype=np.int64)
    diffs = np.diff(idx) if idx.size >= 2 else np.zeros((0,), dtype=np.int64)

    if diffs.size > 0:
        median_gap = int(np.median(diffs))
        gap_base = max(expected_gap, median_gap)
    else:
        gap_base = expected_gap

    transitions = int(diffs.size)
    contiguous = int(np.sum(diffs <= gap_base * 2))
    id_keep_ratio = float(contiguous / transitions) if transitions > 0 else 1.0

    missing_total = 0
    max_missing_streak = 0
    for d in diffs.tolist():
        d_int = int(d)
        if d_int <= gap_base:
            continue
        missing_steps = max(0, int(round(d_int / max(gap_base, 1))) - 1)
        missing_total += missing_steps
        max_missing_streak = max(max_missing_streak, missing_steps)

    observed = int(len(frames))
    denom = observed + missing_total
    missing_ratio = float(missing_total / denom) if denom > 0 else 1.0

    xs = np.asarray([float(fr["world_x"]) for fr in frames], dtype=np.float32)
    ys = np.asarray([float(fr["world_y"]) for fr in frames], dtype=np.float32)

    jump_thr = float(jump_threshold_mps if coordinate_system == "court" else jump_threshold_pps)
    dt = float(expected_gap / max(fps, 1e-6))
    jump_count = 0
    speed_count = 0
    for i in range(1, len(frames)):
        if int(idx[i] - idx[i - 1]) != expected_gap:
            continue
        speed = float(np.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]) / max(dt, 1e-6))
        speed_count += 1
        if speed > jump_thr:
            jump_count += 1
    jump_rate = float(jump_count / speed_count) if speed_count > 0 else 0.0

    confs = np.asarray([float(fr.get("keypoint_conf_mean", 0.0)) for fr in frames], dtype=np.float32)
    miss = np.asarray([float(fr.get("keypoint_missing_ratio", 1.0)) for fr in frames], dtype=np.float32)
    inside = np.asarray(
        [1.0 if bool(fr.get("is_inside_court", False)) else 0.0 for fr in frames],
        dtype=np.float32,
    )

    mean_conf = float(np.mean(confs)) if confs.size > 0 else 0.0
    mean_miss = float(np.mean(miss)) if miss.size > 0 else 1.0
    inside_ratio = float(np.mean(inside)) if inside.size > 0 else 0.0

    coverage = float(1.0 - missing_ratio)
    stability = float(1.0 - jump_rate)
    selection_score = float(observed * max(0.1, mean_conf) * coverage * stability * (0.5 + 0.5 * inside_ratio))

    return {
        "track_id": int(track_id),
        "num_points": observed,
        "id_keep_ratio": id_keep_ratio,
        "missing_ratio": missing_ratio,
        "max_missing_streak": int(max_missing_streak),
        "foot_midpoint_jump_rate": jump_rate,
        "mean_keypoint_conf": mean_conf,
        "mean_keypoint_missing_ratio": mean_miss,
        "inside_court_ratio": inside_ratio,
        "world_median_y": float(np.median(ys)) if ys.size > 0 else 0.0,
        "gap_base": int(gap_base),
        "selection_score": selection_score,
    }


def select_recommended_track_ids(
    rows: Sequence[Dict[str, Any]],
    max_tracks: int,
    axis_scale: float,
) -> List[int]:
    k = max(0, int(max_tracks))
    if k == 0 or not rows:
        return []

    ranked = sorted(
        rows,
        key=lambda r: (float(r.get("selection_score", 0.0)), int(r.get("num_points", 0))),
        reverse=True,
    )
    if len(ranked) <= k:
        return [int(r["track_id"]) for r in ranked]

    selected = [int(ranked[0]["track_id"])]
    if k == 1:
        return selected

    y0 = float(ranked[0].get("world_median_y", 0.0))
    scale = max(1e-6, float(axis_scale))

    while len(selected) < k:
        best_id = None
        best_score = -1.0
        for row in ranked:
            tid = int(row["track_id"])
            if tid in selected:
                continue
            base = float(row.get("selection_score", 0.0))
            sep = abs(float(row.get("world_median_y", 0.0)) - y0) / scale
            score = base * (1.0 + 0.6 * min(1.0, sep))
            if score > best_score:
                best_score = score
                best_id = tid
        if best_id is None:
            break
        selected.append(int(best_id))

    return selected


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_json)
    if not input_path.exists():
        raise FileNotFoundError(f"input json not found: {input_path}")

    output_path = Path(args.output_json) if args.output_json else input_path
    quality_path = (
        Path(args.quality_json)
        if args.quality_json
        else output_path.with_suffix(".quality.json")
    )

    payload = json.loads(input_path.read_text(encoding="utf-8"))
    trajectories = payload.get("trajectories")
    if not isinstance(trajectories, list):
        raise ValueError("input json must contain trajectories list")

    fps = float(payload.get("fps", 30.0) or 30.0)
    frame_step = int(args.frame_step_override if args.frame_step_override > 0 else payload.get("frame_step", 1) or 1)
    coordinate_system = str(payload.get("coordinate_system", "pixel_fallback"))
    court_width = float(payload.get("court_width", args.court_width) or args.court_width)
    court_length = float(payload.get("court_length", args.court_length) or args.court_length)
    img_h = int(payload.get("image_height", 1080) or 1080)

    dropped_outside = 0
    total_points_before = 0
    total_points_after = 0

    new_trajs: List[Dict[str, Any]] = []
    track_quality: List[Dict[str, Any]] = []

    for traj in trajectories:
        track_id = int(traj.get("track_id", -1))
        frames = traj.get("frames") or []
        frames = sorted(frames, key=lambda fr: int(fr.get("frame_index", 0)))

        kept: List[Dict[str, Any]] = []
        total_points_before += len(frames)

        for fr in frames:
            kp_conf_mean, kp_missing_ratio = frame_kp_quality(
                keypoints_2d=fr.get("keypoints_2d") or [],
                presence_thr=float(args.kp_presence_thr),
            )
            fr["keypoint_conf_mean"] = float(kp_conf_mean)
            fr["keypoint_missing_ratio"] = float(kp_missing_ratio)

            is_inside = True
            if coordinate_system == "court":
                is_inside = inside_court_with_margin(
                    world_x=float(fr.get("world_x", 0.0)),
                    world_y=float(fr.get("world_y", 0.0)),
                    court_width=court_width,
                    court_length=court_length,
                    margin_m=float(args.court_margin_meters),
                )
            fr["is_inside_court"] = bool(is_inside)

            if coordinate_system == "court" and bool(args.drop_outside_court) and not is_inside:
                dropped_outside += 1
                continue

            kept.append(fr)

        if not kept:
            continue

        xs = np.asarray([float(fr.get("world_x", 0.0)) for fr in kept], dtype=np.float32)
        ys = np.asarray([float(fr.get("world_y", 0.0)) for fr in kept], dtype=np.float32)
        sx = moving_average(xs, int(args.smooth_window))
        sy = moving_average(ys, int(args.smooth_window))
        for i, fr in enumerate(kept):
            fr["smoothed_x"] = float(sx[i])
            fr["smoothed_y"] = float(sy[i])

        new_trajs.append({"track_id": track_id, "frames": kept})
        total_points_after += len(kept)

        tq = compute_track_quality(
            track_id=track_id,
            frames=kept,
            fps=fps,
            frame_step=frame_step,
            coordinate_system=coordinate_system,
            jump_threshold_mps=float(args.jump_threshold_mps),
            jump_threshold_pps=float(args.jump_threshold_pps),
        )
        track_quality.append(tq)

    axis_scale = float(court_length if coordinate_system == "court" else max(img_h, 1))
    recommended_ids = select_recommended_track_ids(
        rows=track_quality,
        max_tracks=int(args.max_recommended_tracks),
        axis_scale=axis_scale,
    )

    quality_payload = {
        "input_json": str(input_path),
        "output_json": str(output_path),
        "coordinate_system": coordinate_system,
        "fps": float(fps),
        "frame_step": int(frame_step),
        "court_width": float(court_width),
        "court_length": float(court_length),
        "drop_outside_court": bool(args.drop_outside_court),
        "court_margin_meters": float(args.court_margin_meters),
        "kp_presence_thr": float(args.kp_presence_thr),
        "jump_threshold_mps": float(args.jump_threshold_mps),
        "jump_threshold_pps": float(args.jump_threshold_pps),
        "max_recommended_tracks": int(args.max_recommended_tracks),
        "tracks_before": int(len(trajectories)),
        "tracks_after": int(len(new_trajs)),
        "points_before": int(total_points_before),
        "points_after": int(total_points_after),
        "dropped_outside_court": int(dropped_outside),
        "recommended_player_track_ids": [int(x) for x in recommended_ids],
        "track_quality": track_quality,
    }

    payload["trajectories"] = new_trajs
    payload["frame_step"] = int(frame_step)
    payload["robustness_params"] = {
        "drop_outside_court": bool(args.drop_outside_court),
        "court_margin_meters": float(args.court_margin_meters),
        "kp_presence_thr": float(args.kp_presence_thr),
        "jump_threshold_mps": float(args.jump_threshold_mps),
        "jump_threshold_pps": float(args.jump_threshold_pps),
        "max_recommended_tracks": int(args.max_recommended_tracks),
        "smooth_window": int(args.smooth_window),
    }
    payload["recommended_player_track_ids"] = [int(x) for x in recommended_ids]
    payload["quality_report_json"] = str(quality_path)
    payload["track_quality"] = track_quality

    foot_stats = payload.get("footpoint_stats")
    if isinstance(foot_stats, dict):
        foot_stats["rejected_outside_court"] = int(dropped_outside)

    if not args.dry_run:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        quality_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        quality_path.write_text(json.dumps(quality_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"input={input_path}")
    print(f"output={output_path}")
    print(f"quality={quality_path}")
    print(
        f"tracks {len(trajectories)} -> {len(new_trajs)} | "
        f"points {total_points_before} -> {total_points_after} | dropped_outside={dropped_outside}"
    )
    print(f"recommended_player_track_ids={recommended_ids}")


if __name__ == "__main__":
    main()
