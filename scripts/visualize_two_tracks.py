#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize one or two selected tracks on source video and court top view."
    )
    parser.add_argument("--video", required=True, help="Source video path.")
    parser.add_argument("--trajectory-json", required=True, help="Refined trajectory json path.")
    parser.add_argument(
        "--track-ids",
        default="",
        help="Comma-separated track ids, e.g. 0,2. Empty means auto from recommended_player_track_ids.",
    )
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument("--duration-sec", type=float, default=60.0)
    parser.add_argument("--trail-length", type=int, default=120, help="Trail length in rendered frames.")
    parser.add_argument(
        "--output-video",
        default="",
        help="Output preview mp4 path. Default: trajectory json stem + .tracks_preview.mp4",
    )
    parser.add_argument(
        "--output-court-png",
        default="",
        help="Output court top-view png. Default: trajectory json stem + .tracks_court.png",
    )
    parser.add_argument(
        "--line-thickness",
        type=int,
        default=2,
        help="Line thickness for trail and court plot.",
    )
    parser.add_argument(
        "--reset-gap-frames",
        type=int,
        default=30,
        help="Clear trail if current sample frame jumps by more than this gap.",
    )
    parser.add_argument(
        "--reset-on-round-change",
        action="store_true",
        help="Clear trail when frame metadata round_id changes (if available).",
    )
    parser.add_argument(
        "--no-reset-on-round-change",
        action="store_false",
        dest="reset_on_round_change",
        help="Do not clear trail when round_id changes.",
    )
    parser.set_defaults(reset_on_round_change=True)
    parser.add_argument(
        "--max-sample-points",
        type=int,
        default=8000,
        help="Max points per track for court plot.",
    )
    return parser.parse_args()


def parse_track_ids(track_ids_text: str) -> List[int]:
    text = str(track_ids_text or "").strip()
    if not text:
        return []
    out: List[int] = []
    for part in text.split(","):
        p = part.strip()
        if not p:
            continue
        out.append(int(p))
    return out


def select_track_ids(payload: Dict[str, Any], explicit_ids: Sequence[int]) -> List[int]:
    if explicit_ids:
        ids = [int(x) for x in explicit_ids[:2]]
        if not ids:
            raise ValueError("No valid track ids provided.")
        return ids

    rec = payload.get("recommended_player_track_ids")
    if isinstance(rec, list) and len(rec) >= 1:
        ids = [int(x) for x in rec[:2]]
        if ids:
            return ids

    trajs = payload.get("trajectories") or []
    ranked = sorted(
        trajs,
        key=lambda t: len((t or {}).get("frames") or []),
        reverse=True,
    )
    ids = [int(t.get("track_id", -1)) for t in ranked[:2] if t.get("track_id") is not None]
    if len(ids) < 1:
        raise ValueError("Cannot auto-select tracks from trajectory json.")
    return ids


def build_track_maps(
    payload: Dict[str, Any],
    selected_ids: Sequence[int],
) -> Dict[int, List[Dict[str, Any]]]:
    id_set = {int(x) for x in selected_ids}
    out: Dict[int, List[Dict[str, Any]]] = {int(x): [] for x in selected_ids}
    for traj in payload.get("trajectories") or []:
        tid = int(traj.get("track_id", -1))
        if tid not in id_set:
            continue
        frames = sorted(traj.get("frames") or [], key=lambda fr: int(fr.get("frame_index", 0)))
        out[tid] = frames
    for tid in selected_ids:
        if not out.get(int(tid)):
            raise ValueError(f"Selected track_id={tid} has no frames.")
    return out


def sample_indices(n: int, max_points: int) -> np.ndarray:
    if n <= 0:
        return np.zeros((0,), dtype=np.int32)
    if n <= max_points:
        return np.arange(n, dtype=np.int32)
    return np.linspace(0, n - 1, num=max_points, dtype=np.int32)


def draw_court_plot(
    output_png: Path,
    payload: Dict[str, Any],
    track_frames: Dict[int, List[Dict[str, Any]]],
    selected_ids: Sequence[int],
    colors: Dict[int, Tuple[int, int, int]],
    line_thickness: int,
    max_sample_points: int,
) -> None:
    court_w = float(payload.get("court_width", 6.1) or 6.1)
    court_l = float(payload.get("court_length", 13.41) or 13.41)

    margin = 60
    scale = 70.0
    width = int(court_w * scale + margin * 2)
    height = int(court_l * scale + margin * 2)

    canvas = np.full((height, width, 3), 245, dtype=np.uint8)

    def world_to_canvas(x: float, y: float) -> Tuple[int, int]:
        px = int(margin + x * scale)
        py = int(height - (margin + y * scale))
        return px, py

    # Court boundary
    p1 = world_to_canvas(0.0, 0.0)
    p2 = world_to_canvas(court_w, 0.0)
    p3 = world_to_canvas(court_w, court_l)
    p4 = world_to_canvas(0.0, court_l)
    cv2.line(canvas, p1, p2, (40, 40, 40), 2)
    cv2.line(canvas, p2, p3, (40, 40, 40), 2)
    cv2.line(canvas, p3, p4, (40, 40, 40), 2)
    cv2.line(canvas, p4, p1, (40, 40, 40), 2)

    # Net line
    net_a = world_to_canvas(0.0, court_l / 2.0)
    net_b = world_to_canvas(court_w, court_l / 2.0)
    cv2.line(canvas, net_a, net_b, (80, 80, 80), 2)

    for tid in selected_ids:
        frames = track_frames[int(tid)]
        # Prefer smoothed point if present
        pts_world = []
        for fr in frames:
            x = fr.get("smoothed_x", fr.get("world_x"))
            y = fr.get("smoothed_y", fr.get("world_y"))
            if x is None or y is None:
                continue
            if not np.isfinite(float(x)) or not np.isfinite(float(y)):
                continue
            pts_world.append((float(x), float(y)))

        if not pts_world:
            continue

        idx = sample_indices(len(pts_world), int(max_sample_points))
        sampled = [pts_world[int(i)] for i in idx.tolist()]
        pts = [world_to_canvas(x, y) for x, y in sampled]
        color = colors[int(tid)]

        for i in range(1, len(pts)):
            cv2.line(canvas, pts[i - 1], pts[i], color, int(max(1, line_thickness)))

        cv2.circle(canvas, pts[0], 5, (0, 0, 0), -1)
        cv2.circle(canvas, pts[-1], 6, color, -1)

        label_pos = pts[-1]
        cv2.putText(
            canvas,
            f"track {tid}",
            (label_pos[0] + 8, label_pos[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        canvas,
        "Court Top View (smoothed world trajectory)",
        (18, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )

    output_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_png), canvas)


def draw_video_preview(
    video_path: Path,
    output_video: Path,
    payload: Dict[str, Any],
    track_frames: Dict[int, List[Dict[str, Any]]],
    selected_ids: Sequence[int],
    colors: Dict[int, Tuple[int, int, int]],
    start_sec: float,
    duration_sec: float,
    trail_length: int,
    line_thickness: int,
    reset_gap_frames: int,
    reset_on_round_change: bool,
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or payload.get("fps") or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    start_frame = max(0, int(round(float(start_sec) * fps)))
    if duration_sec <= 0:
        end_frame = total_frames
    else:
        end_frame = min(total_frames, int(round((float(start_sec) + float(duration_sec)) * fps)))
    if end_frame <= start_frame:
        raise ValueError("Invalid time range for preview.")

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    output_video.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_video), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open writer: {output_video}")

    # Build pointer for each track
    pointers: Dict[int, int] = {int(t): 0 for t in selected_ids}
    trails: Dict[int, deque] = {int(t): deque(maxlen=max(1, int(trail_length))) for t in selected_ids}
    last_seen_frame: Dict[int, Optional[int]] = {int(t): None for t in selected_ids}
    last_seen_round: Dict[int, Optional[int]] = {int(t): None for t in selected_ids}

    current_frame = start_frame
    while current_frame < end_frame:
        ok, frame = cap.read()
        if not ok:
            break

        for tid in selected_ids:
            tid_i = int(tid)
            frames = track_frames[tid_i]
            ptr = pointers[tid_i]

            # Advance pointer to latest sample <= current frame
            while ptr < len(frames) and int(frames[ptr].get("frame_index", -1)) <= current_frame:
                fr = frames[ptr]
                fi = int(fr.get("frame_index", -1))
                rid_val = fr.get("round_id")
                rid = int(rid_val) if rid_val is not None else None

                prev_fi = last_seen_frame.get(tid_i)
                prev_rid = last_seen_round.get(tid_i)

                if int(reset_gap_frames) > 0 and prev_fi is not None and fi - int(prev_fi) > int(reset_gap_frames):
                    trails[tid_i].clear()
                if bool(reset_on_round_change) and prev_rid is not None and rid is not None and int(prev_rid) != int(rid):
                    trails[tid_i].clear()

                px = fr.get("pixel_x")
                py = fr.get("pixel_y")
                if px is not None and py is not None and np.isfinite(float(px)) and np.isfinite(float(py)):
                    trails[tid_i].append((int(round(float(px))), int(round(float(py)))))
                    last_seen_frame[tid_i] = int(fi)
                    last_seen_round[tid_i] = rid
                ptr += 1
            pointers[tid_i] = ptr

            prev_fi_now = last_seen_frame.get(tid_i)
            if int(reset_gap_frames) > 0 and prev_fi_now is not None and int(current_frame) - int(prev_fi_now) > int(reset_gap_frames):
                trails[tid_i].clear()

            pts = list(trails[tid_i])
            color = colors[tid_i]
            for i in range(1, len(pts)):
                cv2.line(frame, pts[i - 1], pts[i], color, int(max(1, line_thickness)), cv2.LINE_AA)
            if pts:
                cv2.circle(frame, pts[-1], 6, color, -1)
                cv2.putText(
                    frame,
                    f"track {tid_i}",
                    (pts[-1][0] + 8, pts[-1][1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                    cv2.LINE_AA,
                )

        t_sec = current_frame / max(fps, 1e-6)
        cv2.putText(
            frame,
            f"t={t_sec:7.2f}s  tracks={','.join(str(x) for x in selected_ids)}",
            (24, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (10, 10, 10),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"t={t_sec:7.2f}s  tracks={','.join(str(x) for x in selected_ids)}",
            (24, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )

        writer.write(frame)
        current_frame += 1

    writer.release()
    cap.release()


def main() -> None:
    args = parse_args()

    video_path = Path(args.video)
    traj_path = Path(args.trajectory_json)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not traj_path.exists():
        raise FileNotFoundError(f"Trajectory json not found: {traj_path}")

    payload = json.loads(traj_path.read_text(encoding="utf-8"))

    explicit_ids = parse_track_ids(args.track_ids)
    selected_ids = select_track_ids(payload, explicit_ids)
    if len(selected_ids) < 1:
        raise ValueError(f"Need at least 1 track, got: {selected_ids}")

    track_frames = build_track_maps(payload, selected_ids)

    stem = traj_path.stem
    output_video = (
        Path(args.output_video)
        if args.output_video
        else traj_path.with_name(f"{stem}.tracks_preview.mp4")
    )
    output_png = (
        Path(args.output_court_png)
        if args.output_court_png
        else traj_path.with_name(f"{stem}.tracks_court.png")
    )

    palette = [(42, 125, 255), (80, 220, 90)]
    colors = {int(tid): palette[i % len(palette)] for i, tid in enumerate(selected_ids)}

    draw_video_preview(
        video_path=video_path,
        output_video=output_video,
        payload=payload,
        track_frames=track_frames,
        selected_ids=selected_ids,
        colors=colors,
        start_sec=float(args.start_sec),
        duration_sec=float(args.duration_sec),
        trail_length=int(args.trail_length),
        line_thickness=int(args.line_thickness),
        reset_gap_frames=int(args.reset_gap_frames),
        reset_on_round_change=bool(args.reset_on_round_change),
    )

    draw_court_plot(
        output_png=output_png,
        payload=payload,
        track_frames=track_frames,
        selected_ids=selected_ids,
        colors=colors,
        line_thickness=int(args.line_thickness),
        max_sample_points=int(args.max_sample_points),
    )

    print(f"selected_track_ids={selected_ids}")
    print(f"output_video={output_video}")
    print(f"output_court_png={output_png}")


if __name__ == "__main__":
    main()
