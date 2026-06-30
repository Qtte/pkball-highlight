#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Tuple

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Draw all trajectory track IDs (bbox + point trails) on source video for debug."
    )
    p.add_argument("--video", required=True, help="Source video path.")
    p.add_argument("--trajectory-json", required=True, help="Trajectory json path.")
    p.add_argument("--output-video", required=True, help="Output debug video path.")
    p.add_argument("--start-sec", type=float, default=0.0)
    p.add_argument("--duration-sec", type=float, default=0.0, help="<=0 means until end.")
    p.add_argument("--trail-length", type=int, default=60)
    p.add_argument("--line-thickness", type=int, default=2)
    return p.parse_args()


def tid_color(tid: int) -> Tuple[int, int, int]:
    # Stable pseudo-random color by track_id.
    rng = np.random.default_rng(abs(int(tid)) + 2026)
    b = int(rng.integers(30, 256))
    g = int(rng.integers(30, 256))
    r = int(rng.integers(30, 256))
    return (b, g, r)


def load_frame_map(payload: Dict[str, Any]) -> Dict[int, List[Dict[str, Any]]]:
    by_frame: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for traj in payload.get("trajectories") or []:
        tid = int(traj.get("track_id", -1))
        for fr in traj.get("frames") or []:
            fi = int(fr.get("frame_index", -1))
            if fi < 0:
                continue
            row = {
                "track_id": tid,
                "bbox": fr.get("bbox"),
                "pixel_x": fr.get("pixel_x"),
                "pixel_y": fr.get("pixel_y"),
                "det_conf": fr.get("det_conf"),
            }
            by_frame[fi].append(row)
    return by_frame


def draw_debug_video(
    video_path: Path,
    payload: Dict[str, Any],
    output_path: Path,
    start_sec: float,
    duration_sec: float,
    trail_length: int,
    line_thickness: int,
) -> None:
    frame_map = load_frame_map(payload)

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
        raise ValueError("Invalid time range.")

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open writer: {output_path}")

    trails: Dict[int, Deque[Tuple[int, int]]] = {}
    fidx = start_frame
    while fidx < end_frame:
        ok, frame = cap.read()
        if not ok:
            break

        rows = frame_map.get(fidx, [])
        active_ids = []
        for row in rows:
            tid = int(row["track_id"])
            active_ids.append(tid)
            color = tid_color(tid)

            bbox = row.get("bbox")
            if isinstance(bbox, list) and len(bbox) >= 4:
                x1, y1, x2, y2 = [int(round(float(v))) for v in bbox[:4]]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, max(1, int(line_thickness)))

            px = row.get("pixel_x")
            py = row.get("pixel_y")
            if px is not None and py is not None and np.isfinite(float(px)) and np.isfinite(float(py)):
                p = (int(round(float(px))), int(round(float(py))))
                if tid not in trails:
                    trails[tid] = deque(maxlen=max(1, int(trail_length)))
                trails[tid].append(p)

            tr = list(trails.get(tid, []))
            for i in range(1, len(tr)):
                cv2.line(frame, tr[i - 1], tr[i], color, max(1, int(line_thickness)), cv2.LINE_AA)
            if tr:
                cv2.circle(frame, tr[-1], 4, color, -1)

            conf = row.get("det_conf")
            conf_txt = f"{float(conf):.2f}" if conf is not None else "-"
            label = f"id={tid} conf={conf_txt}"
            anchor = tr[-1] if tr else (20, 40)
            cv2.putText(
                frame,
                label,
                (int(anchor[0]) + 6, int(anchor[1]) - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

        t_sec = fidx / max(fps, 1e-6)
        title = f"frame={fidx} t={t_sec:.2f}s active_ids={len(set(active_ids))}"
        cv2.putText(frame, title, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, title, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (235, 235, 235), 2, cv2.LINE_AA)

        writer.write(frame)
        fidx += 1

    writer.release()
    cap.release()


def main() -> None:
    args = parse_args()
    video_path = Path(args.video)
    traj_path = Path(args.trajectory_json)
    out_path = Path(args.output_video)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not traj_path.exists():
        raise FileNotFoundError(f"Trajectory json not found: {traj_path}")

    payload = json.loads(traj_path.read_text(encoding="utf-8"))
    draw_debug_video(
        video_path=video_path,
        payload=payload,
        output_path=out_path,
        start_sec=float(args.start_sec),
        duration_sec=float(args.duration_sec),
        trail_length=int(args.trail_length),
        line_thickness=int(args.line_thickness),
    )
    print(f"output_video={out_path}")


if __name__ == "__main__":
    main()
