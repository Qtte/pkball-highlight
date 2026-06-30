
#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Reset and rebuild near/far player tracks by round boundaries to avoid "
            "cross-round trajectory jumps."
        )
    )
    p.add_argument("--input-json", required=True, help="Input trajectory json.")
    p.add_argument("--output-json", default=None, help="Output json path.")
    p.add_argument("--quality-json", default=None, help="Output quality json path.")

    p.add_argument("--rounds-json", default=None, help="Rounds json path with start/end seconds.")
    p.add_argument(
        "--round-durations",
        default="",
        help="Comma-separated durations in seconds for concat videos, e.g. 8.333,5.7,2.533",
    )

    p.add_argument("--frame-step-override", type=int, default=0)
    p.add_argument("--court-width", type=float, default=6.1)
    p.add_argument("--court-length", type=float, default=13.41)
    p.add_argument("--court-margin-meters", type=float, default=0.5)
    p.add_argument("--scene-margin-meters", type=float, default=2.5)
    p.add_argument("--main-view-score-thr", type=float, default=0.45)
    p.add_argument("--role-net-margin-meters", type=float, default=1.0)

    p.add_argument("--max-recommended-tracks", type=int, default=2)
    p.add_argument("--max-gap-frames", type=int, default=12)
    p.add_argument(
        "--max-edge-fill-frames",
        type=int,
        default=120,
        help="Backfill head/tail missing role frames when first/last valid point is within this gap.",
    )
    p.add_argument("--smooth-window", type=int, default=5)

    p.add_argument("--jump-threshold-mps", type=float, default=8.0)
    p.add_argument("--jump-threshold-pps", type=float, default=420.0)

    p.add_argument(
        "--min-inside-court-ratio",
        type=float,
        default=0.15,
        help="Minimum inside-court ratio used by track selection scoring.",
    )
    p.add_argument(
        "--min-motion-span-court",
        type=float,
        default=0.9,
        help="Reference motion span (meters) for court-coordinate track selection.",
    )
    p.add_argument(
        "--min-motion-span-pixel",
        type=float,
        default=80.0,
        help="Reference motion span (pixels) for pixel-coordinate track selection.",
    )

    p.add_argument("--export-player-timeline", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, float(x))))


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


def inside_court(x: float, y: float, court_w: float, court_l: float, margin: float) -> bool:
    m = float(max(0.0, margin))
    return -m <= float(x) <= float(court_w) + m and -m <= float(y) <= float(court_l) + m


def speed_threshold(coordinate_system: str, jump_threshold_mps: float, jump_threshold_pps: float) -> float:
    return float(jump_threshold_mps if coordinate_system == "court" else jump_threshold_pps)


def parse_round_durations(text: str) -> List[float]:
    raw = str(text or "").strip()
    if not raw:
        return []
    out: List[float] = []
    for part in raw.split(","):
        v = float(part.strip())
        if v <= 0:
            continue
        out.append(v)
    return out


def extract_round_list(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        for key in ["rounds", "rallies", "items", "data"]:
            v = payload.get(key)
            if isinstance(v, list):
                return [x for x in v if isinstance(x, dict)]
    raise ValueError("Unsupported rounds json format.")


def load_rounds(
    rounds_json: Optional[str],
    round_durations: Sequence[float],
    video_duration: float,
) -> List[Dict[str, float]]:
    rounds: List[Dict[str, float]] = []

    if round_durations:
        t0 = 0.0
        for idx, d in enumerate(round_durations, start=1):
            t1 = t0 + float(d)
            rounds.append(
                {
                    "round_id": float(idx),
                    "start_seconds": float(t0),
                    "end_seconds": float(t1),
                    "duration_seconds": float(d),
                }
            )
            t0 = t1
        return rounds

    if rounds_json:
        p = Path(rounds_json)
        if not p.exists():
            raise FileNotFoundError(f"rounds json not found: {p}")
        # Accept both plain UTF-8 and UTF-8 with BOM.
        payload = json.loads(p.read_text(encoding="utf-8-sig"))
        lst = extract_round_list(payload)

        tmp: List[Dict[str, float]] = []
        for i, row in enumerate(lst, start=1):
            rid = float(row.get("round_id", i))
            s = row.get("start_seconds", row.get("start_time", row.get("start", None)))
            e = row.get("end_seconds", row.get("end_time", row.get("end", None)))
            d = row.get("duration_seconds", None)
            if s is None or e is None:
                if d is None:
                    continue
                s = 0.0
                e = float(d)
            tmp.append(
                {
                    "round_id": float(rid),
                    "start_seconds": float(s),
                    "end_seconds": float(e),
                    "duration_seconds": float(d if d is not None else (float(e) - float(s))),
                }
            )

        if not tmp:
            raise ValueError("No valid rounds found in rounds json.")

        max_end = max(float(r["end_seconds"]) for r in tmp)
        if max_end > float(video_duration) * 1.2:
            # Rounds likely come from source full video; convert by cumulative duration for concat video.
            t0 = 0.0
            conv: List[Dict[str, float]] = []
            for i, r in enumerate(tmp, start=1):
                dur = float(r.get("duration_seconds", r["end_seconds"] - r["start_seconds"]))
                if dur <= 0:
                    continue
                t1 = t0 + dur
                conv.append(
                    {
                        "round_id": float(r.get("round_id", i)),
                        "start_seconds": float(t0),
                        "end_seconds": float(t1),
                        "duration_seconds": float(dur),
                    }
                )
                t0 = t1
            return conv

        tmp.sort(key=lambda x: float(x["start_seconds"]))
        return tmp

    raise ValueError("Please provide --round-durations or --rounds-json.")

def normalize_track_frame(
    fr: Dict[str, Any],
    coordinate_system: str,
    court_width: float,
    court_length: float,
    court_margin_meters: float,
    scene_margin_meters: float,
) -> Dict[str, Any]:
    out = dict(fr)
    out["world_x"] = float(out.get("world_x", 0.0))
    out["world_y"] = float(out.get("world_y", 0.0))

    if out.get("pixel_x") is not None:
        out["pixel_x"] = float(out.get("pixel_x"))
    if out.get("pixel_y") is not None:
        out["pixel_y"] = float(out.get("pixel_y"))

    if "track_quality" not in out:
        det_conf = float(out.get("det_conf", 0.5))
        out["track_quality"] = float(clamp01(0.25 + 0.75 * det_conf))
    else:
        out["track_quality"] = float(clamp01(float(out.get("track_quality", 0.0))))

    if coordinate_system == "court":
        out["is_inside_court"] = bool(
            inside_court(
                x=float(out["world_x"]),
                y=float(out["world_y"]),
                court_w=float(court_width),
                court_l=float(court_length),
                margin=float(court_margin_meters),
            )
        )
        out["is_inside_scene"] = bool(
            inside_court(
                x=float(out["world_x"]),
                y=float(out["world_y"]),
                court_w=float(court_width),
                court_l=float(court_length),
                margin=float(scene_margin_meters),
            )
        )
    else:
        out["is_inside_court"] = True
        out["is_inside_scene"] = True

    return out


def score_track_in_round(
    track_id: int,
    frames: Sequence[Dict[str, Any]],
    fps: float,
    coordinate_system: str,
    jump_threshold_mps: float,
    jump_threshold_pps: float,
    min_inside_court_ratio: float,
    min_motion_span_court: float,
    min_motion_span_pixel: float,
) -> Dict[str, Any]:
    if not frames:
        return {
            "track_id": int(track_id),
            "num_points": 0,
            "inside_scene_ratio": 0.0,
            "inside_court_ratio": 0.0,
            "motion_span": 0.0,
            "jump_rate": 1.0,
            "mean_track_quality": 0.0,
            "world_median_y": 0.0,
            "selection_score": 0.0,
        }

    idx = np.asarray([int(fr.get("frame_index", 0)) for fr in frames], dtype=np.int64)
    xs = np.asarray([float(fr.get("world_x", 0.0)) for fr in frames], dtype=np.float32)
    ys = np.asarray([float(fr.get("world_y", 0.0)) for fr in frames], dtype=np.float32)

    in_scene = np.asarray([1.0 if bool(fr.get("is_inside_scene", False)) else 0.0 for fr in frames], dtype=np.float32)
    in_court = np.asarray([1.0 if bool(fr.get("is_inside_court", False)) else 0.0 for fr in frames], dtype=np.float32)
    tq = np.asarray([float(fr.get("track_quality", 0.0)) for fr in frames], dtype=np.float32)

    thr = speed_threshold(coordinate_system, jump_threshold_mps, jump_threshold_pps)
    jumps = 0
    cnt = 0
    for i in range(1, len(frames)):
        gap = int(idx[i] - idx[i - 1])
        if gap <= 0:
            continue
        dt = float(gap / max(fps, 1e-6))
        speed = float(np.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]) / max(dt, 1e-6))
        cnt += 1
        if speed > thr:
            jumps += 1
    jump_rate = float(jumps / cnt) if cnt > 0 else 0.0

    n = int(len(frames))
    inside_scene_ratio = float(np.mean(in_scene)) if in_scene.size > 0 else 0.0
    inside_court_ratio = float(np.mean(in_court)) if in_court.size > 0 else 0.0
    mean_q = float(np.mean(tq)) if tq.size > 0 else 0.0

    span_x = float(np.percentile(xs, 95) - np.percentile(xs, 5)) if xs.size > 0 else 0.0
    span_y = float(np.percentile(ys, 95) - np.percentile(ys, 5)) if ys.size > 0 else 0.0
    motion_span = float(max(span_x, span_y))

    motion_ref = float(min_motion_span_court if coordinate_system == "court" else min_motion_span_pixel)
    motion_norm = clamp01(motion_span / max(motion_ref, 1e-6))

    inside_gate = clamp01((inside_court_ratio - float(min_inside_court_ratio)) / max(1.0 - float(min_inside_court_ratio), 1e-6))

    score = float(
        n
        * (0.1 + 0.9 * inside_gate)
        * (0.2 + 0.8 * motion_norm)
        * (1.0 - jump_rate)
        * max(0.1, mean_q)
    )

    return {
        "track_id": int(track_id),
        "num_points": n,
        "inside_scene_ratio": inside_scene_ratio,
        "inside_court_ratio": inside_court_ratio,
        "motion_span": motion_span,
        "jump_rate": jump_rate,
        "mean_track_quality": mean_q,
        "world_median_y": float(np.median(ys)) if ys.size > 0 else 0.0,
        "selection_score": score,
    }


def pick_two_tracks(
    candidates: Sequence[Dict[str, Any]],
    k: int,
    axis_scale: float,
    coordinate_system: str,
    court_length: float,
    role_net_margin_meters: float,
) -> List[int]:
    kk = max(0, int(k))
    if kk == 0 or not candidates:
        return []

    ranked = sorted(
        candidates,
        key=lambda r: (float(r.get("selection_score", 0.0)), int(r.get("num_points", 0))),
        reverse=True,
    )
    if len(ranked) <= kk:
        return [int(r["track_id"]) for r in ranked]

    if kk >= 2 and str(coordinate_system) == "court":
        net_y = float(court_length) * 0.5
        role_margin = max(0.0, float(role_net_margin_meters))

        near_pool = [r for r in ranked if float(r.get("world_median_y", 0.0)) >= net_y + role_margin]
        far_pool = [r for r in ranked if float(r.get("world_median_y", 0.0)) <= net_y - role_margin]
        if near_pool and far_pool:
            near_best = near_pool[0]
            far_best = far_pool[0]
            out = [int(near_best["track_id"]), int(far_best["track_id"])]
            if kk <= 2:
                return out[:kk]
            used = set(out)
            for row in ranked:
                tid = int(row["track_id"])
                if tid in used:
                    continue
                out.append(tid)
                used.add(tid)
                if len(out) >= kk:
                    break
            return out

    selected = [int(ranked[0]["track_id"])]
    if kk == 1:
        return selected

    y0 = float(ranked[0].get("world_median_y", 0.0))
    scale = max(1e-6, float(axis_scale))

    while len(selected) < kk:
        best_id = None
        best_score = -1.0
        for row in ranked:
            tid = int(row["track_id"])
            if tid in selected:
                continue
            base = float(row.get("selection_score", 0.0))
            sep = abs(float(row.get("world_median_y", 0.0)) - y0) / scale
            score = float(base * (1.0 + 0.7 * min(1.0, sep)))
            if score > best_score:
                best_score = score
                best_id = tid
        if best_id is None:
            break
        selected.append(int(best_id))

    return selected


def role_entry(track_id: int, fr: Dict[str, Any], source: Optional[str] = None, quality: Optional[float] = None) -> Dict[str, Any]:
    return {
        "track_id": int(track_id),
        "valid": True,
        "source": str(source if source is not None else fr.get("source", "det")),
        "track_quality": float(clamp01(quality if quality is not None else float(fr.get("track_quality", 0.0)))),
        "world_x": float(fr.get("world_x", 0.0)),
        "world_y": float(fr.get("world_y", 0.0)),
        "pixel_x": None if fr.get("pixel_x") is None else float(fr.get("pixel_x")),
        "pixel_y": None if fr.get("pixel_y") is None else float(fr.get("pixel_y")),
        "smoothed_x": None if fr.get("smoothed_x") is None else float(fr.get("smoothed_x")),
        "smoothed_y": None if fr.get("smoothed_y") is None else float(fr.get("smoothed_y")),
        "is_inside_court": bool(fr.get("is_inside_court", True)),
        "is_inside_scene": bool(fr.get("is_inside_scene", True)),
    }

def build_round_timeline(
    round_id: int,
    start_frame: int,
    end_frame: int,
    frame_step: int,
    fps: float,
    selected_ids: Sequence[int],
    id_to_frame_map: Dict[int, Dict[int, Dict[str, Any]]],
    coordinate_system: str,
    court_width: float,
    court_length: float,
    scene_margin_meters: float,
    main_view_score_thr: float,
    role_net_margin_meters: float,
) -> List[Dict[str, Any]]:
    step = max(1, int(frame_step))
    net_y = float(court_length) * 0.5

    timeline: List[Dict[str, Any]] = []
    for fi in range(int(start_frame), int(end_frame) + 1, step):
        obs: List[Tuple[int, Dict[str, Any]]] = []
        for tid in selected_ids[:2]:
            fr = id_to_frame_map.get(int(tid), {}).get(int(fi))
            if fr is None:
                continue
            if coordinate_system == "court" and (not bool(fr.get("is_inside_court", False))):
                continue
            obs.append((int(tid), fr))

        if coordinate_system == "court":
            inside_scene = int(sum(1 for _, fr in obs if bool(fr.get("is_inside_scene", False))))
            presence_score = float(min(len(obs), 2) / 2.0)
            inside_score = float(inside_scene / max(len(obs), 1)) if obs else 0.0
            homography_validity = clamp01(0.5 * presence_score + 0.5 * inside_score)
        else:
            homography_validity = float(min(len(obs), 2) / 2.0)
        main_view_valid = bool(homography_validity >= float(main_view_score_thr))

        near = None
        far = None
        if main_view_valid:
            if len(obs) >= 2:
                sorted_obs = sorted(obs, key=lambda x: float(x[1].get("world_y", 0.0)))
                far = role_entry(track_id=int(sorted_obs[0][0]), fr=sorted_obs[0][1])
                near = role_entry(track_id=int(sorted_obs[-1][0]), fr=sorted_obs[-1][1])
            elif len(obs) == 1:
                tid, fr = obs[0]
                if coordinate_system == "court":
                    yy = float(fr.get("world_y", 0.0))
                    if yy >= net_y + float(role_net_margin_meters):
                        near = role_entry(track_id=int(tid), fr=fr)
                    elif yy <= net_y - float(role_net_margin_meters):
                        far = role_entry(track_id=int(tid), fr=fr)
                else:
                    yy = float(fr.get("pixel_y", 0.0) or 0.0)
                    if yy >= 0:
                        near = role_entry(track_id=int(tid), fr=fr)

        timeline.append(
            {
                "round_id": int(round_id),
                "frame_index": int(fi),
                "timestamp": float(fi / max(fps, 1e-6)),
                "main_view_valid": bool(main_view_valid),
                "homography_validity": float(homography_validity),
                "near": near,
                "far": far,
            }
        )

    return timeline


def interpolate_role_gaps(
    timeline: List[Dict[str, Any]],
    role_key: str,
    fps: float,
    frame_step: int,
    max_gap_frames: int,
) -> int:
    idx_to_i = {int(row["frame_index"]): i for i, row in enumerate(timeline)}
    step = max(1, int(frame_step))
    max_gap = max(0, int(max_gap_frames)) * step

    valid_idx = [
        int(row["frame_index"])
        for row in timeline
        if isinstance(row.get(role_key), dict) and bool(row[role_key].get("valid", False))
    ]
    valid_idx.sort()

    interp_count = 0
    for i0, i1 in zip(valid_idx[:-1], valid_idx[1:]):
        gap = int(i1 - i0)
        if gap <= step or gap > max_gap:
            continue

        left = timeline[idx_to_i[i0]][role_key]
        right = timeline[idx_to_i[i1]][role_key]

        fi = i0 + step
        while fi < i1:
            row = timeline[idx_to_i[fi]]
            if row.get(role_key) is None and bool(row.get("main_view_valid", True)):
                alpha = float((fi - i0) / max(gap, 1))
                wx = float(left["world_x"] + alpha * (right["world_x"] - left["world_x"]))
                wy = float(left["world_y"] + alpha * (right["world_y"] - left["world_y"]))

                px = None
                py = None
                if left.get("pixel_x") is not None and right.get("pixel_x") is not None:
                    px = float(left["pixel_x"] + alpha * (right["pixel_x"] - left["pixel_x"]))
                if left.get("pixel_y") is not None and right.get("pixel_y") is not None:
                    py = float(left["pixel_y"] + alpha * (right["pixel_y"] - left["pixel_y"]))

                q = clamp01(0.5 * (float(left.get("track_quality", 0.5)) + float(right.get("track_quality", 0.5))) * 0.85)
                tid = int(left.get("track_id", -1)) if int(left.get("track_id", -1)) == int(right.get("track_id", -2)) else -1

                row[role_key] = {
                    "track_id": int(tid),
                    "valid": True,
                    "source": "interp_role",
                    "track_quality": float(q),
                    "world_x": wx,
                    "world_y": wy,
                    "pixel_x": px,
                    "pixel_y": py,
                    "smoothed_x": wx,
                    "smoothed_y": wy,
                    "is_inside_court": bool(left.get("is_inside_court", True) and right.get("is_inside_court", True)),
                    "is_inside_scene": bool(left.get("is_inside_scene", True) and right.get("is_inside_scene", True)),
                }
                interp_count += 1
            fi += step

    return int(interp_count)


def fill_role_edges(
    timeline: List[Dict[str, Any]],
    role_key: str,
    frame_step: int,
    max_edge_fill_frames: int,
) -> Tuple[int, int]:
    if not timeline:
        return 0, 0

    step = max(1, int(frame_step))
    max_gap = max(0, int(max_edge_fill_frames)) * step
    if max_gap <= 0:
        return 0, 0

    valid_pos = [
        i
        for i, row in enumerate(timeline)
        if isinstance(row.get(role_key), dict) and bool(row[role_key].get("valid", False))
    ]
    if not valid_pos:
        return 0, 0

    head_count = 0
    tail_count = 0

    first_i = int(valid_pos[0])
    first_fi = int(timeline[first_i]["frame_index"])
    start_fi = int(timeline[0]["frame_index"])
    if first_fi - start_fi <= max_gap:
        base = timeline[first_i][role_key]
        for i in range(0, first_i):
            row = timeline[i]
            if row.get(role_key) is None and bool(row.get("main_view_valid", True)):
                rr = dict(base)
                rr["source"] = "edge_fill_head"
                rr["track_quality"] = float(clamp01(float(base.get("track_quality", 0.5)) * 0.8))
                row[role_key] = rr
                head_count += 1

    last_i = int(valid_pos[-1])
    last_fi = int(timeline[last_i]["frame_index"])
    end_fi = int(timeline[-1]["frame_index"])
    if end_fi - last_fi <= max_gap:
        base = timeline[last_i][role_key]
        for i in range(last_i + 1, len(timeline)):
            row = timeline[i]
            if row.get(role_key) is None and bool(row.get("main_view_valid", True)):
                rr = dict(base)
                rr["source"] = "edge_fill_tail"
                rr["track_quality"] = float(clamp01(float(base.get("track_quality", 0.5)) * 0.8))
                row[role_key] = rr
                tail_count += 1

    return int(head_count), int(tail_count)


def smooth_role_timeline(timeline: List[Dict[str, Any]], role_key: str, smooth_window: int) -> None:
    rows = [
        (i, row[role_key])
        for i, row in enumerate(timeline)
        if isinstance(row.get(role_key), dict) and bool(row[role_key].get("valid", False))
    ]
    if not rows:
        return

    xs = np.asarray([float(rr[1].get("world_x", 0.0)) for rr in rows], dtype=np.float32)
    ys = np.asarray([float(rr[1].get("world_y", 0.0)) for rr in rows], dtype=np.float32)
    sx = moving_average(xs, int(smooth_window))
    sy = moving_average(ys, int(smooth_window))

    for k, (i, rr) in enumerate(rows):
        rr["smoothed_x"] = float(sx[k])
        rr["smoothed_y"] = float(sy[k])


def flatten_role_track(timeline: Sequence[Dict[str, Any]], role_key: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in timeline:
        rr = row.get(role_key)
        if not isinstance(rr, dict) or not bool(rr.get("valid", False)):
            continue
        out.append(
            {
                "round_id": int(row.get("round_id", -1)),
                "frame_index": int(row["frame_index"]),
                "timestamp": float(row["timestamp"]),
                "main_view_valid": bool(row.get("main_view_valid", True)),
                "homography_validity": float(row.get("homography_validity", 0.0)),
                **rr,
            }
        )
    return out

def main() -> None:
    args = parse_args()

    input_path = Path(args.input_json)
    if not input_path.exists():
        raise FileNotFoundError(f"input json not found: {input_path}")

    output_path = Path(args.output_json) if args.output_json else input_path.with_name(input_path.stem + ".roundreset.json")
    quality_path = Path(args.quality_json) if args.quality_json else output_path.with_suffix(".quality.json")

    payload = json.loads(input_path.read_text(encoding="utf-8"))
    trajectories = payload.get("trajectories")
    if not isinstance(trajectories, list):
        raise ValueError("input json must contain trajectories list")

    fps = float(payload.get("fps", 30.0) or 30.0)
    frame_step = int(args.frame_step_override if args.frame_step_override > 0 else payload.get("frame_step", 1) or 1)
    coordinate_system = str(payload.get("coordinate_system", "pixel_fallback"))
    court_width = float(payload.get("court_width", args.court_width) or args.court_width)
    court_length = float(payload.get("court_length", args.court_length) or args.court_length)
    total_frames = int(payload.get("total_frames", 0) or 0)
    if total_frames <= 0:
        max_idx = max((int(fr.get("frame_index", 0)) for tr in trajectories for fr in (tr.get("frames") or [])), default=0)
        total_frames = max_idx + 1
    duration = float(total_frames / max(fps, 1e-6))

    round_durations = parse_round_durations(args.round_durations)
    rounds = load_rounds(
        rounds_json=args.rounds_json,
        round_durations=round_durations,
        video_duration=float(duration),
    )

    normalized_tracks: Dict[int, List[Dict[str, Any]]] = {}
    for tr in trajectories:
        tid = int(tr.get("track_id", -1))
        frames = sorted((tr.get("frames") or []), key=lambda x: int(x.get("frame_index", 0)))
        normalized_tracks[tid] = [
            normalize_track_frame(
                fr=fr,
                coordinate_system=coordinate_system,
                court_width=float(court_width),
                court_length=float(court_length),
                court_margin_meters=float(args.court_margin_meters),
                scene_margin_meters=float(args.scene_margin_meters),
            )
            for fr in frames
        ]

    per_round_outputs: List[Dict[str, Any]] = []
    global_near: List[Dict[str, Any]] = []
    global_far: List[Dict[str, Any]] = []
    global_timeline: List[Dict[str, Any]] = []

    axis_scale = float(court_length if coordinate_system == "court" else max(1.0, float(payload.get("image_height", 1080) or 1080)))

    for idx, rd in enumerate(rounds, start=1):
        rid = int(rd.get("round_id", idx))
        s = max(0.0, float(rd["start_seconds"]))
        e = max(s, float(rd["end_seconds"]))

        sf = int(round(s * fps))
        ef = int(round(e * fps))
        if ef < sf:
            ef = sf

        round_track_frames: Dict[int, List[Dict[str, Any]]] = {}
        candidate_rows: List[Dict[str, Any]] = []
        id_to_frame_map: Dict[int, Dict[int, Dict[str, Any]]] = {}

        for tid, frames in normalized_tracks.items():
            sub = [fr for fr in frames if sf <= int(fr.get("frame_index", 0)) <= ef]
            if not sub:
                continue
            round_track_frames[tid] = sub
            id_to_frame_map[tid] = {int(fr.get("frame_index", 0)): fr for fr in sub}

            candidate_rows.append(
                score_track_in_round(
                    track_id=int(tid),
                    frames=sub,
                    fps=float(fps),
                    coordinate_system=coordinate_system,
                    jump_threshold_mps=float(args.jump_threshold_mps),
                    jump_threshold_pps=float(args.jump_threshold_pps),
                    min_inside_court_ratio=float(args.min_inside_court_ratio),
                    min_motion_span_court=float(args.min_motion_span_court),
                    min_motion_span_pixel=float(args.min_motion_span_pixel),
                )
            )

        selected_ids = pick_two_tracks(
            candidates=candidate_rows,
            k=int(args.max_recommended_tracks),
            axis_scale=float(axis_scale),
            coordinate_system=coordinate_system,
            court_length=float(court_length),
            role_net_margin_meters=float(args.role_net_margin_meters),
        )

        timeline = build_round_timeline(
            round_id=int(rid),
            start_frame=int(sf),
            end_frame=int(ef),
            frame_step=int(frame_step),
            fps=float(fps),
            selected_ids=selected_ids,
            id_to_frame_map=id_to_frame_map,
            coordinate_system=coordinate_system,
            court_width=float(court_width),
            court_length=float(court_length),
            scene_margin_meters=float(args.scene_margin_meters),
            main_view_score_thr=float(args.main_view_score_thr),
            role_net_margin_meters=float(args.role_net_margin_meters),
        )

        near_interp = interpolate_role_gaps(
            timeline=timeline,
            role_key="near",
            fps=float(fps),
            frame_step=int(frame_step),
            max_gap_frames=int(args.max_gap_frames),
        ) if timeline else 0

        far_interp = interpolate_role_gaps(
            timeline=timeline,
            role_key="far",
            fps=float(fps),
            frame_step=int(frame_step),
            max_gap_frames=int(args.max_gap_frames),
        ) if timeline else 0

        near_edge_head, near_edge_tail = (
            fill_role_edges(
                timeline=timeline,
                role_key="near",
                frame_step=int(frame_step),
                max_edge_fill_frames=int(args.max_edge_fill_frames),
            )
            if timeline
            else (0, 0)
        )
        far_edge_head, far_edge_tail = (
            fill_role_edges(
                timeline=timeline,
                role_key="far",
                frame_step=int(frame_step),
                max_edge_fill_frames=int(args.max_edge_fill_frames),
            )
            if timeline
            else (0, 0)
        )

        if timeline:
            smooth_role_timeline(timeline=timeline, role_key="near", smooth_window=int(args.smooth_window))
            smooth_role_timeline(timeline=timeline, role_key="far", smooth_window=int(args.smooth_window))

        near_track = flatten_role_track(timeline, "near")
        far_track = flatten_role_track(timeline, "far")

        main_valid_frames = int(sum(1 for row in timeline if bool(row.get("main_view_valid", False)))) if timeline else 0
        main_valid_ratio = float(main_valid_frames / len(timeline)) if timeline else 0.0
        homography_mean = float(np.mean(np.asarray([float(row.get("homography_validity", 0.0)) for row in timeline], dtype=np.float32))) if timeline else 0.0

        per_round_outputs.append(
            {
                "round_id": int(rid),
                "start_seconds": float(s),
                "end_seconds": float(e),
                "duration_seconds": float(e - s),
                "start_frame": int(sf),
                "end_frame": int(ef),
                "recommended_player_track_ids": [int(x) for x in selected_ids],
                "candidate_track_quality": candidate_rows,
                "timeline_frames": int(len(timeline)),
                "main_view_valid_frames": int(main_valid_frames),
                "main_view_valid_ratio": float(main_valid_ratio),
                "homography_validity_mean": float(homography_mean),
                "near_track_points": int(len(near_track)),
                "far_track_points": int(len(far_track)),
                "near_interp_count": int(near_interp),
                "far_interp_count": int(far_interp),
                "near_edge_fill_head_count": int(near_edge_head),
                "near_edge_fill_tail_count": int(near_edge_tail),
                "far_edge_fill_head_count": int(far_edge_head),
                "far_edge_fill_tail_count": int(far_edge_tail),
                "near_track": near_track,
                "far_track": far_track,
            }
        )

        global_near.extend(near_track)
        global_far.extend(far_track)
        global_timeline.extend(timeline)

    overall_main_valid_frames = int(sum(1 for row in global_timeline if bool(row.get("main_view_valid", False)))) if global_timeline else 0
    overall_main_valid_ratio = float(overall_main_valid_frames / len(global_timeline)) if global_timeline else 0.0

    payload["round_reset"] = {
        "enabled": True,
        "method": "by_round_boundaries",
        "num_rounds": int(len(per_round_outputs)),
        "rounds": [
            {
                "round_id": int(r["round_id"]),
                "start_seconds": float(r["start_seconds"]),
                "end_seconds": float(r["end_seconds"]),
                "duration_seconds": float(r["duration_seconds"]),
                "start_frame": int(r["start_frame"]),
                "end_frame": int(r["end_frame"]),
            }
            for r in per_round_outputs
        ],
        "frame_step": int(frame_step),
        "max_edge_fill_frames": int(args.max_edge_fill_frames),
    }

    payload["recommended_player_track_ids_per_round"] = [
        {"round_id": int(r["round_id"]), "track_ids": [int(x) for x in r["recommended_player_track_ids"]]}
        for r in per_round_outputs
    ]

    payload["player_tracks_by_round"] = [
        {
            "round_id": int(r["round_id"]),
            "near": r["near_track"],
            "far": r["far_track"],
            "recommended_player_track_ids": [int(x) for x in r["recommended_player_track_ids"]],
        }
        for r in per_round_outputs
    ]

    payload["player_tracks"] = {
        "near": global_near,
        "far": global_far,
    }

    payload["main_view_valid_ratio_roundreset"] = float(overall_main_valid_ratio)

    if bool(args.export_player_timeline):
        payload["player_timeline_roundreset"] = global_timeline

    quality_payload = {
        "input_json": str(input_path),
        "output_json": str(output_path),
        "num_rounds": int(len(per_round_outputs)),
        "coordinate_system": coordinate_system,
        "fps": float(fps),
        "frame_step": int(frame_step),
        "overall_timeline_frames": int(len(global_timeline)),
        "overall_main_view_valid_frames": int(overall_main_valid_frames),
        "overall_main_view_valid_ratio": float(overall_main_valid_ratio),
        "rounds": [
            {
                "round_id": int(r["round_id"]),
                "start_seconds": float(r["start_seconds"]),
                "end_seconds": float(r["end_seconds"]),
                "recommended_player_track_ids": [int(x) for x in r["recommended_player_track_ids"]],
                "timeline_frames": int(r["timeline_frames"]),
                "main_view_valid_ratio": float(r["main_view_valid_ratio"]),
                "homography_validity_mean": float(r["homography_validity_mean"]),
                "near_track_points": int(r["near_track_points"]),
                "far_track_points": int(r["far_track_points"]),
                "near_interp_count": int(r["near_interp_count"]),
                "far_interp_count": int(r["far_interp_count"]),
                "near_edge_fill_head_count": int(r["near_edge_fill_head_count"]),
                "near_edge_fill_tail_count": int(r["near_edge_fill_tail_count"]),
                "far_edge_fill_head_count": int(r["far_edge_fill_head_count"]),
                "far_edge_fill_tail_count": int(r["far_edge_fill_tail_count"]),
            }
            for r in per_round_outputs
        ],
    }

    if not args.dry_run:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        quality_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        quality_path.write_text(json.dumps(quality_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"input={input_path}")
    print(f"output={output_path}")
    print(f"quality={quality_path}")
    print(f"rounds={len(per_round_outputs)} overall_main_view_valid_ratio={overall_main_valid_ratio:.3f}")


if __name__ == "__main__":
    main()
