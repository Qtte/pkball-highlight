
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
            "1.md-oriented trajectory repair: jump rejection + short-gap interpolation + "
            "main-view validity + near/far robust tracks."
        )
    )
    p.add_argument("--input-json", required=True)
    p.add_argument("--output-json", default=None)
    p.add_argument("--quality-json", default=None)

    p.add_argument("--frame-step-override", type=int, default=0)
    p.add_argument("--court-width", type=float, default=6.1)
    p.add_argument("--court-length", type=float, default=13.41)
    p.add_argument("--court-margin-meters", type=float, default=0.5)
    p.add_argument("--scene-margin-meters", type=float, default=2.5)

    p.add_argument("--drop-outside-court", action="store_true")
    p.add_argument("--no-drop-outside-court", action="store_false", dest="drop_outside_court")
    p.set_defaults(drop_outside_court=False)

    p.add_argument("--kp-presence-thr", type=float, default=0.2)
    p.add_argument("--jump-threshold-mps", type=float, default=8.0)
    p.add_argument("--jump-threshold-pps", type=float, default=420.0)
    p.add_argument("--no-reject-jumps", action="store_true")

    p.add_argument("--max-interp-gap-frames", type=int, default=12)
    p.add_argument("--smooth-window", type=int, default=5)

    p.add_argument("--max-recommended-tracks", type=int, default=2)
    p.add_argument("--main-view-score-thr", type=float, default=0.45)
    p.add_argument("--role-net-margin-meters", type=float, default=1.0)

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


def inside_court(x: float, y: float, w: float, l: float, m: float) -> bool:
    mm = float(max(0.0, m))
    return -mm <= float(x) <= w + mm and -mm <= float(y) <= l + mm


def kp_quality(keypoints_2d: Sequence[Sequence[float]], thr: float) -> Tuple[float, float]:
    if not keypoints_2d:
        return 0.0, 1.0
    arr = np.asarray(keypoints_2d, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 3:
        return 0.0, 1.0
    sc = arr[:, 2]
    sc = sc[np.isfinite(sc)]
    if sc.size == 0:
        return 0.0, 1.0
    conf = float(np.mean(sc))
    miss = float(1.0 - np.mean((sc >= float(thr)).astype(np.float32)))
    return conf, miss


def speed_thr(coord: str, mps: float, pps: float) -> float:
    return float(mps if coord == "court" else pps)


def normalize_frame(
    fr: Dict[str, Any],
    coord: str,
    cw: float,
    cl: float,
    margin: float,
    kp_thr: float,
) -> Dict[str, Any]:
    out = dict(fr)
    out["world_x"] = float(out.get("world_x", 0.0))
    out["world_y"] = float(out.get("world_y", 0.0))
    if out.get("pixel_x") is not None:
        out["pixel_x"] = float(out["pixel_x"])
    if out.get("pixel_y") is not None:
        out["pixel_y"] = float(out["pixel_y"])

    conf, miss = kp_quality(out.get("keypoints_2d") or [], float(kp_thr))
    out["keypoint_conf_mean"] = float(conf)
    out["keypoint_missing_ratio"] = float(miss)

    in_court = True
    if coord == "court":
        in_court = inside_court(out["world_x"], out["world_y"], cw, cl, margin)
    out["is_inside_court"] = bool(in_court)

    src = str(out.get("source", "det"))
    out["source"] = src
    out["is_interpolated"] = bool(src.startswith("interp"))

    q = 0.15 + 0.65 * conf + 0.2 * (1.0 - miss)
    if coord == "court" and not in_court:
        q *= 0.55
    out["track_quality"] = clamp01(q)
    return out

def reject_jumps(
    frames: Sequence[Dict[str, Any]],
    fps: float,
    coord: str,
    mps: float,
    pps: float,
    enabled: bool,
) -> Tuple[List[Dict[str, Any]], int]:
    if not frames:
        return [], 0
    if not enabled:
        return list(frames), 0

    thr = speed_thr(coord, mps, pps)
    kept: List[Dict[str, Any]] = []
    rej = 0
    prev: Optional[Dict[str, Any]] = None

    for fr in frames:
        if prev is None:
            kept.append(fr)
            prev = fr
            continue

        i0 = int(prev.get("frame_index", 0))
        i1 = int(fr.get("frame_index", 0))
        if i1 <= i0:
            continue
        dt = float((i1 - i0) / max(fps, 1e-6))
        sp = float(
            np.hypot(
                float(fr.get("world_x", 0.0) - prev.get("world_x", 0.0)),
                float(fr.get("world_y", 0.0) - prev.get("world_y", 0.0)),
            )
            / max(dt, 1e-6)
        )
        if sp > thr:
            rej += 1
            continue

        kept.append(fr)
        prev = fr

    return kept, int(rej)


def interpolate_gaps(
    frames: Sequence[Dict[str, Any]],
    fps: float,
    frame_step: int,
    max_gap_frames: int,
    coord: str,
    cw: float,
    cl: float,
    margin: float,
) -> Tuple[List[Dict[str, Any]], int]:
    if not frames:
        return [], 0
    if len(frames) == 1:
        return [dict(frames[0])], 0

    step = max(1, int(frame_step))
    max_gap = max(0, int(max_gap_frames)) * step
    out: List[Dict[str, Any]] = [dict(frames[0])]
    n_interp = 0

    for a, b in zip(frames[:-1], frames[1:]):
        i0 = int(a.get("frame_index", 0))
        i1 = int(b.get("frame_index", 0))
        gap = i1 - i0

        if gap > step and gap <= max_gap:
            i = i0 + step
            while i < i1:
                alpha = float((i - i0) / max(gap, 1))
                wx = float(a["world_x"] + alpha * (b["world_x"] - a["world_x"]))
                wy = float(a["world_y"] + alpha * (b["world_y"] - a["world_y"]))

                px = None
                py = None
                if a.get("pixel_x") is not None and b.get("pixel_x") is not None:
                    px = float(a["pixel_x"] + alpha * (b["pixel_x"] - a["pixel_x"]))
                if a.get("pixel_y") is not None and b.get("pixel_y") is not None:
                    py = float(a["pixel_y"] + alpha * (b["pixel_y"] - a["pixel_y"]))

                in_court = True
                if coord == "court":
                    in_court = inside_court(wx, wy, cw, cl, margin)

                q = clamp01(0.5 * (float(a.get("track_quality", 0.5)) + float(b.get("track_quality", 0.5))) * 0.85)

                out.append(
                    {
                        "frame_index": int(i),
                        "frame_id": f"frame_{i:06d}",
                        "timestamp": float(i / max(fps, 1e-6)),
                        "world_x": wx,
                        "world_y": wy,
                        "pixel_x": px,
                        "pixel_y": py,
                        "keypoints_2d": [],
                        "keypoint_conf_mean": float(a.get("keypoint_conf_mean", 0.0) + alpha * (b.get("keypoint_conf_mean", 0.0) - a.get("keypoint_conf_mean", 0.0))),
                        "keypoint_missing_ratio": float(a.get("keypoint_missing_ratio", 1.0) + alpha * (b.get("keypoint_missing_ratio", 1.0) - a.get("keypoint_missing_ratio", 1.0))),
                        "is_inside_court": bool(in_court),
                        "is_interpolated": True,
                        "source": "interp_track",
                        "track_quality": float(q),
                    }
                )
                n_interp += 1
                i += step

        out.append(dict(b))

    out.sort(key=lambda x: int(x.get("frame_index", 0)))
    return out, int(n_interp)


def smooth_track(frames: Sequence[Dict[str, Any]], w: int) -> None:
    if not frames:
        return
    xs = np.asarray([float(f.get("world_x", 0.0)) for f in frames], dtype=np.float32)
    ys = np.asarray([float(f.get("world_y", 0.0)) for f in frames], dtype=np.float32)
    sx = moving_average(xs, w)
    sy = moving_average(ys, w)
    for i, fr in enumerate(frames):
        fr["smoothed_x"] = float(sx[i])
        fr["smoothed_y"] = float(sy[i])


def track_stats(
    tid: int,
    frames: Sequence[Dict[str, Any]],
    fps: float,
    frame_step: int,
    coord: str,
    mps: float,
    pps: float,
    jump_rej: int,
    interp_n: int,
) -> Dict[str, Any]:
    if not frames:
        return {"track_id": int(tid), "num_points": 0, "selection_score": 0.0}

    idx = np.asarray([int(f.get("frame_index", 0)) for f in frames], dtype=np.int64)
    dif = np.diff(idx) if idx.size >= 2 else np.zeros((0,), dtype=np.int64)
    exp_gap = max(1, int(frame_step))
    med_gap = int(np.median(dif)) if dif.size > 0 else exp_gap
    gap_base = max(exp_gap, med_gap)

    trans = int(dif.size)
    keep = int(np.sum(dif <= gap_base * 2))
    id_keep = float(keep / trans) if trans > 0 else 1.0

    miss_total = 0
    miss_max = 0
    for d in dif.tolist():
        if d <= gap_base:
            continue
        m = max(0, int(round(d / max(gap_base, 1))) - 1)
        miss_total += m
        miss_max = max(miss_max, m)

    obs = int(len(frames))
    miss_ratio = float(miss_total / max(obs + miss_total, 1))

    thr = speed_thr(coord, mps, pps)
    xs = np.asarray([float(f.get("world_x", 0.0)) for f in frames], dtype=np.float32)
    ys = np.asarray([float(f.get("world_y", 0.0)) for f in frames], dtype=np.float32)
    sp_n = 0
    jump_n = 0
    for i in range(1, len(frames)):
        dt = float((idx[i] - idx[i - 1]) / max(fps, 1e-6))
        if dt <= 0:
            continue
        sp = float(np.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]) / dt)
        sp_n += 1
        if sp > thr:
            jump_n += 1
    jump_rate = float(jump_n / sp_n) if sp_n > 0 else 0.0

    tq = np.asarray([float(f.get("track_quality", 0.0)) for f in frames], dtype=np.float32)
    ins = np.asarray([1.0 if bool(f.get("is_inside_court", False)) else 0.0 for f in frames], dtype=np.float32)

    mean_q = float(np.mean(tq)) if tq.size > 0 else 0.0
    in_ratio = float(np.mean(ins)) if ins.size > 0 else 0.0
    interp_ratio = float(interp_n / max(obs, 1))

    score = float(obs * max(0.1, mean_q) * (1.0 - miss_ratio) * (1.0 - jump_rate) * (0.5 + 0.5 * in_ratio) * (1.0 - min(0.7, interp_ratio * 0.6)))

    return {
        "track_id": int(tid),
        "num_points": int(obs),
        "id_keep_ratio": float(id_keep),
        "missing_ratio": float(miss_ratio),
        "max_missing_streak": int(miss_max),
        "foot_midpoint_jump_rate": float(jump_rate),
        "jump_rejected_count": int(jump_rej),
        "interp_count": int(interp_n),
        "interp_ratio": float(interp_ratio),
        "inside_court_ratio": float(in_ratio),
        "mean_track_quality": float(mean_q),
        "world_median_y": float(np.median(ys)) if ys.size > 0 else 0.0,
        "selection_score": float(score),
    }


def pick_tracks(rows: Sequence[Dict[str, Any]], k: int, axis_scale: float) -> List[int]:
    if not rows or k <= 0:
        return []
    ranked = sorted(rows, key=lambda r: (float(r.get("selection_score", 0.0)), int(r.get("num_points", 0))), reverse=True)
    if len(ranked) <= k:
        return [int(r["track_id"]) for r in ranked]

    out = [int(ranked[0]["track_id"])]
    y0 = float(ranked[0].get("world_median_y", 0.0))
    scale = max(1e-6, float(axis_scale))
    while len(out) < k:
        best_id = None
        best_score = -1.0
        for r in ranked:
            tid = int(r["track_id"])
            if tid in out:
                continue
            base = float(r.get("selection_score", 0.0))
            sep = abs(float(r.get("world_median_y", 0.0)) - y0) / scale
            s = base * (1.0 + 0.7 * min(1.0, sep))
            if s > best_score:
                best_score = s
                best_id = tid
        if best_id is None:
            break
        out.append(int(best_id))
    return out

def role_entry(tid: int, fr: Dict[str, Any], source: Optional[str] = None, quality: Optional[float] = None) -> Dict[str, Any]:
    return {
        "track_id": int(tid),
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
    }


def build_timeline(
    ids: Sequence[int],
    tracks: Dict[int, List[Dict[str, Any]]],
    fps: float,
    coord: str,
    cw: float,
    cl: float,
    scene_margin: float,
    score_thr: float,
    net_margin: float,
) -> List[Dict[str, Any]]:
    if len(ids) < 2:
        return []

    maps: Dict[int, Dict[int, Dict[str, Any]]] = {}
    idx_set = set()
    for tid in ids[:2]:
        imap: Dict[int, Dict[str, Any]] = {}
        for fr in tracks.get(int(tid), []):
            fi = int(fr.get("frame_index", 0))
            imap[fi] = fr
            idx_set.add(fi)
        maps[int(tid)] = imap

    frames = sorted(idx_set)
    out: List[Dict[str, Any]] = []
    net_y = float(cl) * 0.5

    for fi in frames:
        obs_raw: List[Tuple[int, Dict[str, Any]]] = []
        for tid in ids[:2]:
            fr = maps[int(tid)].get(int(fi))
            if fr is not None:
                obs_raw.append((int(tid), fr))

        if coord == "court":
            in_scene = 0
            for _, fr in obs_raw:
                if inside_court(float(fr.get("world_x", 0.0)), float(fr.get("world_y", 0.0)), cw, cl, scene_margin):
                    in_scene += 1
            score = clamp01(0.5 * (min(len(obs_raw), 2) / 2.0) + 0.5 * (in_scene / max(len(obs_raw), 1) if obs_raw else 0.0))
        else:
            score = float(min(len(obs_raw), 2) / 2.0)

        main_ok = bool(score >= float(score_thr))

        obs = []
        for tid, fr in obs_raw:
            if coord == "court" and not inside_court(float(fr.get("world_x", 0.0)), float(fr.get("world_y", 0.0)), cw, cl, scene_margin):
                continue
            obs.append((tid, fr))

        near = None
        far = None
        if main_ok:
            if len(obs) >= 2:
                so = sorted(obs, key=lambda x: float(x[1].get("world_y", 0.0)))
                far = role_entry(so[0][0], so[0][1])
                near = role_entry(so[-1][0], so[-1][1])
            elif len(obs) == 1:
                tid, fr = obs[0]
                y = float(fr.get("world_y", 0.0)) if coord == "court" else float(fr.get("pixel_y", 0.0) or 0.0)
                if coord == "court":
                    if y >= net_y + float(net_margin):
                        near = role_entry(tid, fr)
                    elif y <= net_y - float(net_margin):
                        far = role_entry(tid, fr)
                elif y >= 0:
                    near = role_entry(tid, fr)

        out.append(
            {
                "frame_index": int(fi),
                "timestamp": float(fi / max(fps, 1e-6)),
                "main_view_valid": bool(main_ok),
                "homography_validity": float(score),
                "near": near,
                "far": far,
            }
        )

    return out


def fill_role_gaps(timeline: List[Dict[str, Any]], role: str, fps: float, step: int, max_gap_frames: int) -> int:
    idx_map = {int(r["frame_index"]): i for i, r in enumerate(timeline)}
    valid_idx = [int(r["frame_index"]) for r in timeline if isinstance(r.get(role), dict) and bool(r[role].get("valid", False))]
    valid_idx.sort()

    interp = 0
    max_gap = max(0, int(max_gap_frames)) * max(1, int(step))
    step = max(1, int(step))

    for a, b in zip(valid_idx[:-1], valid_idx[1:]):
        gap = int(b - a)
        if gap <= step or gap > max_gap:
            continue
        left = timeline[idx_map[a]][role]
        right = timeline[idx_map[b]][role]
        i = a + step
        while i < b:
            if i not in idx_map:
                i += step
                continue
            row = timeline[idx_map[i]]
            if bool(row.get("main_view_valid", True)) and row.get(role) is None:
                alpha = float((i - a) / max(gap, 1))
                wx = float(left["world_x"] + alpha * (right["world_x"] - left["world_x"]))
                wy = float(left["world_y"] + alpha * (right["world_y"] - left["world_y"]))
                px = None if left.get("pixel_x") is None or right.get("pixel_x") is None else float(left["pixel_x"] + alpha * (right["pixel_x"] - left["pixel_x"]))
                py = None if left.get("pixel_y") is None or right.get("pixel_y") is None else float(left["pixel_y"] + alpha * (right["pixel_y"] - left["pixel_y"]))
                q = clamp01(0.5 * (float(left.get("track_quality", 0.5)) + float(right.get("track_quality", 0.5))) * 0.85)
                tid = int(left.get("track_id", -1)) if int(left.get("track_id", -1)) == int(right.get("track_id", -2)) else -1
                row[role] = {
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
                }
                interp += 1
            i += step
    return int(interp)


def smooth_role(timeline: List[Dict[str, Any]], role: str, w: int) -> None:
    rows = [(i, r[role]) for i, r in enumerate(timeline) if isinstance(r.get(role), dict) and bool(r[role].get("valid", False))]
    if not rows:
        return
    xs = np.asarray([float(rr[1].get("world_x", 0.0)) for rr in rows], dtype=np.float32)
    ys = np.asarray([float(rr[1].get("world_y", 0.0)) for rr in rows], dtype=np.float32)
    sx = moving_average(xs, w)
    sy = moving_average(ys, w)
    for k, (i, rr) in enumerate(rows):
        rr["smoothed_x"] = float(sx[k])
        rr["smoothed_y"] = float(sy[k])


def flatten_role(timeline: Sequence[Dict[str, Any]], role: str) -> List[Dict[str, Any]]:
    out = []
    for row in timeline:
        rr = row.get(role)
        if not isinstance(rr, dict) or not bool(rr.get("valid", False)):
            continue
        out.append({
            "frame_index": int(row["frame_index"]),
            "timestamp": float(row["timestamp"]),
            "main_view_valid": bool(row.get("main_view_valid", True)),
            "homography_validity": float(row.get("homography_validity", 0.0)),
            **rr,
        })
    return out


def main() -> None:
    args = parse_args()
    inp = Path(args.input_json)
    if not inp.exists():
        raise FileNotFoundError(f"input json not found: {inp}")

    outp = Path(args.output_json) if args.output_json else inp
    qp = Path(args.quality_json) if args.quality_json else outp.with_suffix(".quality.json")

    payload = json.loads(inp.read_text(encoding="utf-8"))
    trajs = payload.get("trajectories")
    if not isinstance(trajs, list):
        raise ValueError("input json missing trajectories list")

    fps = float(payload.get("fps", 30.0) or 30.0)
    step = int(args.frame_step_override if args.frame_step_override > 0 else payload.get("frame_step", 1) or 1)
    coord = str(payload.get("coordinate_system", "pixel_fallback"))
    cw = float(payload.get("court_width", args.court_width) or args.court_width)
    cl = float(payload.get("court_length", args.court_length) or args.court_length)
    img_h = int(payload.get("image_height", 1080) or 1080)

    tracks_new: List[Dict[str, Any]] = []
    tracks_map: Dict[int, List[Dict[str, Any]]] = {}
    track_rows: List[Dict[str, Any]] = []

    points_before = 0
    points_after = 0
    dropped = 0
    jump_rej_total = 0
    interp_total = 0

    for t in trajs:
        tid = int(t.get("track_id", -1))
        raw = sorted((t.get("frames") or []), key=lambda x: int(x.get("frame_index", 0)))
        points_before += len(raw)

        norm: List[Dict[str, Any]] = []
        for fr in raw:
            nf = normalize_frame(fr, coord, cw, cl, float(args.court_margin_meters), float(args.kp_presence_thr))
            if coord == "court" and bool(args.drop_outside_court) and not bool(nf.get("is_inside_court", False)):
                dropped += 1
                continue
            norm.append(nf)

        kept, rej = reject_jumps(norm, fps, coord, float(args.jump_threshold_mps), float(args.jump_threshold_pps), enabled=(not bool(args.no_reject_jumps)))
        jump_rej_total += int(rej)

        interp_frames, n_interp = interpolate_gaps(kept, fps, step, int(args.max_interp_gap_frames), coord, cw, cl, float(args.court_margin_meters))
        interp_total += int(n_interp)

        smooth_track(interp_frames, int(args.smooth_window))
        tracks_new.append({"track_id": int(tid), "frames": interp_frames})
        tracks_map[int(tid)] = interp_frames
        points_after += len(interp_frames)

        track_rows.append(track_stats(tid, interp_frames, fps, step, coord, float(args.jump_threshold_mps), float(args.jump_threshold_pps), rej, n_interp))

    axis_scale = float(cl if coord == "court" else max(img_h, 1))
    rec_ids = pick_tracks(track_rows, int(args.max_recommended_tracks), axis_scale)

    timeline = build_timeline(rec_ids, tracks_map, fps, coord, cw, cl, float(args.scene_margin_meters), float(args.main_view_score_thr), float(args.role_net_margin_meters))

    near_interp = fill_role_gaps(timeline, "near", fps, step, int(args.max_interp_gap_frames)) if timeline else 0
    far_interp = fill_role_gaps(timeline, "far", fps, step, int(args.max_interp_gap_frames)) if timeline else 0

    if timeline:
        smooth_role(timeline, "near", int(args.smooth_window))
        smooth_role(timeline, "far", int(args.smooth_window))

    near = flatten_role(timeline, "near") if timeline else []
    far = flatten_role(timeline, "far") if timeline else []

    main_ok = int(sum(1 for r in timeline if bool(r.get("main_view_valid", False)))) if timeline else 0
    main_ratio = float(main_ok / len(timeline)) if timeline else 0.0
    h_mean = float(np.mean(np.asarray([float(r.get("homography_validity", 0.0)) for r in timeline], dtype=np.float32))) if timeline else 0.0

    payload["trajectories"] = tracks_new
    payload["frame_step"] = int(step)
    payload["recommended_player_track_ids"] = [int(x) for x in rec_ids]
    payload["track_quality"] = track_rows
    payload["main_view_valid_ratio"] = float(main_ratio)
    payload["homography_validity_mean"] = float(h_mean)
    payload["player_tracks"] = {"near": near, "far": far}
    if bool(args.export_player_timeline):
        payload["player_timeline"] = timeline

    payload["robustness_params"] = {
        "scene_margin_meters": float(args.scene_margin_meters),
        "court_margin_meters": float(args.court_margin_meters),
        "drop_outside_court": bool(args.drop_outside_court),
        "reject_jumps": bool(not args.no_reject_jumps),
        "jump_threshold_mps": float(args.jump_threshold_mps),
        "jump_threshold_pps": float(args.jump_threshold_pps),
        "max_interp_gap_frames": int(args.max_interp_gap_frames),
        "main_view_score_thr": float(args.main_view_score_thr),
        "role_net_margin_meters": float(args.role_net_margin_meters),
        "smooth_window": int(args.smooth_window),
    }
    payload["quality_report_json"] = str(qp)

    q = {
        "input_json": str(inp),
        "output_json": str(outp),
        "coordinate_system": coord,
        "fps": float(fps),
        "frame_step": int(step),
        "tracks_before": int(len(trajs)),
        "tracks_after": int(len(tracks_new)),
        "points_before": int(points_before),
        "points_after": int(points_after),
        "dropped_outside_court": int(dropped),
        "jump_rejected_total": int(jump_rej_total),
        "interp_total": int(interp_total),
        "recommended_player_track_ids": [int(x) for x in rec_ids],
        "timeline_frames": int(len(timeline)),
        "main_view_valid_frames": int(main_ok),
        "main_view_valid_ratio": float(main_ratio),
        "homography_validity_mean": float(h_mean),
        "near_track_points": int(len(near)),
        "far_track_points": int(len(far)),
        "near_interp_count": int(near_interp),
        "far_interp_count": int(far_interp),
        "track_quality": track_rows,
    }

    if not args.dry_run:
        outp.parent.mkdir(parents=True, exist_ok=True)
        qp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        qp.write_text(json.dumps(q, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"input={inp}")
    print(f"output={outp}")
    print(f"quality={qp}")
    print(f"tracks {len(trajs)} -> {len(tracks_new)} | points {points_before} -> {points_after}")
    print(f"dropped_outside={dropped} jump_rejected={jump_rej_total} interp={interp_total}")
    print(f"recommended_player_track_ids={rec_ids}")
    print(f"timeline_frames={len(timeline)} main_view_valid_ratio={main_ratio:.3f} near={len(near)} far={len(far)}")


if __name__ == "__main__":
    main()
