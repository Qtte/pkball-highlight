#!/usr/bin/env python
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


TERMINATION_TO_ID = {
    "active_point": 0,
    "forced_error": 1,
    "unforced_error": 2,
    "serve_error": 3,
    "unknown": 4,
}


@dataclass
class TrackSeries:
    times: np.ndarray
    x: np.ndarray
    y: np.ndarray
    q: np.ndarray


@dataclass
class MatchTrajectory:
    fps: float
    image_width: int
    image_height: int
    court_width: float
    court_length: float
    near: TrackSeries
    far: TrackSeries


@dataclass
class BallTrack:
    fps: float
    u: np.ndarray
    v: np.ndarray
    visible: np.ndarray


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Build task1_v2 feature cache v2 from rally index + player trajectories. "
            "Outputs per-rally compressed npz samples plus manifest/meta."
        )
    )
    p.add_argument(
        "--index-csv",
        default="highlight_dataset/task1_v2_rally_index_ready.csv",
        help="Rally index CSV (recommended: ready-only index).",
    )
    p.add_argument(
        "--output-dir",
        default="cache/task1_v2_v2",
        help="Output cache directory.",
    )
    p.add_argument("--max-len", type=int, default=96)
    p.add_argument("--target-fps", type=float, default=30.0)
    p.add_argument(
        "--feature-profile",
        choices=["v2_rich", "v3_semantic", "v4_action_court", "v5_action_ball", "v6_action_ballevent"],
        default="v4_action_court",
        help=(
            "Feature profile. "
            "v2_rich keeps old trajectory(22D); "
            "v3_semantic uses semantic trajectory_v3(6D); "
            "v4_action_court uses ActionDynamics(kinematics slot) + CourtInteraction(trajectory slot); "
            "v5_action_ball uses ActionDynamics(kinematics slot) + BallLite(trajectory slot); "
            "v6_action_ballevent uses ActionDynamics(kinematics slot) + BallEvent(trajectory slot)."
        ),
    )
    p.add_argument("--hit-window-seconds", type=float, default=0.10)
    p.add_argument("--hit-dist-clip", type=float, default=2.0)
    p.add_argument("--kitchen-threshold-meters", type=float, default=1.0)
    p.add_argument("--baseline-threshold-meters", type=float, default=1.2)
    p.add_argument(
        "--kitchen-line-offset-meters",
        type=float,
        default=2.134,
        help="Distance from net line to each kitchen line in meters.",
    )
    p.add_argument(
        "--spatial-vel-clip-mps",
        type=float,
        default=6.0,
        help="Clip range (m/s) for semantic trajectory velocity features.",
    )
    p.add_argument(
        "--ball-csv-dir",
        default="ball_trajectory2d",
        help="Directory containing per-match ball trajectory CSVs (e.g., match_01_predict_ball.csv).",
    )
    p.add_argument(
        "--ball-max-interp-gap-frames",
        type=int,
        default=5,
        help="Max consecutive missing steps to linearly interpolate for BallLite features.",
    )
    p.add_argument(
        "--prefer-smoothed",
        action="store_true",
        help="Prefer smoothed_x/smoothed_y from trajectory frames when available.",
    )
    p.add_argument(
        "--no-prefer-smoothed",
        action="store_false",
        dest="prefer_smoothed",
        help="Use raw world_x/world_y even if smoothed coords exist.",
    )
    p.set_defaults(prefer_smoothed=True)
    p.add_argument(
        "--strict-ready-only",
        action="store_true",
        help="Skip rows where sample_status != ready (default true).",
    )
    p.add_argument(
        "--no-strict-ready-only",
        action="store_false",
        dest="strict_ready_only",
        help="Process all rows from index-csv.",
    )
    p.set_defaults(strict_ready_only=True)
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing sample npz files.",
    )
    return p.parse_args()


def _to_float(raw: Any, default: float = 0.0) -> float:
    try:
        return float(raw)
    except Exception:
        return float(default)


def _to_int(raw: Any, default: int = 0) -> int:
    try:
        return int(raw)
    except Exception:
        return int(default)


def _to_bool(raw: Any, default: bool = False) -> bool:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return default
    s = str(raw).strip().lower()
    if s in {"1", "true", "yes", "y"}:
        return True
    if s in {"0", "false", "no", "n"}:
        return False
    return default


def _parse_hit_timestamps(raw: Any) -> List[float]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [float(x) for x in raw]
    s = str(raw).strip()
    if not s:
        return []
    try:
        obj = json.loads(s)
        if isinstance(obj, list):
            return [float(x) for x in obj]
    except Exception:
        pass
    try:
        obj = ast.literal_eval(s)
        if isinstance(obj, list):
            return [float(x) for x in obj]
    except Exception:
        pass
    return []


def _sanitize_sample_id(sample_id: str) -> str:
    out = str(sample_id)
    for bad, rep in [
        (":", "__"),
        ("/", "_"),
        ("\\", "_"),
        (" ", "_"),
        ("|", "_"),
        ("?", "_"),
        ("*", "_"),
        ("<", "_"),
        (">", "_"),
        ('"', "_"),
    ]:
        out = out.replace(bad, rep)
    return out


def _build_time_grid(
    start_t: float,
    end_t: float,
    target_fps: float,
    max_len: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    start_t = float(start_t)
    end_t = float(max(start_t, end_t))
    duration = max(0.0, end_t - start_t)

    raw_len = max(1, int(np.floor(duration * float(target_fps))) + 1)
    if raw_len <= max_len:
        t_active = start_t + (np.arange(raw_len, dtype=np.float32) / float(target_fps))
        t_active = np.clip(t_active, start_t, end_t).astype(np.float32)
        seq_len = raw_len
        mask = np.zeros(max_len, dtype=np.float32)
        mask[:seq_len] = 1.0
    else:
        t_active = np.linspace(start_t, end_t, num=max_len, endpoint=True, dtype=np.float32)
        seq_len = max_len
        mask = np.ones(max_len, dtype=np.float32)

    t_padded = np.zeros(max_len, dtype=np.float32)
    t_padded[:seq_len] = t_active
    if seq_len < max_len:
        t_padded[seq_len:] = float(end_t)

    delta_t = np.zeros(max_len, dtype=np.float32)
    if seq_len >= 2:
        delta_t[1:seq_len] = np.diff(t_active).astype(np.float32)

    return t_active, t_padded, delta_t, seq_len, raw_len


def _interp_track(track: TrackSeries, t_active: np.ndarray, feature_profile: str) -> Tuple[np.ndarray, np.ndarray]:
    profile = str(feature_profile).strip().lower()
    n = len(t_active)
    if track.times.size == 0:
        if profile == "v1":
            feat = np.zeros((n, 7), dtype=np.float32)
        else:
            feat = np.zeros((n, 12), dtype=np.float32)
        feat[:, 6] = 1.0
        xy = np.zeros((n, 2), dtype=np.float32)
        return feat, xy

    x = np.interp(t_active, track.times, track.x, left=np.nan, right=np.nan).astype(np.float32)
    y = np.interp(t_active, track.times, track.y, left=np.nan, right=np.nan).astype(np.float32)
    q = np.interp(t_active, track.times, track.q, left=np.nan, right=np.nan).astype(np.float32)

    valid = np.isfinite(x) & np.isfinite(y)
    missing = (~valid).astype(np.float32)

    x_fill = np.where(valid, x, 0.0).astype(np.float32)
    y_fill = np.where(valid, y, 0.0).astype(np.float32)
    q_fill = np.where(np.isfinite(q), q, 0.0).astype(np.float32)

    vx = np.zeros(n, dtype=np.float32)
    vy = np.zeros(n, dtype=np.float32)
    if n >= 2:
        dt = np.diff(t_active).astype(np.float32)
        dx = np.diff(x_fill).astype(np.float32)
        dy = np.diff(y_fill).astype(np.float32)
        valid_pair = (valid[1:] & valid[:-1] & (dt > 1e-6))
        if np.any(valid_pair):
            vx[1:][valid_pair] = dx[valid_pair] / dt[valid_pair]
            vy[1:][valid_pair] = dy[valid_pair] / dt[valid_pair]
    speed = np.sqrt(vx * vx + vy * vy).astype(np.float32)

    base = np.stack([x_fill, y_fill, vx, vy, speed, q_fill, missing], axis=1).astype(np.float32)
    if profile == "v1":
        feat = base
    else:
        ax = np.zeros(n, dtype=np.float32)
        ay = np.zeros(n, dtype=np.float32)
        if n >= 2:
            dt = np.diff(t_active).astype(np.float32)
            dvx = np.diff(vx).astype(np.float32)
            dvy = np.diff(vy).astype(np.float32)
            valid_acc = (valid[1:] & valid[:-1] & (dt > 1e-6))
            if np.any(valid_acc):
                ax[1:][valid_acc] = dvx[valid_acc] / dt[valid_acc]
                ay[1:][valid_acc] = dvy[valid_acc] / dt[valid_acc]
        acc = np.sqrt(ax * ax + ay * ay).astype(np.float32)
        dir_x = np.zeros(n, dtype=np.float32)
        dir_y = np.zeros(n, dtype=np.float32)
        valid_dir = (speed > 1e-6) & (missing < 0.5)
        if np.any(valid_dir):
            dir_x[valid_dir] = vx[valid_dir] / speed[valid_dir]
            dir_y[valid_dir] = vy[valid_dir] / speed[valid_dir]
        extra = np.stack([ax, ay, acc, dir_x, dir_y], axis=1).astype(np.float32)
        feat = np.concatenate([base, extra], axis=1).astype(np.float32)

    xy = np.stack([x_fill, y_fill], axis=1).astype(np.float32)
    return feat, xy


def _pad_feat(active_feat: np.ndarray, max_len: int) -> np.ndarray:
    out = np.zeros((max_len, active_feat.shape[1]), dtype=np.float32)
    out[: active_feat.shape[0]] = active_feat.astype(np.float32)
    return out


def _centered_rolling_max(arr: np.ndarray, radius: int) -> np.ndarray:
    n = int(arr.shape[0])
    out = np.zeros(n, dtype=np.float32)
    r = max(0, int(radius))
    if n == 0:
        return out
    for i in range(n):
        lo = max(0, i - r)
        hi = min(n, i + r + 1)
        out[i] = float(np.max(arr[lo:hi]))
    return out


def _dir_change(dir_x: np.ndarray, dir_y: np.ndarray, missing: np.ndarray) -> np.ndarray:
    n = int(dir_x.shape[0])
    out = np.zeros(n, dtype=np.float32)
    if n < 2:
        return out
    dot = (dir_x[1:] * dir_x[:-1] + dir_y[1:] * dir_y[:-1]).astype(np.float32)
    dot = np.clip(dot, -1.0, 1.0).astype(np.float32)
    valid = (missing[1:] < 0.5) & (missing[:-1] < 0.5)
    if np.any(valid):
        # normalize to [0, 1] where 1 means strong turning.
        out[1:][valid] = (np.arccos(dot[valid]) / np.pi).astype(np.float32)
    return out


def _build_action_dynamics_feature(
    near_feat_active: np.ndarray,
    far_feat_active: np.ndarray,
) -> np.ndarray:
    # per-player fields in _interp_track(profile!=v1):
    # [x, y, vx, vy, speed, q, missing, ax, ay, acc, dir_x, dir_y]
    def _one(feat: np.ndarray) -> np.ndarray:
        vx = np.clip(feat[:, 2], -8.0, 8.0).astype(np.float32)
        vy = np.clip(feat[:, 3], -8.0, 8.0).astype(np.float32)
        speed = np.clip(feat[:, 4], 0.0, 8.0).astype(np.float32)
        q = np.clip(feat[:, 5], 0.0, 1.0).astype(np.float32)
        missing = np.clip(feat[:, 6], 0.0, 1.0).astype(np.float32)
        ax = np.clip(feat[:, 7], -25.0, 25.0).astype(np.float32)
        ay = np.clip(feat[:, 8], -25.0, 25.0).astype(np.float32)
        acc = np.clip(feat[:, 9], 0.0, 25.0).astype(np.float32)
        dir_x = np.clip(feat[:, 10], -1.0, 1.0).astype(np.float32)
        dir_y = np.clip(feat[:, 11], -1.0, 1.0).astype(np.float32)

        speed_peak = _centered_rolling_max(speed, radius=2).astype(np.float32)
        acc_peak = _centered_rolling_max(acc, radius=2).astype(np.float32)
        dir_turn = _dir_change(dir_x=dir_x, dir_y=dir_y, missing=missing).astype(np.float32)

        return np.stack(
            [
                vx,
                vy,
                speed,
                ax,
                ay,
                acc,
                dir_x,
                dir_y,
                speed_peak,
                acc_peak,
                dir_turn,
                q,
                missing,
            ],
            axis=1,
        ).astype(np.float32)

    near_ad = _one(near_feat_active)
    far_ad = _one(far_feat_active)
    return np.concatenate([near_ad, far_ad], axis=1).astype(np.float32)


def _load_ball_track(csv_path: Path, fps: float, image_width: int, image_height: int) -> BallTrack:
    if not csv_path.exists():
        return BallTrack(
            fps=float(fps),
            u=np.empty((0,), dtype=np.float32),
            v=np.empty((0,), dtype=np.float32),
            visible=np.empty((0,), dtype=np.float32),
        )

    rows: List[Tuple[int, float, float, float]] = []
    max_frame = 0
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        for r in rd:
            fr = _to_int(r.get("Frame", 0), 0)
            if fr <= 0:
                continue
            max_frame = max(max_frame, fr)
            vis = 1.0 if _to_int(r.get("Visibility", 0), 0) == 1 else 0.0
            x = _to_float(r.get("X", -1.0), -1.0)
            y = _to_float(r.get("Y", -1.0), -1.0)
            rows.append((fr, vis, x, y))

    if max_frame <= 0:
        return BallTrack(
            fps=float(fps),
            u=np.empty((0,), dtype=np.float32),
            v=np.empty((0,), dtype=np.float32),
            visible=np.empty((0,), dtype=np.float32),
        )

    w = max(1.0, float(image_width))
    h = max(1.0, float(image_height))
    u = np.zeros((max_frame,), dtype=np.float32)
    v = np.zeros((max_frame,), dtype=np.float32)
    visible = np.zeros((max_frame,), dtype=np.float32)

    # Keep last observation for duplicated frame ids.
    for fr, vis, x, y in rows:
        idx = int(fr) - 1
        if idx < 0 or idx >= max_frame:
            continue
        valid = (vis >= 0.5) and (x >= 0.0) and (y >= 0.0)
        if valid:
            u[idx] = float(np.clip(x / w, 0.0, 1.0))
            v[idx] = float(np.clip(y / h, 0.0, 1.0))
            visible[idx] = 1.0
        else:
            u[idx] = 0.0
            v[idx] = 0.0
            visible[idx] = 0.0

    return BallTrack(
        fps=float(fps),
        u=u.astype(np.float32),
        v=v.astype(np.float32),
        visible=visible.astype(np.float32),
    )


def _fill_short_gaps(values: np.ndarray, valid: np.ndarray, max_gap: int) -> Tuple[np.ndarray, np.ndarray]:
    out = values.astype(np.float32).copy()
    vmask = valid.astype(bool).copy()
    n = int(out.shape[0])
    if n == 0:
        return out, vmask.astype(np.float32)
    mg = max(0, int(max_gap))
    if mg <= 0:
        return out, vmask.astype(np.float32)

    i = 0
    while i < n:
        if vmask[i]:
            i += 1
            continue
        j = i + 1
        while j < n and (not vmask[j]):
            j += 1
        run_len = j - i
        left = i - 1
        right = j
        if (
            run_len <= mg
            and left >= 0
            and right < n
            and vmask[left]
            and vmask[right]
        ):
            lv = float(out[left])
            rv = float(out[right])
            denom = float(run_len + 1)
            for k in range(run_len):
                a = float(k + 1) / denom
                out[i + k] = float((1.0 - a) * lv + a * rv)
                vmask[i + k] = True
        i = j
    return out.astype(np.float32), vmask.astype(np.float32)


def _build_ball_lite_feature(
    t_active: np.ndarray,
    ball: BallTrack,
    max_interp_gap_frames: int,
) -> np.ndarray:
    # BallLite (11D):
    # visible, missing, u, v, du, dv, speed, acc, dir_x, dir_y, turn
    n = int(len(t_active))
    out = np.zeros((n, 11), dtype=np.float32)
    if n == 0:
        return out

    if ball.u.size == 0 or ball.v.size == 0 or ball.visible.size == 0:
        out[:, 1] = 1.0
        return out

    fps = max(1e-6, float(ball.fps))
    idx = np.rint(t_active * fps).astype(np.int64)
    idx = np.clip(idx, 0, int(ball.u.shape[0]) - 1)

    vis_raw = ball.visible[idx] >= 0.5
    u_raw = ball.u[idx].astype(np.float32)
    v_raw = ball.v[idx].astype(np.float32)

    u_seed = np.where(vis_raw, u_raw, 0.0).astype(np.float32)
    v_seed = np.where(vis_raw, v_raw, 0.0).astype(np.float32)

    u_fill, u_valid = _fill_short_gaps(u_seed, vis_raw.astype(np.float32), max_gap=max_interp_gap_frames)
    v_fill, v_valid = _fill_short_gaps(v_seed, vis_raw.astype(np.float32), max_gap=max_interp_gap_frames)
    valid = (u_valid >= 0.5) & (v_valid >= 0.5)

    u = np.where(valid, u_fill, 0.0).astype(np.float32)
    v = np.where(valid, v_fill, 0.0).astype(np.float32)
    visible = valid.astype(np.float32)
    missing = (1.0 - visible).astype(np.float32)

    du = np.zeros(n, dtype=np.float32)
    dv = np.zeros(n, dtype=np.float32)
    dt = np.diff(t_active).astype(np.float32) if n >= 2 else np.empty((0,), dtype=np.float32)
    if n >= 2:
        vpair = valid[1:] & valid[:-1] & (dt > 1e-6)
        if np.any(vpair):
            du[1:][vpair] = ((u[1:] - u[:-1])[vpair] / dt[vpair]).astype(np.float32)
            dv[1:][vpair] = ((v[1:] - v[:-1])[vpair] / dt[vpair]).astype(np.float32)
    du = np.clip(du, -10.0, 10.0).astype(np.float32)
    dv = np.clip(dv, -10.0, 10.0).astype(np.float32)

    speed = np.sqrt(du * du + dv * dv).astype(np.float32)
    acc = np.zeros(n, dtype=np.float32)
    if n >= 2:
        vpair2 = valid[1:] & valid[:-1] & (dt > 1e-6)
        if np.any(vpair2):
            acc[1:][vpair2] = ((speed[1:] - speed[:-1])[vpair2] / dt[vpair2]).astype(np.float32)
    acc = np.clip(acc, -40.0, 40.0).astype(np.float32)

    dir_x = np.zeros(n, dtype=np.float32)
    dir_y = np.zeros(n, dtype=np.float32)
    vdir = valid & (speed > 1e-6)
    if np.any(vdir):
        dir_x[vdir] = du[vdir] / speed[vdir]
        dir_y[vdir] = dv[vdir] / speed[vdir]

    turn = np.zeros(n, dtype=np.float32)
    if n >= 2:
        theta = np.arctan2(dv, du).astype(np.float32)
        dth = (theta[1:] - theta[:-1] + np.pi) % (2.0 * np.pi) - np.pi
        tpair = vdir[1:] & vdir[:-1]
        if np.any(tpair):
            turn[1:][tpair] = (dth[tpair] / np.pi).astype(np.float32)

    out[:, 0] = visible
    out[:, 1] = missing
    out[:, 2] = u
    out[:, 3] = v
    out[:, 4] = du
    out[:, 5] = dv
    out[:, 6] = speed
    out[:, 7] = acc
    out[:, 8] = dir_x
    out[:, 9] = dir_y
    out[:, 10] = turn
    return out.astype(np.float32)


def _build_ball_event_feature(
    t_active: np.ndarray,
    ball: BallTrack,
    hit_ts: List[float],
    max_interp_gap_frames: int,
) -> np.ndarray:
    # BallEvent (10D), piecewise-constant per temporal segment:
    # 0 seg_mean_speed
    # 1 seg_max_speed
    # 2 seg_lateral_span
    # 3 seg_deepness
    # 4 seg_entry_angle_norm
    # 5 seg_angle_change_vs_prev
    # 6 seg_sideline_pressure
    # 7 seg_net_band_occupancy
    # 8 seg_visible_ratio
    # 9 seg_missing_ratio
    n = int(len(t_active))
    out = np.zeros((n, 10), dtype=np.float32)
    if n == 0:
        return out

    base = _build_ball_lite_feature(
        t_active=t_active,
        ball=ball,
        max_interp_gap_frames=max_interp_gap_frames,
    )
    vis = (base[:, 0] > 0.5)
    u = base[:, 2].astype(np.float32)
    v = base[:, 3].astype(np.float32)
    speed = base[:, 6].astype(np.float32)

    t0 = float(t_active[0])
    t1 = float(t_active[-1])
    inner_hits = sorted(
        float(h)
        for h in hit_ts
        if np.isfinite(h) and (float(h) > t0) and (float(h) < t1)
    )

    # Segment by [start, hits..., end] so the whole rally window is covered.
    bounds = [t0] + inner_hits + [t1]
    seg_ranges: List[Tuple[int, int]] = []
    for i in range(len(bounds) - 1):
        s = float(bounds[i])
        e = float(bounds[i + 1])
        if e <= s + 1e-6:
            continue
        idx = np.where((t_active >= s) & (t_active <= e))[0]
        if idx.size == 0:
            li = int(np.searchsorted(t_active, s, side="left"))
            ri = int(np.searchsorted(t_active, e, side="right")) - 1
            li = max(0, min(n - 1, li))
            ri = max(0, min(n - 1, ri))
            if ri < li:
                li, ri = ri, li
            idx = np.arange(li, ri + 1, dtype=np.int32)
        if idx.size > 0:
            seg_ranges.append((int(idx[0]), int(idx[-1]) + 1))

    if not seg_ranges:
        seg_ranges = [(0, n)]

    prev_angle = 0.0
    has_prev = False
    net_v = 0.5
    net_eps = 0.08
    for st, ed in seg_ranges:
        sl = slice(st, ed)
        seg_vis = vis[sl]
        seg_u = u[sl]
        seg_v = v[sl]
        seg_speed = speed[sl]

        if np.any(seg_vis):
            uu = seg_u[seg_vis]
            vv = seg_v[seg_vis]
            ss = seg_speed[seg_vis]

            mean_speed = float(np.mean(ss))
            max_speed = float(np.max(ss))
            lateral_span = float(np.max(uu) - np.min(uu))
            deepness = float(np.clip(np.max(np.abs(vv - net_v) * 2.0), 0.0, 1.0))

            dx = float(uu[-1] - uu[0])
            dy = float(vv[-1] - vv[0])
            angle = float(np.arctan2(dy, dx))
            angle_norm = float(angle / np.pi)
            if has_prev:
                d = float((angle - prev_angle + np.pi) % (2.0 * np.pi) - np.pi)
                angle_change = float(d / np.pi)
            else:
                angle_change = 0.0
            prev_angle = angle
            has_prev = True

            min_side_dist = np.minimum(uu, 1.0 - uu)
            sideline_pressure = float(np.clip(1.0 - 2.0 * float(np.min(min_side_dist)), 0.0, 1.0))
            net_occ = float(np.mean(np.abs(vv - net_v) <= net_eps))
            vis_ratio = float(np.mean(seg_vis.astype(np.float32)))
        else:
            mean_speed = 0.0
            max_speed = 0.0
            lateral_span = 0.0
            deepness = 0.0
            angle_norm = 0.0
            angle_change = 0.0
            sideline_pressure = 0.0
            net_occ = 0.0
            vis_ratio = 0.0

        miss_ratio = float(1.0 - vis_ratio)
        feat = np.asarray(
            [
                mean_speed,
                max_speed,
                lateral_span,
                deepness,
                angle_norm,
                angle_change,
                sideline_pressure,
                net_occ,
                vis_ratio,
                miss_ratio,
            ],
            dtype=np.float32,
        )
        out[sl, :] = feat

    return out.astype(np.float32)


def _build_audio_feature(
    t_active: np.ndarray,
    hit_ts: List[float],
    hit_window_seconds: float,
    hit_dist_clip: float,
    start_t: float,
    end_t: float,
    feature_profile: str,
) -> np.ndarray:
    profile = str(feature_profile).strip().lower()
    n = len(t_active)
    if profile == "v1":
        out = np.zeros((n, 4), dtype=np.float32)
    else:
        out = np.zeros((n, 12), dtype=np.float32)

    duration = max(1e-6, float(end_t - start_t))
    if profile != "v1":
        # time progress features are valid even without hits
        out[:, 8] = np.clip((t_active - float(start_t)) / duration, 0.0, 1.0).astype(np.float32)
        out[:, 9] = np.clip((float(end_t) - t_active) / duration, 0.0, 1.0).astype(np.float32)

    if not hit_ts:
        out[:, 1] = 1.0
        out[:, 2] = 1.0
        out[:, 3] = 1.0
        if profile != "v1":
            out[:, 4] = 1.0
            out[:, 5] = 1.0
            out[:, 11] = 1.0
        return out

    hits = np.asarray(sorted(float(x) for x in hit_ts), dtype=np.float32)
    clip = max(1e-6, float(hit_dist_clip))
    hw = max(0.0, float(hit_window_seconds))
    short_w = 0.5
    long_w = 1.0

    for i, t in enumerate(t_active):
        idx = int(np.searchsorted(hits, t, side="left"))
        prev_hit = hits[idx - 1] if idx - 1 >= 0 else None
        next_hit = hits[idx] if idx < len(hits) else None

        d_prev = abs(float(t - prev_hit)) if prev_hit is not None else clip
        d_next = abs(float(next_hit - t)) if next_hit is not None else clip
        d_near = min(d_prev, d_next)

        out[i, 0] = 1.0 if d_near <= hw else 0.0
        out[i, 1] = min(clip, float(d_near)) / clip
        out[i, 2] = min(clip, float(d_prev)) / clip
        out[i, 3] = min(clip, float(d_next)) / clip

        if profile != "v1":
            prev2_hit = hits[idx - 2] if idx - 2 >= 0 else None
            next2_hit = hits[idx + 1] if idx + 1 < len(hits) else None
            prev_gap = float(prev_hit - prev2_hit) if (prev_hit is not None and prev2_hit is not None) else clip
            next_gap = float(next2_hit - next_hit) if (next_hit is not None and next2_hit is not None) else clip
            out[i, 4] = min(clip, abs(prev_gap)) / clip
            out[i, 5] = min(clip, abs(next_gap)) / clip

            li = int(np.searchsorted(hits, float(t - short_w), side="left"))
            ri = int(np.searchsorted(hits, float(t + short_w), side="right"))
            out[i, 6] = min(1.0, float(ri - li) / 6.0)

            li2 = int(np.searchsorted(hits, float(t - long_w), side="left"))
            ri2 = int(np.searchsorted(hits, float(t + long_w), side="right"))
            out[i, 7] = min(1.0, float(ri2 - li2) / 12.0)

            if prev_hit is not None and next_hit is not None and float(next_hit - prev_hit) > 1e-6:
                phase = float((t - prev_hit) / (next_hit - prev_hit))
                phase = min(1.0, max(0.0, phase))
            else:
                phase = 0.0
            out[i, 10] = float(np.sin(2.0 * np.pi * phase))
            out[i, 11] = float(np.cos(2.0 * np.pi * phase))
    return out


def _build_spatial_feature(
    near_xy: np.ndarray,
    far_xy: np.ndarray,
    near_missing: np.ndarray,
    far_missing: np.ndarray,
    t_active: np.ndarray,
    court_width: float,
    court_length: float,
    kitchen_threshold_m: float,
    baseline_threshold_m: float,
    kitchen_line_offset_m: float,
    spatial_vel_clip_mps: float,
    feature_profile: str,
) -> np.ndarray:
    profile = str(feature_profile).strip().lower()
    near_x = near_xy[:, 0]
    near_y = near_xy[:, 1]
    far_x = far_xy[:, 0]
    far_y = far_xy[:, 1]

    # Legacy spatial branch kept for controlled A/B.
    if profile == "v2_rich":
        dx = near_x - far_x
        dy = near_y - far_y
        dist = np.sqrt(dx * dx + dy * dy)
        abs_dx = np.abs(dx)
        abs_dy = np.abs(dy)

        kline = float(court_length) * 0.5
        near_k = np.abs(near_y - kline)
        far_k = np.abs(far_y - kline)

        valid_both = (near_missing < 0.5) & (far_missing < 0.5)
        kitchen_duel = (
            (near_k <= float(kitchen_threshold_m))
            & (far_k <= float(kitchen_threshold_m))
            & valid_both
        ).astype(np.float32)

        near_base = np.minimum(np.abs(near_y - 0.0), np.abs(near_y - float(court_length)))
        far_base = np.minimum(np.abs(far_y - 0.0), np.abs(far_y - float(court_length)))
        baseline_pressure = (
            ((near_base <= float(baseline_threshold_m)) | (far_base <= float(baseline_threshold_m)))
            & valid_both
        ).astype(np.float32)

        spatial_missing = np.maximum(near_missing, far_missing).astype(np.float32)

        base = np.stack(
            [
                dx.astype(np.float32),
                dy.astype(np.float32),
                dist.astype(np.float32),
                abs_dx.astype(np.float32),
                abs_dy.astype(np.float32),
                near_k.astype(np.float32),
                far_k.astype(np.float32),
                kitchen_duel.astype(np.float32),
                baseline_pressure.astype(np.float32),
                spatial_missing,
            ],
            axis=1,
        ).astype(np.float32)

        cw = max(1e-6, float(court_width))
        cl = max(1e-6, float(court_length))
        near_x_norm = np.clip(near_x / cw, 0.0, 1.0).astype(np.float32)
        near_y_norm = np.clip(near_y / cl, 0.0, 1.0).astype(np.float32)
        far_x_norm = np.clip(far_x / cw, 0.0, 1.0).astype(np.float32)
        far_y_norm = np.clip(far_y / cl, 0.0, 1.0).astype(np.float32)
        dx_norm = np.clip(dx / cw, -1.0, 1.0).astype(np.float32)
        dy_norm = np.clip(dy / cl, -1.0, 1.0).astype(np.float32)
        near_base_norm = np.clip(near_base / cl, 0.0, 1.0).astype(np.float32)
        far_base_norm = np.clip(far_base / cl, 0.0, 1.0).astype(np.float32)
        in_near = (
            (near_x >= 0.0) & (near_x <= cw) & (near_y >= 0.0) & (near_y <= cl) & (near_missing < 0.5)
        )
        in_far = (
            (far_x >= 0.0) & (far_x <= cw) & (far_y >= 0.0) & (far_y <= cl) & (far_missing < 0.5)
        )
        both_in_court = (in_near & in_far).astype(np.float32)
        net_gap_norm = np.clip((np.abs(near_y - kline) + np.abs(far_y - kline)) / cl, 0.0, 1.0).astype(np.float32)
        extra = np.stack(
            [
                near_x_norm,
                near_y_norm,
                far_x_norm,
                far_y_norm,
                dx_norm,
                dy_norm,
                near_base_norm,
                far_base_norm,
                both_in_court,
                near_missing.astype(np.float32),
                far_missing.astype(np.float32),
                net_gap_norm,
            ],
            axis=1,
        ).astype(np.float32)
        return np.concatenate([base, extra], axis=1).astype(np.float32)

    # semantic spatial_v3 (6D)
    cw = max(1e-6, float(court_width))
    cl = max(1e-6, float(court_length))
    net_y = 0.5 * cl
    kitchen_off = float(max(0.0, kitchen_line_offset_m))
    far_kitchen_y = net_y - kitchen_off
    near_kitchen_y = net_y + kitchen_off

    near_valid = (near_missing < 0.5)
    far_valid = (far_missing < 0.5)
    valid_both = near_valid & far_valid

    near_to_kitchen = np.abs(near_y - near_kitchen_y).astype(np.float32)
    far_to_kitchen = np.abs(far_y - far_kitchen_y).astype(np.float32)
    near_to_kitchen_norm = np.clip(near_to_kitchen / cl, 0.0, 1.0).astype(np.float32)
    far_to_kitchen_norm = np.clip(far_to_kitchen / cl, 0.0, 1.0).astype(np.float32)

    near_to_baseline = np.abs(near_y - cl).astype(np.float32)
    far_to_baseline = np.abs(far_y - 0.0).astype(np.float32)
    near_to_baseline_norm = np.clip(near_to_baseline / cl, 0.0, 1.0).astype(np.float32)
    far_to_baseline_norm = np.clip(far_to_baseline / cl, 0.0, 1.0).astype(np.float32)

    # positive => moving toward kitchen line; negative => retreating
    n = int(len(t_active))
    near_to_kitchen_vel = np.zeros(n, dtype=np.float32)
    far_to_kitchen_vel = np.zeros(n, dtype=np.float32)
    if n >= 2:
        dt = np.diff(t_active).astype(np.float32)
        vmask = dt > 1e-6
        d_near = np.diff(near_to_kitchen).astype(np.float32)
        d_far = np.diff(far_to_kitchen).astype(np.float32)
        valid_pair_near = near_valid[1:] & near_valid[:-1] & vmask
        valid_pair_far = far_valid[1:] & far_valid[:-1] & vmask
        if np.any(valid_pair_near):
            near_to_kitchen_vel[1:][valid_pair_near] = -d_near[valid_pair_near] / dt[valid_pair_near]
        if np.any(valid_pair_far):
            far_to_kitchen_vel[1:][valid_pair_far] = -d_far[valid_pair_far] / dt[valid_pair_far]
    vel_clip = max(1e-3, float(spatial_vel_clip_mps))
    near_to_kitchen_vel = np.clip(near_to_kitchen_vel, -vel_clip, vel_clip).astype(np.float32)
    far_to_kitchen_vel = np.clip(far_to_kitchen_vel, -vel_clip, vel_clip).astype(np.float32)

    if profile == "v3_semantic":
        out = np.stack(
            [
                near_to_kitchen_norm,
                far_to_kitchen_norm,
                near_to_baseline_norm,
                far_to_baseline_norm,
                near_to_kitchen_vel,
                far_to_kitchen_vel,
            ],
            axis=1,
        ).astype(np.float32)
        return out

    # v4_action_court: CourtInteraction (11D)
    th_k = float(kitchen_threshold_m)
    th_b = float(baseline_threshold_m)
    near_at_kitchen = (near_to_kitchen <= th_k) & near_valid
    far_at_kitchen = (far_to_kitchen <= th_k) & far_valid
    near_back = (near_to_baseline <= th_b) & near_valid
    far_back = (far_to_baseline <= th_b) & far_valid

    kitchen_duel = (near_at_kitchen & far_at_kitchen & valid_both).astype(np.float32)
    one_up_one_back = (
        ((near_at_kitchen & far_back) | (far_at_kitchen & near_back)) & valid_both
    ).astype(np.float32)

    rel_longitudinal_gap = np.clip((near_y - far_y) / cl, -1.0, 1.0).astype(np.float32)
    rel_lateral_gap = np.clip((near_x - far_x) / cw, -1.0, 1.0).astype(np.float32)

    pressure_gap = np.clip((near_to_kitchen - far_to_kitchen) / cl, -1.0, 1.0).astype(np.float32)
    pressure_gap_vel = np.zeros(n, dtype=np.float32)
    if n >= 2:
        dt = np.diff(t_active).astype(np.float32)
        vmask = dt > 1e-6
        d_pg = np.diff(pressure_gap).astype(np.float32)
        valid_pg = valid_both[1:] & valid_both[:-1] & vmask
        if np.any(valid_pg):
            pressure_gap_vel[1:][valid_pg] = d_pg[valid_pg] / dt[valid_pg]
    pressure_gap_vel = np.clip(pressure_gap_vel / vel_clip, -1.0, 1.0).astype(np.float32)

    interaction_valid = valid_both.astype(np.float32)

    out = np.stack(
        [
            near_to_kitchen_norm,
            far_to_kitchen_norm,
            near_to_baseline_norm,
            far_to_baseline_norm,
            rel_longitudinal_gap,
            rel_lateral_gap,
            pressure_gap,
            pressure_gap_vel,
            kitchen_duel,
            one_up_one_back,
            interaction_valid,
        ],
        axis=1,
    ).astype(np.float32)
    return out


def _load_track_series(
    track_obj: Any,
    prefer_smoothed: bool,
    fallback_fps: float,
) -> TrackSeries:
    # Compatible inputs:
    # 1) {"frames": [...]} trajectory dict (legacy path)
    # 2) [...] frame list from roundreset payload["player_tracks"]["near"/"far"]
    if isinstance(track_obj, list):
        frames = track_obj
    elif isinstance(track_obj, dict):
        frames = track_obj.get("frames", [])
    else:
        frames = []

    if not isinstance(frames, list) or not frames:
        return TrackSeries(
            times=np.empty((0,), dtype=np.float32),
            x=np.empty((0,), dtype=np.float32),
            y=np.empty((0,), dtype=np.float32),
            q=np.empty((0,), dtype=np.float32),
        )

    rows: List[Tuple[float, float, float, float]] = []
    for fr in frames:
        if not isinstance(fr, dict):
            continue
        ts = fr.get("timestamp", None)
        if ts is None:
            fi = fr.get("frame_index", None)
            if fi is None:
                continue
            ts = float(fi) / max(1e-6, float(fallback_fps))
        t = _to_float(ts, -1.0)
        if t < 0:
            continue

        if prefer_smoothed and fr.get("smoothed_x") is not None and fr.get("smoothed_y") is not None:
            x = _to_float(fr.get("smoothed_x"))
            y = _to_float(fr.get("smoothed_y"))
        else:
            x = _to_float(fr.get("world_x"))
            y = _to_float(fr.get("world_y"))
        q = _to_float(fr.get("track_quality", fr.get("det_conf", 0.5)), 0.5)
        rows.append((t, x, y, q))

    if not rows:
        return TrackSeries(
            times=np.empty((0,), dtype=np.float32),
            x=np.empty((0,), dtype=np.float32),
            y=np.empty((0,), dtype=np.float32),
            q=np.empty((0,), dtype=np.float32),
        )

    rows.sort(key=lambda z: z[0])
    arr = np.asarray(rows, dtype=np.float32)

    # Drop duplicate timestamps (keep last sample at the same timestamp).
    uniq_t = []
    uniq_x = []
    uniq_y = []
    uniq_q = []
    i = 0
    n = arr.shape[0]
    while i < n:
        t = arr[i, 0]
        j = i + 1
        while j < n and abs(float(arr[j, 0] - t)) <= 1e-6:
            j += 1
        last = arr[j - 1]
        uniq_t.append(last[0])
        uniq_x.append(last[1])
        uniq_y.append(last[2])
        uniq_q.append(last[3])
        i = j

    return TrackSeries(
        times=np.asarray(uniq_t, dtype=np.float32),
        x=np.asarray(uniq_x, dtype=np.float32),
        y=np.asarray(uniq_y, dtype=np.float32),
        q=np.asarray(uniq_q, dtype=np.float32),
    )


def _load_match_trajectory(traj_path: Path, prefer_smoothed: bool) -> MatchTrajectory:
    payload = json.loads(traj_path.read_text(encoding="utf-8"))

    fps = _to_float(payload.get("fps", 30.0), 30.0)
    if fps <= 0:
        fps = 30.0

    court_width = _to_float(payload.get("court_width", 6.1), 6.1)
    court_length = _to_float(payload.get("court_length", 13.41), 13.41)
    image_width = _to_int(payload.get("image_width", 1920), 1920)
    image_height = _to_int(payload.get("image_height", 1080), 1080)

    # Prefer role-resolved tracks produced by reset_tracks_by_rounds(.v2):
    # payload["player_tracks"]["near"/"far"] are usually frame lists.
    player_tracks = payload.get("player_tracks", {})
    near_obj: Any = {"frames": []}
    far_obj: Any = {"frames": []}
    if isinstance(player_tracks, dict):
        if "near" in player_tracks:
            near_obj = player_tracks.get("near")
        if "far" in player_tracks:
            far_obj = player_tracks.get("far")

    # Fallback to legacy trajectory ids if role tracks are absent/empty.
    near_empty = (
        (isinstance(near_obj, list) and len(near_obj) == 0)
        or (isinstance(near_obj, dict) and len(near_obj.get("frames", []) or []) == 0)
        or (near_obj is None)
    )
    far_empty = (
        (isinstance(far_obj, list) and len(far_obj) == 0)
        or (isinstance(far_obj, dict) and len(far_obj.get("frames", []) or []) == 0)
        or (far_obj is None)
    )
    if near_empty or far_empty:
        trjs = payload.get("trajectories", [])
        if not isinstance(trjs, list):
            trjs = []
        by_id: Dict[int, Dict[str, Any]] = {}
        for t in trjs:
            if not isinstance(t, dict):
                continue
            tid = _to_int(t.get("track_id", -1), -1)
            if tid < 0:
                continue
            by_id[tid] = t
        if near_empty:
            near_obj = by_id.get(10001, trjs[0] if len(trjs) >= 1 else {"frames": []})
        if far_empty:
            far_obj = by_id.get(10002, trjs[1] if len(trjs) >= 2 else {"frames": []})

    near = _load_track_series(near_obj, prefer_smoothed=prefer_smoothed, fallback_fps=fps)
    far = _load_track_series(far_obj, prefer_smoothed=prefer_smoothed, fallback_fps=fps)

    return MatchTrajectory(
        fps=float(fps),
        image_width=int(image_width),
        image_height=int(image_height),
        court_width=float(court_width),
        court_length=float(court_length),
        near=near,
        far=far,
    )


def _read_index_rows(index_csv: Path) -> List[Dict[str, str]]:
    with index_csv.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _termination_to_id(term: str) -> int:
    key = str(term or "").strip().lower()
    return int(TERMINATION_TO_ID.get(key, TERMINATION_TO_ID["unknown"]))


def main() -> None:
    args = parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    index_csv = (repo_root / args.index_csv).resolve() if not Path(args.index_csv).is_absolute() else Path(args.index_csv)
    out_dir = (repo_root / args.output_dir).resolve() if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    ball_csv_dir = (repo_root / args.ball_csv_dir).resolve() if not Path(args.ball_csv_dir).is_absolute() else Path(args.ball_csv_dir)
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    if not index_csv.exists():
        raise FileNotFoundError(f"index csv not found: {index_csv}")

    rows = _read_index_rows(index_csv)
    if not rows:
        raise RuntimeError(f"index csv has no rows: {index_csv}")

    traj_cache: Dict[str, MatchTrajectory] = {}
    ball_cache: Dict[str, BallTrack] = {}
    warned_missing_ball: set[str] = set()
    out_manifest_rows: List[Dict[str, Any]] = []
    skipped_rows: List[Dict[str, Any]] = []

    processed = 0
    for i, row in enumerate(rows, start=1):
        status = str(row.get("sample_status", "")).strip().lower()
        if args.strict_ready_only and status and status != "ready":
            skipped_rows.append({"row": i, "sample_id": row.get("sample_id", ""), "reason": f"sample_status={status}"})
            continue

        traj_raw = str(row.get("trajectory_json", "")).strip()
        video_raw = str(row.get("video_path", "")).strip()
        if args.strict_ready_only and (not traj_raw or not video_raw):
            skipped_rows.append({"row": i, "sample_id": row.get("sample_id", ""), "reason": "missing trajectory/video path"})
            continue

        if not traj_raw:
            skipped_rows.append({"row": i, "sample_id": row.get("sample_id", ""), "reason": "empty trajectory_json"})
            continue

        traj_path = Path(traj_raw)
        if not traj_path.exists():
            skipped_rows.append({"row": i, "sample_id": row.get("sample_id", ""), "reason": f"trajectory not found: {traj_path}"})
            continue

        traj_key = str(traj_path.resolve())
        if traj_key not in traj_cache:
            traj_cache[traj_key] = _load_match_trajectory(traj_path=traj_path, prefer_smoothed=bool(args.prefer_smoothed))
        mt = traj_cache[traj_key]

        sample_id = str(row.get("sample_id", "")).strip()
        match_id = str(row.get("match_id", "")).strip()
        rally_id = str(row.get("rally_id", "")).strip()
        split = str(row.get("split", "")).strip()

        start_t = _to_float(row.get("start_time", 0.0), 0.0)
        end_t = _to_float(row.get("end_time", start_t), start_t)
        if end_t < start_t:
            end_t = start_t

        hit_ts = _parse_hit_timestamps(row.get("hit_timestamps", ""))
        t_active, t_pad, delta_t, seq_len, raw_len = _build_time_grid(
            start_t=start_t,
            end_t=end_t,
            target_fps=float(args.target_fps),
            max_len=int(args.max_len),
        )

        near_feat_active, near_xy = _interp_track(mt.near, t_active, feature_profile=str(args.feature_profile))
        far_feat_active, far_xy = _interp_track(mt.far, t_active, feature_profile=str(args.feature_profile))
        if str(args.feature_profile).strip().lower() in {"v4_action_court", "v5_action_ball", "v6_action_ballevent"}:
            kinematics_active = _build_action_dynamics_feature(
                near_feat_active=near_feat_active,
                far_feat_active=far_feat_active,
            )
        else:
            kinematics_active = np.concatenate([near_feat_active, far_feat_active], axis=1).astype(np.float32)

        audio_active = _build_audio_feature(
            t_active=t_active,
            hit_ts=hit_ts,
            hit_window_seconds=float(args.hit_window_seconds),
            hit_dist_clip=float(args.hit_dist_clip),
            start_t=float(start_t),
            end_t=float(end_t),
            feature_profile=str(args.feature_profile),
        )
        profile = str(args.feature_profile).strip().lower()
        if profile in {"v5_action_ball", "v6_action_ballevent"}:
            if match_id not in ball_cache:
                csv_path = ball_csv_dir / f"{match_id}_predict_ball.csv"
                if (not csv_path.exists()) and (match_id not in warned_missing_ball):
                    warned_missing_ball.add(match_id)
                    print(f"[Warn] ball csv missing for {match_id}: {csv_path}")
                ball_cache[match_id] = _load_ball_track(
                    csv_path=csv_path,
                    fps=float(mt.fps),
                    image_width=int(mt.image_width),
                    image_height=int(mt.image_height),
                )
            if profile == "v5_action_ball":
                trajectory_active = _build_ball_lite_feature(
                    t_active=t_active,
                    ball=ball_cache[match_id],
                    max_interp_gap_frames=int(args.ball_max_interp_gap_frames),
                )
            else:
                trajectory_active = _build_ball_event_feature(
                    t_active=t_active,
                    ball=ball_cache[match_id],
                    hit_ts=hit_ts,
                    max_interp_gap_frames=int(args.ball_max_interp_gap_frames),
                )
        else:
            trajectory_active = _build_spatial_feature(
                near_xy=near_xy,
                far_xy=far_xy,
                near_missing=near_feat_active[:, 6],
                far_missing=far_feat_active[:, 6],
                t_active=t_active,
                court_width=float(mt.court_width),
                court_length=float(mt.court_length),
                kitchen_threshold_m=float(args.kitchen_threshold_meters),
                baseline_threshold_m=float(args.baseline_threshold_meters),
                kitchen_line_offset_m=float(args.kitchen_line_offset_meters),
                spatial_vel_clip_mps=float(args.spatial_vel_clip_mps),
                feature_profile=str(args.feature_profile),
            )

        audio = _pad_feat(audio_active, int(args.max_len))
        kinematics = _pad_feat(kinematics_active, int(args.max_len))
        trajectory = _pad_feat(trajectory_active, int(args.max_len))

        mask = np.zeros(int(args.max_len), dtype=np.float32)
        mask[:seq_len] = 1.0

        highlight = _to_int(row.get("highlight_label", 0), 0)
        intensity = _to_int(row.get("intensity_score", 0), 0)
        term_text = str(row.get("termination", "unknown")).strip().lower() or "unknown"
        term_id = _termination_to_id(term_text)

        safe_name = _sanitize_sample_id(sample_id if sample_id else f"{match_id}:{rally_id}")
        out_npz = samples_dir / f"{safe_name}.npz"
        if out_npz.exists() and not bool(args.overwrite):
            skipped_rows.append({"row": i, "sample_id": sample_id, "reason": f"exists: {out_npz.name}"})
            continue

        np.savez_compressed(
            out_npz,
            sample_id=np.asarray(sample_id),
            match_id=np.asarray(match_id),
            rally_id=np.asarray(rally_id),
            split=np.asarray(split),
            start_time=np.asarray(float(start_t), dtype=np.float32),
            end_time=np.asarray(float(end_t), dtype=np.float32),
            duration_seconds=np.asarray(float(end_t - start_t), dtype=np.float32),
            seq_len=np.asarray(int(seq_len), dtype=np.int32),
            raw_len=np.asarray(int(raw_len), dtype=np.int32),
            max_len=np.asarray(int(args.max_len), dtype=np.int32),
            target_fps=np.asarray(float(args.target_fps), dtype=np.float32),
            mask=mask.astype(np.float32),
            delta_t=delta_t.astype(np.float32),
            t_seconds=t_pad.astype(np.float32),
            audio=audio.astype(np.float32),      # [max_len, Da]
            kinematics=kinematics.astype(np.float32),  # [max_len, Dk]
            trajectory=trajectory.astype(np.float32),  # [max_len, Dt]
            label_highlight=np.asarray(int(highlight), dtype=np.int64),
            label_termination=np.asarray(int(term_id), dtype=np.int64),
            label_intensity=np.asarray(int(intensity), dtype=np.int64),
            termination_text=np.asarray(term_text),
            source_trajectory_json=np.asarray(str(traj_path)),
            source_video_path=np.asarray(str(video_raw)),
        )

        out_manifest_rows.append(
            {
                "sample_id": sample_id,
                "match_id": match_id,
                "rally_id": rally_id,
                "split": split,
                "start_time": round(float(start_t), 6),
                "end_time": round(float(end_t), 6),
                "duration_seconds": round(float(end_t - start_t), 6),
                "seq_len": int(seq_len),
                "raw_len": int(raw_len),
                "audio_dim": int(audio.shape[1]),
                "kinematics_dim": int(kinematics.shape[1]),
                "trajectory_dim": int(trajectory.shape[1]),
                "highlight_label": int(highlight),
                "termination": term_text,
                "termination_id": int(term_id),
                "intensity_score": int(intensity),
                "npz_path": str(out_npz),
            }
        )
        processed += 1

    out_manifest = out_dir / "manifest.csv"
    out_meta = out_dir / "meta.json"
    out_skipped = out_dir / "skipped_rows.json"

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with out_manifest.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "sample_id",
            "match_id",
            "rally_id",
            "split",
            "start_time",
            "end_time",
            "duration_seconds",
            "seq_len",
            "raw_len",
            "audio_dim",
            "kinematics_dim",
            "trajectory_dim",
            "highlight_label",
            "termination",
            "termination_id",
            "intensity_score",
            "npz_path",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in out_manifest_rows:
            writer.writerow(r)

    split_counts: Dict[str, int] = {}
    match_counts: Dict[str, int] = {}
    for r in out_manifest_rows:
        split = str(r.get("split", ""))
        match_id = str(r.get("match_id", ""))
        split_counts[split] = split_counts.get(split, 0) + 1
        match_counts[match_id] = match_counts.get(match_id, 0) + 1

    feature_dims = {
        "audio": int(out_manifest_rows[0]["audio_dim"]) if out_manifest_rows else 0,
        "kinematics": int(out_manifest_rows[0]["kinematics_dim"]) if out_manifest_rows else 0,
        "trajectory": int(out_manifest_rows[0]["trajectory_dim"]) if out_manifest_rows else 0,
    }

    params_obj = {
        "script": "build_task1_feature_cache_v2.py",
        "version": "task1_feature_cache_v2",
        "index_csv": str(index_csv),
        "max_len": int(args.max_len),
        "target_fps": float(args.target_fps),
        "feature_profile": str(args.feature_profile),
        "hit_window_seconds": float(args.hit_window_seconds),
        "hit_dist_clip": float(args.hit_dist_clip),
        "kitchen_threshold_meters": float(args.kitchen_threshold_meters),
        "baseline_threshold_meters": float(args.baseline_threshold_meters),
        "kitchen_line_offset_meters": float(args.kitchen_line_offset_meters),
        "spatial_vel_clip_mps": float(args.spatial_vel_clip_mps),
        "ball_csv_dir": str(ball_csv_dir),
        "ball_max_interp_gap_frames": int(args.ball_max_interp_gap_frames),
        "prefer_smoothed": bool(args.prefer_smoothed),
        "strict_ready_only": bool(args.strict_ready_only),
        "termination_mapping": dict(TERMINATION_TO_ID),
        "feature_dims": feature_dims,
    }
    params_hash = hashlib.sha1(
        json.dumps(params_obj, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()

    meta = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "version_key": f"task1_feature_cache_v2__{params_hash[:12]}",
        "params_hash": params_hash,
        "params": params_obj,
        "counts": {
            "input_rows": len(rows),
            "processed_rows": processed,
            "manifest_rows": len(out_manifest_rows),
            "skipped_rows": len(skipped_rows),
        },
        "split_counts": split_counts,
        "match_counts": match_counts,
        "outputs": {
            "manifest_csv": str(out_manifest),
            "samples_dir": str(samples_dir),
            "skipped_rows_json": str(out_skipped),
        },
    }

    out_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    out_skipped.write_text(json.dumps(skipped_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"input_rows={len(rows)}")
    print(f"processed_rows={processed}")
    print(f"skipped_rows={len(skipped_rows)}")
    print(f"feature_profile={args.feature_profile}")
    print(f"feature_dims={feature_dims}")
    print(f"split_counts={split_counts}")
    print(f"match_counts={match_counts}")
    print(f"[Output] {out_manifest}")
    print(f"[Output] {out_meta}")
    print(f"[Output] {out_skipped}")
    print(f"[Output] {samples_dir}")


if __name__ == "__main__":
    main()
