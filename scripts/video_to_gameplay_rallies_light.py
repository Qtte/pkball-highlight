import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts import filter_gameplay_intervals as fgi
from scripts import split_rallies as sr


@dataclass
class VisualAnalysis:
    fps: float
    frame_step: int
    step_seconds: float
    total_frames: int
    duration_seconds: float
    timeline: np.ndarray
    cut_scores: np.ndarray
    cut_mask: np.ndarray
    cut_guard_mask: np.ndarray
    court_scores: np.ndarray
    gameplay_mask: np.ndarray
    gameplay_intervals: List[Tuple[float, float]]
    court_score_threshold: float
    cut_score_threshold: float


@dataclass
class FlowAnalysis:
    timeline: np.ndarray
    flow_values: np.ndarray
    active_mask: np.ndarray
    threshold: float
    roi_xyxy: Tuple[int, int, int, int]
    step_seconds: float


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Lightweight rally segmentation: gameplay intervals from visual stability "
            "(histogram + edge + cut guard) and rally split from audio hit events. "
            "Optional optical-flow tail extension inside court ROI. No human tracking."
        )
    )
    parser.add_argument("--video", required=True, help="Input video path.")
    parser.add_argument("--output-dir", default="trajectory2d_outputs", help="Output directory.")
    parser.add_argument(
        "--gameplay-csv",
        default=None,
        help="Output gameplay intervals CSV. Default: <output-dir>/<stem>.light.gameplay.csv",
    )
    parser.add_argument(
        "--rallies-json",
        default=None,
        help="Output rallies JSON. Default: <output-dir>/<stem>.light.rallies.json",
    )
    parser.add_argument(
        "--rallies-csv",
        default=None,
        help="Optional rallies CSV. Default: <output-dir>/<stem>.light.rallies.csv",
    )
    parser.add_argument("--debug-json", default=None, help="Optional debug JSON path.")
    parser.add_argument(
        "--hit-events-csv",
        default=None,
        help="Use existing hit events CSV. If missing, script runs audio hit extraction.",
    )
    parser.add_argument("--hit-events-json", default=None, help="Optional output JSON for extracted hit events.")

    # Audio extraction params (passed to scripts/extract_hit_events_only.py)
    parser.add_argument("--checkpoint", default="hit_ckpt_transfer_from50_20260324_e10.pt")
    parser.add_argument("--audio-threshold", type=float, default=0.33)
    parser.add_argument("--event-min-gap-seconds", type=float, default=0.18)
    parser.add_argument("--patch-hop-seconds", type=float, default=0.12)
    parser.add_argument("--expand-seconds", type=float, default=0.24)
    parser.add_argument("--highpass-hz", type=float, default=0.0)
    parser.add_argument("--candidate-score-mode", choices=["onset", "energy", "hybrid"], default="hybrid")
    parser.add_argument("--candidate-onset-weight", type=float, default=2.5)
    parser.add_argument("--candidate-energy-weight", type=float, default=1.0)
    parser.add_argument("--candidate-quantile", type=float, default=0.999)
    parser.add_argument("--candidate-min-quantile", type=float, default=0.975)
    parser.add_argument("--candidate-min-gap-seconds", type=float, default=0.08)
    parser.add_argument("--candidate-max-region-ms", type=float, default=200.0)
    parser.add_argument("--candidate-min-peaks", type=int, default=48)
    parser.add_argument("--candidate-highpass-hz", type=float, default=2200.0)
    parser.add_argument("--candidate-radius-seconds", type=float, default=0.30)
    parser.add_argument("--candidate-offset-seconds", type=float, default=0.18)
    parser.add_argument("--audio-cpu", action="store_true", help="Force audio inference on CPU.")
    parser.add_argument("--audio-v3-backbone", action="store_true")
    parser.add_argument(
        "--extract-audio-always",
        action="store_true",
        help="Always rerun audio hit extraction even if --hit-events-csv exists.",
    )

    # Visual gameplay filtering
    parser.add_argument("--frame-step-seconds", type=float, default=0.10)
    parser.add_argument("--max-seconds", type=float, default=-1.0)
    parser.add_argument("--resize-width", type=int, default=960)
    parser.add_argument("--edge-grid", type=int, default=8)
    parser.add_argument("--cut-z-threshold", type=float, default=2.8)
    parser.add_argument("--cut-abs-threshold", type=float, default=0.42)
    parser.add_argument("--cut-guard-seconds", type=float, default=0.80)
    parser.add_argument("--template-window-seconds", type=float, default=25.0)
    parser.add_argument("--template-min-frames", type=int, default=30)
    parser.add_argument("--court-score-threshold", type=float, default=-1.0)
    parser.add_argument("--court-score-quantile", type=float, default=0.40)
    parser.add_argument("--max-gap-fill-seconds", type=float, default=0.90)
    parser.add_argument("--min-segment-seconds", type=float, default=2.8)

    # Rally clustering
    parser.add_argument("--prob-threshold", type=float, default=0.0)
    parser.add_argument("--max-hit-gap-seconds", type=float, default=4.2)
    parser.add_argument("--min-hits-per-rally", type=int, default=3)
    parser.add_argument("--min-rally-duration", type=float, default=1.8)
    parser.add_argument("--internal-split-gap-seconds", type=float, default=2.4)
    parser.add_argument("--internal-split-max-side-hits", type=int, default=4)
    parser.add_argument("--internal-split-min-cluster-hits", type=int, default=6)
    parser.add_argument("--gameplay-gate-mode", choices=["soft", "hard", "off"], default="soft")
    parser.add_argument("--interval-margin-seconds", type=float, default=0.14)
    parser.add_argument("--min-valid-coverage", type=float, default=0.10)
    parser.add_argument(
        "--merge-split-camera-cut",
        action="store_true",
        help=(
            "Split suspicious merged rallies when camera-cut is detected and "
            "coverage is low."
        ),
    )
    parser.add_argument("--merge-split-min-duration-seconds", type=float, default=12.0)
    parser.add_argument("--merge-split-max-valid-coverage", type=float, default=0.55)
    parser.add_argument("--merge-split-min-gap-seconds", type=float, default=2.6)
    parser.add_argument("--merge-split-min-hits-per-side", type=int, default=3)

    # Flow tail extension
    parser.add_argument("--flow-tail", action="store_true", default=True)
    parser.add_argument("--no-flow-tail", action="store_false", dest="flow_tail")
    parser.add_argument("--flow-resize-width", type=int, default=640)
    parser.add_argument("--flow-roi-left", type=float, default=0.12)
    parser.add_argument("--flow-roi-right", type=float, default=0.88)
    parser.add_argument("--flow-roi-top", type=float, default=0.18)
    parser.add_argument("--flow-roi-bottom", type=float, default=0.86)
    parser.add_argument("--flow-active-threshold", type=float, default=-1.0)
    parser.add_argument("--flow-threshold-quantile", type=float, default=0.66)
    parser.add_argument("--flow-max-gap-fill-seconds", type=float, default=0.18)
    parser.add_argument("--flow-min-active-seconds", type=float, default=0.10)
    parser.add_argument("--tail-max-extend-seconds", type=float, default=3.2)
    parser.add_argument("--tail-inactive-stop-seconds", type=float, default=1.05)
    parser.add_argument("--tail-next-hit-guard-seconds", type=float, default=0.08)
    parser.add_argument("--tail-min-extend-seconds", type=float, default=0.12)

    # Clip fields
    parser.add_argument("--pre-pad-seconds", type=float, default=0.35)
    parser.add_argument("--post-pad-seconds", type=float, default=0.55)
    parser.add_argument("--video-duration-seconds", type=float, default=0.0)
    parser.add_argument("--clamp-to-gameplay-interval", action="store_true")
    parser.add_argument("--round-decimals", type=int, default=3)
    return parser.parse_args()


def validate_args(args):
    if args.frame_step_seconds <= 0:
        raise ValueError("--frame-step-seconds must be > 0")
    if args.resize_width < 320:
        raise ValueError("--resize-width must be >= 320")
    if args.flow_resize_width < 320:
        raise ValueError("--flow-resize-width must be >= 320")
    if args.edge_grid < 2:
        raise ValueError("--edge-grid must be >= 2")
    if args.cut_guard_seconds < 0:
        raise ValueError("--cut-guard-seconds must be >= 0")
    if args.template_window_seconds <= 0:
        raise ValueError("--template-window-seconds must be > 0")
    if args.template_min_frames < 1:
        raise ValueError("--template-min-frames must be >= 1")
    if args.court_score_threshold > 1.0:
        raise ValueError("--court-score-threshold must be <= 1")
    if args.court_score_quantile <= 0 or args.court_score_quantile >= 1:
        raise ValueError("--court-score-quantile must be in (0,1)")
    if args.max_gap_fill_seconds < 0:
        raise ValueError("--max-gap-fill-seconds must be >= 0")
    if args.min_segment_seconds <= 0:
        raise ValueError("--min-segment-seconds must be > 0")
    if args.prob_threshold < 0 or args.prob_threshold > 1:
        raise ValueError("--prob-threshold must be in [0,1]")
    if args.max_hit_gap_seconds <= 0:
        raise ValueError("--max-hit-gap-seconds must be > 0")
    if args.min_hits_per_rally <= 0:
        raise ValueError("--min-hits-per-rally must be > 0")
    if args.min_rally_duration <= 0:
        raise ValueError("--min-rally-duration must be > 0")
    if args.interval_margin_seconds < 0:
        raise ValueError("--interval-margin-seconds must be >= 0")
    if args.min_valid_coverage < 0 or args.min_valid_coverage > 1:
        raise ValueError("--min-valid-coverage must be in [0,1]")
    if args.merge_split_min_duration_seconds <= 0:
        raise ValueError("--merge-split-min-duration-seconds must be > 0")
    if args.merge_split_max_valid_coverage < 0 or args.merge_split_max_valid_coverage > 1:
        raise ValueError("--merge-split-max-valid-coverage must be in [0,1]")
    if args.merge_split_min_gap_seconds <= 0:
        raise ValueError("--merge-split-min-gap-seconds must be > 0")
    if args.merge_split_min_hits_per_side < 2:
        raise ValueError("--merge-split-min-hits-per-side must be >= 2")
    if args.flow_roi_left < 0 or args.flow_roi_left >= 1:
        raise ValueError("--flow-roi-left must be in [0,1)")
    if args.flow_roi_right <= 0 or args.flow_roi_right > 1:
        raise ValueError("--flow-roi-right must be in (0,1]")
    if args.flow_roi_top < 0 or args.flow_roi_top >= 1:
        raise ValueError("--flow-roi-top must be in [0,1)")
    if args.flow_roi_bottom <= 0 or args.flow_roi_bottom > 1:
        raise ValueError("--flow-roi-bottom must be in (0,1]")
    if args.flow_roi_left >= args.flow_roi_right:
        raise ValueError("--flow-roi-left must be < --flow-roi-right")
    if args.flow_roi_top >= args.flow_roi_bottom:
        raise ValueError("--flow-roi-top must be < --flow-roi-bottom")
    if args.flow_threshold_quantile <= 0 or args.flow_threshold_quantile >= 1:
        raise ValueError("--flow-threshold-quantile must be in (0,1)")
    if args.tail_max_extend_seconds < 0:
        raise ValueError("--tail-max-extend-seconds must be >= 0")
    if args.tail_inactive_stop_seconds < 0:
        raise ValueError("--tail-inactive-stop-seconds must be >= 0")
    if args.tail_next_hit_guard_seconds < 0:
        raise ValueError("--tail-next-hit-guard-seconds must be >= 0")
    if args.tail_min_extend_seconds < 0:
        raise ValueError("--tail-min-extend-seconds must be >= 0")
    if args.round_decimals < 0:
        raise ValueError("--round-decimals must be >= 0")

def _robust_step_seconds(timeline: np.ndarray, fallback: float) -> float:
    if timeline.size < 2:
        return float(fallback)
    d = np.diff(timeline)
    d = d[d > 1e-6]
    if d.size == 0:
        return float(fallback)
    return float(np.median(d))


def _hist_hs(frame_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256]).astype(np.float32).flatten()
    s = float(hist.sum())
    if s > 1e-8:
        hist /= s
    return hist


def _edge_grid(gray: np.ndarray, grid: int) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 60, 140)
    h, w = edges.shape[:2]
    vec: List[float] = []
    for gy in range(grid):
        y0 = int(round((gy / grid) * h))
        y1 = int(round(((gy + 1) / grid) * h))
        y1 = max(y1, y0 + 1)
        for gx in range(grid):
            x0 = int(round((gx / grid) * w))
            x1 = int(round(((gx + 1) / grid) * w))
            x1 = max(x1, x0 + 1)
            patch = edges[y0:y1, x0:x1]
            vec.append(float(np.mean(patch > 0)))
    return np.asarray(vec, dtype=np.float32)


def _hist_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(max(0.0, 1.0 - float(np.minimum(a, b).sum())))


def _edge_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def _clip01(v: float) -> float:
    return float(min(1.0, max(0.0, v)))


def _auto_threshold(scores: np.ndarray, z: float, abs_floor: float) -> float:
    if scores.size <= 4:
        return float(abs_floor)
    s = scores[np.isfinite(scores)]
    if s.size <= 4:
        return float(abs_floor)
    med = float(np.median(s))
    mad = float(np.median(np.abs(s - med)))
    sigma = max(1e-4, 1.4826 * mad)
    return float(max(abs_floor, med + z * sigma))


def _resize_keep_aspect(frame: np.ndarray, width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= 0 or h <= 0 or w == width:
        return frame
    scale = float(width) / float(w)
    out_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (width, out_h), interpolation=cv2.INTER_AREA)


def _timeline_to_intervals(mask: np.ndarray, timeline: np.ndarray, step_seconds: float) -> List[Tuple[float, float]]:
    intervals = fgi.mask_to_intervals(mask=mask, timeline=timeline, step=step_seconds)
    out: List[Tuple[float, float]] = []
    for s, e in intervals:
        if e > s:
            out.append((float(s), float(e)))
    return out


def _find_next_time(sorted_times: Sequence[float], t: float) -> Optional[float]:
    import bisect

    idx = bisect.bisect_right(sorted_times, float(t))
    if idx >= len(sorted_times):
        return None
    return float(sorted_times[idx])


def _window_has_cut(timeline: np.ndarray, cut_mask: np.ndarray, start_sec: float, end_sec: float) -> bool:
    if timeline.size == 0 or cut_mask.size == 0:
        return False
    left = int(np.searchsorted(timeline, float(start_sec), side="left"))
    right = int(np.searchsorted(timeline, float(end_sec), side="right"))
    left = max(0, min(left, len(cut_mask)))
    right = max(left, min(right, len(cut_mask)))
    if right <= left:
        return False
    return bool(np.any(cut_mask[left:right]))


def _hit_valid_ratio(
    hit_times: Sequence[float],
    intervals: Sequence[Tuple[float, float]],
    margin: float,
) -> float:
    if not hit_times:
        return 0.0
    if not intervals:
        return 1.0
    valid = 0
    for t in hit_times:
        if sr.point_in_intervals(float(t), intervals, margin=float(margin)):
            valid += 1
    return float(valid) / float(len(hit_times))


def split_camera_cut_low_coverage_rallies(
    rallies: List[Dict[str, float]],
    timeline: np.ndarray,
    cut_mask: np.ndarray,
    intervals: Sequence[Tuple[float, float]],
    interval_margin_seconds: float,
    min_duration_seconds: float,
    max_valid_coverage: float,
    min_gap_seconds: float,
    min_hits_per_side: int,
) -> Tuple[List[Dict[str, float]], Dict[str, float]]:
    out: List[Dict[str, float]] = []
    stats = {
        "enabled": True,
        "num_candidates": 0,
        "num_split": 0,
        "num_rallies_before": int(len(rallies)),
        "num_rallies_after": int(len(rallies)),
        "max_split_gap_seconds": 0.0,
    }

    for row in rallies:
        r = dict(row)
        start_t = float(r.get("start_sec", 0.0))
        end_t = float(r.get("end_sec", start_t))
        duration = max(0.0, end_t - start_t)
        valid_cov = float(r.get("valid_coverage", 1.0))
        hit_times = sorted(float(t) for t in r.get("hit_times", []))

        has_cut = _window_has_cut(
            timeline=timeline,
            cut_mask=cut_mask,
            start_sec=start_t,
            end_sec=end_t,
        )
        eligible = (
            has_cut
            and duration >= float(min_duration_seconds)
            and valid_cov <= float(max_valid_coverage)
            and len(hit_times) >= int(min_hits_per_side) * 2
        )
        if not eligible:
            out.append(r)
            continue

        gaps: List[float] = []
        for i in range(len(hit_times) - 1):
            gaps.append(float(hit_times[i + 1] - hit_times[i]))
        if not gaps:
            out.append(r)
            continue

        stats["num_candidates"] = int(stats["num_candidates"]) + 1

        cand: List[Tuple[float, int, float, List[float], List[float]]] = []
        for split_idx, split_gap in enumerate(gaps):
            if split_gap < float(min_gap_seconds):
                continue
            left_hits = hit_times[: split_idx + 1]
            right_hits = hit_times[split_idx + 1 :]
            if len(left_hits) < int(min_hits_per_side) or len(right_hits) < int(min_hits_per_side):
                continue

            left_cov = _hit_valid_ratio(
                hit_times=left_hits,
                intervals=intervals,
                margin=float(interval_margin_seconds),
            )
            right_cov = _hit_valid_ratio(
                hit_times=right_hits,
                intervals=intervals,
                margin=float(interval_margin_seconds),
            )
            balance = float(min(len(left_hits), len(right_hits))) / float(max(len(left_hits), len(right_hits)))
            gain = (left_cov - valid_cov) + (right_cov - valid_cov)
            score = float(left_cov + right_cov + 0.20 * balance + 0.25 * gain)
            cand.append((score, split_idx, float(split_gap), left_hits, right_hits))

        if not cand:
            out.append(r)
            continue

        cand.sort(key=lambda x: x[0], reverse=True)
        _, split_idx, split_gap, left_hits, right_hits = cand[0]

        stats["num_split"] = int(stats["num_split"]) + 1
        stats["max_split_gap_seconds"] = max(float(stats["max_split_gap_seconds"]), float(split_gap))

        for part_idx, part_hits in enumerate([left_hits, right_hits]):
            rr = dict(r)
            rr["start_sec"] = float(part_hits[0])
            rr["end_sec"] = float(part_hits[-1])
            rr["duration_sec"] = max(1e-6, float(rr["end_sec"] - rr["start_sec"]))
            rr["num_hits"] = int(len(part_hits))
            rr["density"] = float(rr["num_hits"]) / float(rr["duration_sec"])
            rr["hit_times"] = [float(x) for x in part_hits]
            rr["split_from_merged"] = True
            rr["split_gap_seconds"] = float(split_gap)
            rr["split_part_index"] = int(part_idx)
            out.append(rr)

    stats["num_rallies_after"] = int(len(out))
    return out, stats
def run_audio_hit_extraction(args, video_path: Path, output_csv: Path, output_json: Path):
    cmd: List[str] = [
        sys.executable,
        "-u",
        str(ROOT_DIR / "scripts" / "extract_hit_events_only.py"),
        "--video",
        str(video_path),
        "--output-csv",
        str(output_csv),
        "--output-json",
        str(output_json),
        "--checkpoint",
        str(args.checkpoint),
        "--threshold",
        str(float(args.audio_threshold)),
        "--event-min-gap-seconds",
        str(float(args.event_min_gap_seconds)),
        "--patch-hop-seconds",
        str(float(args.patch_hop_seconds)),
        "--expand-seconds",
        str(float(args.expand_seconds)),
        "--highpass-hz",
        str(float(args.highpass_hz)),
        "--candidate-score-mode",
        str(args.candidate_score_mode),
        "--candidate-onset-weight",
        str(float(args.candidate_onset_weight)),
        "--candidate-energy-weight",
        str(float(args.candidate_energy_weight)),
        "--candidate-quantile",
        str(float(args.candidate_quantile)),
        "--candidate-min-quantile",
        str(float(args.candidate_min_quantile)),
        "--candidate-min-gap-seconds",
        str(float(args.candidate_min_gap_seconds)),
        "--candidate-max-region-ms",
        str(float(args.candidate_max_region_ms)),
        "--candidate-auto-relax",
        "--candidate-min-peaks",
        str(int(args.candidate_min_peaks)),
        "--candidate-offset-seconds",
        str(float(args.candidate_offset_seconds)),
        "--candidate-highpass-hz",
        str(float(args.candidate_highpass_hz)),
        "--candidate-radius-seconds",
        str(float(args.candidate_radius_seconds)),
    ]
    if args.audio_cpu:
        cmd.append("--cpu")
    if args.audio_v3_backbone:
        cmd.append("--v3-backbone")
    subprocess.run(cmd, check=True)


def analyze_visual_gameplay(args, video_path: Path) -> VisualAnalysis:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 1e-6:
        raise RuntimeError(f"Invalid FPS from video: {video_path}")
    duration = float(total_frames / fps) if total_frames > 0 else 0.0

    frame_step = max(1, int(round(float(args.frame_step_seconds) * fps)))
    timeline: List[float] = []
    hist_list: List[np.ndarray] = []
    edge_list: List[np.ndarray] = []
    cut_scores: List[float] = []

    idx = 0
    prev_hist: Optional[np.ndarray] = None
    prev_edge: Optional[np.ndarray] = None
    max_time = float(args.max_seconds) if args.max_seconds > 0 else float("inf")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t_sec = float(idx / fps)
        if t_sec > max_time:
            break
        if (idx % frame_step) != 0:
            idx += 1
            continue

        fr = _resize_keep_aspect(frame, int(args.resize_width))
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        cur_hist = _hist_hs(fr)
        cur_edge = _edge_grid(gray, int(args.edge_grid))

        if prev_hist is None:
            score = 0.0
        else:
            hdist = _hist_distance(prev_hist, cur_hist)
            edist = _edge_distance(prev_edge, cur_edge) if prev_edge is not None else 0.0
            score = float(0.64 * hdist + 0.36 * edist)

        timeline.append(t_sec)
        hist_list.append(cur_hist)
        edge_list.append(cur_edge)
        cut_scores.append(score)
        prev_hist = cur_hist
        prev_edge = cur_edge
        idx += 1

    cap.release()

    if not timeline:
        raise RuntimeError("No sampled frames were extracted from video.")

    t_arr = np.asarray(timeline, dtype=np.float64)
    h_arr = np.stack(hist_list, axis=0).astype(np.float32)
    e_arr = np.stack(edge_list, axis=0).astype(np.float32)
    c_arr = np.asarray(cut_scores, dtype=np.float32)
    step_sec = _robust_step_seconds(t_arr, fallback=float(args.frame_step_seconds))

    cut_thr = _auto_threshold(c_arr[1:], z=float(args.cut_z_threshold), abs_floor=float(args.cut_abs_threshold))
    cut_mask = c_arr >= cut_thr
    if cut_mask.size > 0:
        cut_mask[0] = False

    guard_steps = int(round(max(0.0, float(args.cut_guard_seconds)) / step_sec))
    cut_guard = np.zeros_like(cut_mask, dtype=bool)
    if guard_steps > 0:
        cut_idx = np.where(cut_mask)[0]
        for i in cut_idx:
            lo = max(0, int(i) - guard_steps)
            hi = min(len(cut_guard), int(i) + guard_steps + 1)
            cut_guard[lo:hi] = True
    else:
        cut_guard = cut_mask.copy()

    stable = (~cut_guard) & (t_arr <= float(args.template_window_seconds))
    stable_ids = np.where(stable)[0]
    if stable_ids.size < int(args.template_min_frames):
        stable_ids = np.where(~cut_guard)[0]
    if stable_ids.size < int(args.template_min_frames):
        stable_ids = np.arange(len(t_arr), dtype=np.int32)

    tpl_hist = np.median(h_arr[stable_ids], axis=0).astype(np.float32)
    hs = float(tpl_hist.sum())
    if hs > 1e-8:
        tpl_hist /= hs
    tpl_edge = np.median(e_arr[stable_ids], axis=0).astype(np.float32)

    court_scores = np.zeros(len(t_arr), dtype=np.float32)
    for i in range(len(t_arr)):
        hist_sim = 1.0 - _hist_distance(h_arr[i], tpl_hist)
        edge_sim = 1.0 - _edge_distance(e_arr[i], tpl_edge)
        court_scores[i] = float(0.70 * _clip01(hist_sim) + 0.30 * _clip01(edge_sim))

    if float(args.court_score_threshold) > 0:
        score_thr = float(args.court_score_threshold)
    else:
        valid_base = court_scores[~cut_guard] if np.any(~cut_guard) else court_scores
        if valid_base.size == 0:
            score_thr = 0.5
        else:
            q = float(np.quantile(valid_base, float(args.court_score_quantile)))
            score_thr = float(np.clip(q, 0.40, 0.82))
        for _ in range(6):
            probe = (court_scores >= score_thr) & (~cut_guard)
            ratio = float(np.mean(probe)) if probe.size > 0 else 0.0
            if ratio < 0.16 and score_thr > 0.34:
                score_thr -= 0.03
                continue
            if ratio > 0.92 and score_thr < 0.90:
                score_thr += 0.03
                continue
            break

    raw_mask = (court_scores >= score_thr) & (~cut_guard)
    fill_steps = int(round(max(0.0, float(args.max_gap_fill_seconds)) / step_sec))
    min_steps = max(1, int(round(float(args.min_segment_seconds) / step_sec)))
    mask = fgi.fill_short_false_gaps(raw_mask, fill_steps)
    mask = fgi.remove_short_true_segments(mask, min_steps)
    intervals = _timeline_to_intervals(mask=mask, timeline=t_arr, step_seconds=step_sec)

    return VisualAnalysis(
        fps=fps,
        frame_step=frame_step,
        step_seconds=step_sec,
        total_frames=total_frames,
        duration_seconds=duration,
        timeline=t_arr,
        cut_scores=c_arr,
        cut_mask=cut_mask,
        cut_guard_mask=cut_guard,
        court_scores=court_scores,
        gameplay_mask=mask,
        gameplay_intervals=intervals,
        court_score_threshold=score_thr,
        cut_score_threshold=cut_thr,
    )

def analyze_flow(args, video_path: Path, fps: float, frame_step: int, max_seconds: float) -> FlowAnalysis:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for flow: {video_path}")

    timeline: List[float] = []
    values: List[float] = []

    idx = 0
    prev_gray: Optional[np.ndarray] = None
    roi_xyxy: Optional[Tuple[int, int, int, int]] = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t_sec = float(idx / fps)
        if t_sec > max_seconds:
            break
        if (idx % frame_step) != 0:
            idx += 1
            continue

        fr = _resize_keep_aspect(frame, int(args.flow_resize_width))
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        if roi_xyxy is None:
            x0 = int(round(float(args.flow_roi_left) * w))
            x1 = int(round(float(args.flow_roi_right) * w))
            y0 = int(round(float(args.flow_roi_top) * h))
            y1 = int(round(float(args.flow_roi_bottom) * h))
            x0 = max(0, min(x0, w - 2))
            x1 = max(x0 + 1, min(x1, w))
            y0 = max(0, min(y0, h - 2))
            y1 = max(y0 + 1, min(y1, h))
            roi_xyxy = (x0, y0, x1, y1)

        if prev_gray is None:
            flow_val = 0.0
        else:
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray,
                gray,
                None,
                0.5,
                3,
                15,
                2,
                5,
                1.2,
                0,
            )
            mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
            x0, y0, x1, y1 = roi_xyxy
            roi = mag[y0:y1, x0:x1]
            flow_val = float(np.mean(roi)) if roi.size > 0 else float(np.mean(mag))

        timeline.append(t_sec)
        values.append(flow_val)
        prev_gray = gray
        idx += 1

    cap.release()
    if not timeline:
        raise RuntimeError("No sampled frames for optical-flow analysis.")
    t_arr = np.asarray(timeline, dtype=np.float64)
    v_arr = np.asarray(values, dtype=np.float32)
    step_sec = _robust_step_seconds(t_arr, fallback=max(1e-3, float(args.frame_step_seconds)))

    if float(args.flow_active_threshold) > 0:
        thr = float(args.flow_active_threshold)
    else:
        vv = v_arr[np.isfinite(v_arr)]
        if vv.size == 0:
            thr = 0.0
        else:
            q = float(np.quantile(vv, float(args.flow_threshold_quantile)))
            med = float(np.median(vv))
            thr = float(max(1e-4, 0.65 * q + 0.35 * med))

    active = v_arr >= thr
    fill_steps = int(round(max(0.0, float(args.flow_max_gap_fill_seconds)) / step_sec))
    min_steps = max(1, int(round(max(0.0, float(args.flow_min_active_seconds)) / step_sec)))
    active = fgi.fill_short_false_gaps(active, fill_steps)
    active = fgi.remove_short_true_segments(active, min_steps)
    return FlowAnalysis(
        timeline=t_arr,
        flow_values=v_arr,
        active_mask=active,
        threshold=thr,
        roi_xyxy=roi_xyxy if roi_xyxy is not None else (0, 0, 1, 1),
        step_seconds=step_sec,
    )


def extend_rallies_with_flow_tail(
    rallies: List[Dict[str, float]],
    hit_events_all: Sequence[Dict[str, float]],
    flow: Optional[FlowAnalysis],
    gameplay_intervals: Sequence[Tuple[float, float]],
    tail_max_extend_seconds: float,
    tail_inactive_stop_seconds: float,
    tail_next_hit_guard_seconds: float,
    tail_min_extend_seconds: float,
) -> Tuple[List[Dict[str, float]], Dict[str, float]]:
    if flow is None or len(rallies) == 0 or float(tail_max_extend_seconds) <= 0:
        out = []
        for row in rallies:
            r = dict(row)
            r["tail_flow_used"] = False
            r["tail_extended_by_flow_sec"] = 0.0
            r["tail_extended_to_sec"] = float(r.get("end_sec", 0.0))
            out.append(r)
        return out, {
            "enabled": bool(flow is not None),
            "num_rallies_extended": 0,
            "total_extension_sec": 0.0,
            "max_extension_sec": 0.0,
        }

    all_hit_times = sorted(float(e.get("time_sec", 0.0)) for e in hit_events_all)
    t_arr = flow.timeline
    active = flow.active_mask
    step = flow.step_seconds
    max_t = float(t_arr[-1] + step) if t_arr.size > 0 else 0.0

    extended_cnt = 0
    total_ext = 0.0
    out: List[Dict[str, float]] = []

    for row in rallies:
        r = dict(row)
        start_t = float(r["start_sec"])
        end_t = float(r["end_sec"])

        cap_t = min(max_t, end_t + float(tail_max_extend_seconds))
        next_hit = _find_next_time(all_hit_times, end_t)
        if next_hit is not None:
            cap_t = min(cap_t, float(next_hit) - float(tail_next_hit_guard_seconds))

        iv = sr.best_interval_for_window(start_t, end_t, gameplay_intervals)
        if iv is not None:
            cap_t = min(cap_t, float(iv[1]))

        if cap_t <= end_t + 1e-6:
            r["tail_flow_used"] = False
            r["tail_extended_by_flow_sec"] = 0.0
            r["tail_extended_to_sec"] = end_t
            out.append(r)
            continue

        left = int(np.searchsorted(t_arr, end_t, side="left"))
        right = int(np.searchsorted(t_arr, cap_t, side="right"))
        left = max(0, min(left, len(t_arr)))
        right = max(left, min(right, len(t_arr)))

        new_end = end_t
        inactive_run = 0.0
        used = False
        for i in range(left, right):
            dt = step if i == left else float(max(1e-4, t_arr[i] - t_arr[i - 1]))
            if bool(active[i]):
                used = True
                inactive_run = 0.0
                new_end = max(new_end, float(t_arr[i] + step))
            else:
                inactive_run += dt
                if inactive_run >= float(tail_inactive_stop_seconds):
                    break

        new_end = min(new_end, cap_t)
        delta = max(0.0, new_end - end_t)
        if delta < float(tail_min_extend_seconds):
            used = False
            delta = 0.0
            new_end = end_t
        else:
            r["end_sec"] = new_end
            r["duration_sec"] = max(1e-6, float(new_end - start_t))
            r["density"] = float(r["num_hits"]) / float(r["duration_sec"])

        r["tail_flow_used"] = bool(used)
        r["tail_extended_by_flow_sec"] = float(delta)
        r["tail_extended_to_sec"] = float(new_end)
        out.append(r)
        if delta > 0:
            extended_cnt += 1
            total_ext += delta

    max_ext = max((float(r.get("tail_extended_by_flow_sec", 0.0)) for r in out), default=0.0)
    return out, {
        "enabled": True,
        "num_rallies_extended": int(extended_cnt),
        "total_extension_sec": float(total_ext),
        "max_extension_sec": float(max_ext),
    }


def save_intervals_csv(intervals: Sequence[Tuple[float, float]], output_csv: Path):
    fgi.save_intervals_csv(list(intervals), output_csv)

def main():
    args = parse_args()
    validate_args(args)

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gameplay_csv = Path(args.gameplay_csv) if args.gameplay_csv else (out_dir / f"{video_path.stem}.light.gameplay.csv")
    rallies_json = Path(args.rallies_json) if args.rallies_json else (out_dir / f"{video_path.stem}.light.rallies.json")
    rallies_csv = Path(args.rallies_csv) if args.rallies_csv else (out_dir / f"{video_path.stem}.light.rallies.csv")
    hit_csv = Path(args.hit_events_csv) if args.hit_events_csv else (out_dir / f"{video_path.stem}.hit_events.csv")
    hit_json = Path(args.hit_events_json) if args.hit_events_json else (out_dir / f"{video_path.stem}.hit_events.json")
    debug_json = Path(args.debug_json) if args.debug_json else None

    # 1) Visual gameplay intervals
    visual = analyze_visual_gameplay(args, video_path)
    save_intervals_csv(visual.gameplay_intervals, gameplay_csv)
    print(
        f"[Gameplay] intervals={len(visual.gameplay_intervals)} "
        f"ratio={float(np.mean(visual.gameplay_mask)):.3f} "
        f"cut_thr={visual.cut_score_threshold:.4f} court_thr={visual.court_score_threshold:.4f}"
    )
    print(f"[Output] {gameplay_csv}")

    # 2) Audio hits
    if args.extract_audio_always or (not hit_csv.exists()):
        run_audio_hit_extraction(args, video_path=video_path, output_csv=hit_csv, output_json=hit_json)

    hit_events_all = sr.load_hit_events_from_csv(hit_csv, prob_threshold=float(args.prob_threshold))
    if not hit_events_all:
        raise RuntimeError("No hit events after filtering. Check hit CSV or lower thresholds.")

    intervals = list(visual.gameplay_intervals)
    gate_mode = str(args.gameplay_gate_mode).lower()
    if not intervals:
        gate_mode = "off"

    if gate_mode == "hard":
        hit_events = sr.filter_hit_events_by_intervals(
            hit_events_all,
            intervals=intervals,
            margin=float(args.interval_margin_seconds),
        )
    else:
        hit_events = list(hit_events_all)

    if len(hit_events) == 0:
        raise RuntimeError(
            "No hit events left after gameplay gating. Try gameplay-gate-mode=soft/off or larger interval margin."
        )

    # 3) Audio-first clustering (trajectory-independent)
    rallies, bridge_stats = sr.cluster_rallies(
        hit_events=hit_events,
        max_gap_seconds=float(args.max_hit_gap_seconds),
        min_hits=int(args.min_hits_per_rally),
        min_duration=float(args.min_rally_duration),
        internal_split_gap_seconds=float(args.internal_split_gap_seconds),
        internal_split_max_side_hits=int(args.internal_split_max_side_hits),
        internal_split_min_cluster_hits=int(args.internal_split_min_cluster_hits),
        motion_activity=None,
        motion_bridge_enabled=False,
        motion_bridge_min_gap_seconds=float(args.max_hit_gap_seconds) + 0.6,
        motion_bridge_max_gap_seconds=float(args.max_hit_gap_seconds) + 2.0,
        motion_bridge_min_active_ratio=0.0,
        motion_bridge_max_active_ratio=1.0,
        motion_bridge_min_presence_ratio=0.0,
        motion_bridge_min_active_bins=1,
        motion_bridge_min_presence_bins=1,
        motion_bridge_max_side_hits=99,
        motion_bridge_allow_tiny_pair=True,
        motion_bridge_pause_seconds=0.0,
    )
    rallies_before_coverage = len(rallies)

    if intervals:
        rallies = sr.annotate_rallies_with_gameplay_coverage(
            rallies=rallies,
            intervals=intervals,
            margin=float(args.interval_margin_seconds),
        )
        if gate_mode == "soft":
            rallies = sr.filter_rallies_by_valid_coverage(
                rallies=rallies,
                min_valid_coverage=float(args.min_valid_coverage),
            )
    else:
        for r in rallies:
            r["valid_hit_count"] = int(r["num_hits"])
            r["valid_hit_ratio"] = 1.0
            r["valid_overlap_sec"] = float(r["duration_sec"])
            r["valid_time_ratio"] = 1.0
            r["valid_coverage"] = 1.0

    merge_split_stats = {
        "enabled": bool(args.merge_split_camera_cut),
        "num_candidates": 0,
        "num_split": 0,
        "num_rallies_before": int(len(rallies)),
        "num_rallies_after": int(len(rallies)),
        "max_split_gap_seconds": 0.0,
    }
    if args.merge_split_camera_cut and len(rallies) > 0:
        rallies, merge_split_stats = split_camera_cut_low_coverage_rallies(
            rallies=rallies,
            timeline=visual.timeline,
            cut_mask=visual.cut_mask,
            intervals=intervals,
            interval_margin_seconds=float(args.interval_margin_seconds),
            min_duration_seconds=float(args.merge_split_min_duration_seconds),
            max_valid_coverage=float(args.merge_split_max_valid_coverage),
            min_gap_seconds=float(args.merge_split_min_gap_seconds),
            min_hits_per_side=int(args.merge_split_min_hits_per_side),
        )
        if int(merge_split_stats.get("num_split", 0)) > 0:
            if intervals:
                rallies = sr.annotate_rallies_with_gameplay_coverage(
                    rallies=rallies,
                    intervals=intervals,
                    margin=float(args.interval_margin_seconds),
                )
                if gate_mode == "soft":
                    rallies = sr.filter_rallies_by_valid_coverage(
                        rallies=rallies,
                        min_valid_coverage=float(args.min_valid_coverage),
                    )
            else:
                for r in rallies:
                    r["valid_hit_count"] = int(r["num_hits"])
                    r["valid_hit_ratio"] = 1.0
                    r["valid_overlap_sec"] = float(r["duration_sec"])
                    r["valid_time_ratio"] = 1.0
                    r["valid_coverage"] = 1.0
            merge_split_stats["num_rallies_after"] = int(len(rallies))
    # 4) Flow-based tail extension
    flow: Optional[FlowAnalysis] = None
    flow_stats = {
        "enabled": False,
        "num_rallies_extended": 0,
        "total_extension_sec": 0.0,
        "max_extension_sec": 0.0,
    }
    if args.flow_tail and len(rallies) > 0:
        max_sec = float(args.max_seconds) if args.max_seconds > 0 else float("inf")
        flow = analyze_flow(
            args,
            video_path=video_path,
            fps=visual.fps,
            frame_step=visual.frame_step,
            max_seconds=max_sec,
        )
        rallies, flow_stats = extend_rallies_with_flow_tail(
            rallies=rallies,
            hit_events_all=hit_events_all,
            flow=flow,
            gameplay_intervals=intervals,
            tail_max_extend_seconds=float(args.tail_max_extend_seconds),
            tail_inactive_stop_seconds=float(args.tail_inactive_stop_seconds),
            tail_next_hit_guard_seconds=float(args.tail_next_hit_guard_seconds),
            tail_min_extend_seconds=float(args.tail_min_extend_seconds),
        )
    else:
        for r in rallies:
            r["tail_flow_used"] = False
            r["tail_extended_by_flow_sec"] = 0.0
            r["tail_extended_to_sec"] = float(r["end_sec"])

    # 5) Attach cut flag and clip bounds
    for r in rallies:
        r["camera_cut"] = bool(
            _window_has_cut(
                timeline=visual.timeline,
                cut_mask=visual.cut_mask,
                start_sec=float(r.get("start_sec", 0.0)),
                end_sec=float(r.get("end_sec", 0.0)),
            )
        )

    rallies = sr.reindex_rally_ids(rallies)
    video_duration = float(args.video_duration_seconds)
    if video_duration <= 0:
        video_duration = float(visual.duration_seconds)
    rallies = sr.enrich_clip_bounds(
        rallies=rallies,
        pre_pad_seconds=float(args.pre_pad_seconds),
        post_pad_seconds=float(args.post_pad_seconds),
        video_duration_seconds=float(video_duration),
        gameplay_intervals=intervals,
        clamp_to_gameplay_interval=bool(args.clamp_to_gameplay_interval),
    )

    # 6) Save outputs
    sr.save_rallies_csv(rallies, rallies_csv, decimals=int(args.round_decimals))
    payload = {
        "source_video": str(video_path),
        "source_hit_events_csv": str(hit_csv),
        "source_gameplay_intervals_csv": str(gameplay_csv),
        "params": {
            "frame_step_seconds": float(args.frame_step_seconds),
            "max_seconds": float(args.max_seconds),
            "cut_z_threshold": float(args.cut_z_threshold),
            "cut_abs_threshold": float(args.cut_abs_threshold),
            "cut_guard_seconds": float(args.cut_guard_seconds),
            "court_score_threshold": float(visual.court_score_threshold),
            "court_score_quantile": float(args.court_score_quantile),
            "max_gap_fill_seconds": float(args.max_gap_fill_seconds),
            "min_segment_seconds": float(args.min_segment_seconds),
            "gameplay_gate_mode": gate_mode,
            "interval_margin_seconds": float(args.interval_margin_seconds),
            "min_valid_coverage": float(args.min_valid_coverage),
            "max_hit_gap_seconds": float(args.max_hit_gap_seconds),
            "min_hits_per_rally": int(args.min_hits_per_rally),
            "min_rally_duration": float(args.min_rally_duration),
            "internal_split_gap_seconds": float(args.internal_split_gap_seconds),
            "internal_split_max_side_hits": int(args.internal_split_max_side_hits),
            "internal_split_min_cluster_hits": int(args.internal_split_min_cluster_hits),
            "flow_tail_enabled": bool(args.flow_tail),
            "flow_threshold": float(flow.threshold) if flow is not None else 0.0,
            "tail_max_extend_seconds": float(args.tail_max_extend_seconds),
            "tail_inactive_stop_seconds": float(args.tail_inactive_stop_seconds),
            "tail_next_hit_guard_seconds": float(args.tail_next_hit_guard_seconds),
            "tail_min_extend_seconds": float(args.tail_min_extend_seconds),
            "pre_pad_seconds": float(args.pre_pad_seconds),
            "post_pad_seconds": float(args.post_pad_seconds),
            "video_duration_seconds": float(video_duration),
            "clamp_to_gameplay_interval": bool(args.clamp_to_gameplay_interval),
            "round_decimals": int(args.round_decimals),
            "merge_split_camera_cut": bool(args.merge_split_camera_cut),
            "merge_split_min_duration_seconds": float(args.merge_split_min_duration_seconds),
            "merge_split_max_valid_coverage": float(args.merge_split_max_valid_coverage),
            "merge_split_min_gap_seconds": float(args.merge_split_min_gap_seconds),
            "merge_split_min_hits_per_side": int(args.merge_split_min_hits_per_side),
        },
        "visual_stats": {
            "fps": float(visual.fps),
            "frame_step": int(visual.frame_step),
            "step_seconds": float(visual.step_seconds),
            "total_frames": int(visual.total_frames),
            "duration_seconds": float(visual.duration_seconds),
            "num_sampled_frames": int(len(visual.timeline)),
            "num_cut_bins": int(np.sum(visual.cut_mask)),
            "num_cut_guard_bins": int(np.sum(visual.cut_guard_mask)),
            "num_gameplay_bins": int(np.sum(visual.gameplay_mask)),
            "gameplay_valid_ratio": float(np.mean(visual.gameplay_mask)),
            "cut_score_threshold": float(visual.cut_score_threshold),
            "court_score_threshold": float(visual.court_score_threshold),
        },
        "flow_stats": {
            "enabled": bool(flow is not None),
            "threshold": float(flow.threshold) if flow is not None else 0.0,
            "step_seconds": float(flow.step_seconds) if flow is not None else 0.0,
            "num_active_bins": int(np.sum(flow.active_mask)) if flow is not None else 0,
            "roi_xyxy": list(flow.roi_xyxy) if flow is not None else [],
            "num_rallies_extended": int(flow_stats.get("num_rallies_extended", 0)),
            "total_extension_sec": round(float(flow_stats.get("total_extension_sec", 0.0)), int(args.round_decimals)),
            "max_extension_sec": round(float(flow_stats.get("max_extension_sec", 0.0)), int(args.round_decimals)),
        },
        "motion_bridge_stats": bridge_stats,
        "merge_split_stats": {
            "enabled": bool(merge_split_stats.get("enabled", False)),
            "num_candidates": int(merge_split_stats.get("num_candidates", 0)),
            "num_split": int(merge_split_stats.get("num_split", 0)),
            "num_rallies_before": int(merge_split_stats.get("num_rallies_before", len(rallies))),
            "num_rallies_after": int(merge_split_stats.get("num_rallies_after", len(rallies))),
            "max_split_gap_seconds": round(float(merge_split_stats.get("max_split_gap_seconds", 0.0)), int(args.round_decimals)),
        },
        "num_hit_events_all": int(len(hit_events_all)),
        "num_hit_events_after_gameplay_filter": int(len(hit_events)),
        "num_gameplay_intervals": int(len(intervals)),
        "num_rallies_before_coverage_filter": int(rallies_before_coverage),
        "num_rallies": int(len(rallies)),
        "gameplay_intervals": [
            [round(float(s), int(args.round_decimals)), round(float(e), int(args.round_decimals))]
            for s, e in intervals
        ],
        "rally": [
            [round(float(r["start_sec"]), int(args.round_decimals)), round(float(r["end_sec"]), int(args.round_decimals))]
            for r in rallies
        ],
        "rally_clip": [
            [round(float(r["clip_start_sec"]), int(args.round_decimals)), round(float(r["clip_end_sec"]), int(args.round_decimals))]
            for r in rallies
        ],
        "rallies": [
            {
                "rally_id": int(r["rally_id"]),
                "cluster_id": int(r["cluster_id"]),
                "start_sec": round(float(r["start_sec"]), int(args.round_decimals)),
                "end_sec": round(float(r["end_sec"]), int(args.round_decimals)),
                "duration_sec": round(float(r["duration_sec"]), int(args.round_decimals)),
                "clip_start_sec": round(float(r["clip_start_sec"]), int(args.round_decimals)),
                "clip_end_sec": round(float(r["clip_end_sec"]), int(args.round_decimals)),
                "clip_duration_sec": round(float(r["clip_duration_sec"]), int(args.round_decimals)),
                "num_hits": int(r["num_hits"]),
                "density": round(float(r["density"]), 6),
                "mean_p_hit": round(float(r["mean_p_hit"]), 6),
                "max_p_hit": round(float(r["max_p_hit"]), 6),
                "valid_hit_count": int(r.get("valid_hit_count", 0)),
                "valid_hit_ratio": round(float(r.get("valid_hit_ratio", 0.0)), 6),
                "valid_overlap_sec": round(float(r.get("valid_overlap_sec", 0.0)), int(args.round_decimals)),
                "valid_time_ratio": round(float(r.get("valid_time_ratio", 0.0)), 6),
                "valid_coverage": round(float(r.get("valid_coverage", 0.0)), 6),
                "camera_cut": bool(r.get("camera_cut", False)),
                "tail_flow_used": bool(r.get("tail_flow_used", False)),
                "tail_extended_by_flow_sec": round(float(r.get("tail_extended_by_flow_sec", 0.0)), int(args.round_decimals)),
                "tail_extended_to_sec": round(float(r.get("tail_extended_to_sec", r["end_sec"])), int(args.round_decimals)),
                "matched_interval_start": round(float(r.get("matched_interval_start", -1.0)), int(args.round_decimals)),
                "matched_interval_end": round(float(r.get("matched_interval_end", -1.0)), int(args.round_decimals)),
                "hit_times": [round(float(t), int(args.round_decimals)) for t in r["hit_times"]],
            }
            for r in rallies
        ],
    }
    rallies_json.parent.mkdir(parents=True, exist_ok=True)
    rallies_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if debug_json is not None:
        dbg = {
            "source_video": str(video_path),
            "timeline_step_seconds": float(visual.step_seconds),
            "timeline_points": int(len(visual.timeline)),
            "cut_score_threshold": float(visual.cut_score_threshold),
            "court_score_threshold": float(visual.court_score_threshold),
            "cut_times_sec": [round(float(visual.timeline[i]), 3) for i in np.where(visual.cut_mask)[0].tolist()],
            "cut_guard_ratio": float(np.mean(visual.cut_guard_mask)),
            "gameplay_valid_ratio": float(np.mean(visual.gameplay_mask)),
            "gameplay_intervals": [[round(float(s), 3), round(float(e), 3)] for s, e in visual.gameplay_intervals],
        }
        if flow is not None:
            dbg["flow_threshold"] = float(flow.threshold)
            dbg["flow_roi_xyxy"] = list(flow.roi_xyxy)
        debug_json.parent.mkdir(parents=True, exist_ok=True)
        debug_json.write_text(json.dumps(dbg, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[Output] {debug_json}")

    print(
        f"[Done] hits_all={len(hit_events_all)} hits_after_filter={len(hit_events)} "
        f"rallies_before_coverage={rallies_before_coverage} rallies={len(rallies)} "
        f"gate_mode={gate_mode} flow_tail_extended={int(flow_stats.get('num_rallies_extended', 0))} split_merged={int(merge_split_stats.get('num_split', 0))}"
    )
    print(f"[Output] {gameplay_csv}")
    print(f"[Output] {rallies_json}")
    print(f"[Output] {rallies_csv}")


if __name__ == "__main__":
    main()









