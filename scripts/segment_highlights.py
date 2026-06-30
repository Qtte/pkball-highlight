import argparse
import csv
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torchaudio

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import src.params as params
from src.feature_extraction import WaveformToMelSpec
from scripts import play_video_with_hit_inference as pvi


@dataclass
class TrackSeries:
    track_id: int
    timestamps: np.ndarray
    world_x: np.ndarray
    world_y: np.ndarray
    median_y: float
    movement_p95: float
    score: float


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Segment pickleball highlight clips using "
            "hit events + SAT-HMR trajectories."
        )
    )

    # Core input/output
    parser.add_argument("--video", required=True, help="Input match video (.mp4).")
    parser.add_argument(
        "--trajectory-json",
        required=True,
        help="Path to SAT-HMR trajectory JSON (e.g., trajectory_fixed.json).",
    )
    parser.add_argument(
        "--output-dir",
        default="highlight_outputs",
        help="Output folder for csv files and clips.",
    )
    parser.add_argument(
        "--hits-csv",
        default=None,
        help=(
            "Optional precomputed hit events CSV. If omitted, events are inferred "
            "from --video using YAMNet checkpoint."
        ),
    )
    parser.add_argument(
        "--gameplay-intervals-csv",
        default=None,
        help=(
            "Optional CSV of valid gameplay intervals "
            "(columns: start_sec,end_sec). If provided, hit events and "
            "highlights are constrained to these intervals."
        ),
    )
    parser.add_argument(
        "--min-valid-coverage",
        type=float,
        default=0.6,
        help=(
            "Minimum overlap ratio between candidate highlight clip and valid "
            "gameplay intervals. Applied only when --gameplay-intervals-csv is set."
        ),
    )
    parser.add_argument(
        "--clamp-to-gameplay-interval",
        action="store_true",
        help=(
            "Clamp clip start/end inside matched gameplay interval. "
            "Useful to strictly avoid shot-switch content."
        ),
    )

    # Inference mode (used when --hits-csv is not provided)
    parser.add_argument(
        "--checkpoint",
        default="hit_ckpt_transfer_from50_20260324_e10.pt",
        help="Binary hit detector checkpoint for auto event extraction.",
    )
    parser.add_argument(
        "--v3-backbone",
        action="store_true",
        help="Use MobileNetV3 backbone (must match checkpoint).",
    )
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for offline inference.",
    )
    parser.add_argument(
        "--patch-hop-seconds",
        type=float,
        default=0.12,
        help="Patch hop for timeline inference.",
    )
    parser.add_argument(
        "--expand-seconds",
        type=float,
        default=0.24,
        help="Temporal max expansion on timeline probabilities.",
    )
    parser.add_argument(
        "--highpass-hz",
        type=float,
        default=0.0,
        help="Optional high-pass filter before base timeline inference.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.35,
        help="Probability threshold for hit event extraction.",
    )
    parser.add_argument(
        "--event-min-gap-seconds",
        type=float,
        default=0.18,
        help="Minimum temporal gap between extracted hit events.",
    )
    parser.add_argument(
        "--candidate-boost",
        action="store_true",
        help="Enable candidate-based probability boosting (recommended).",
    )
    parser.add_argument(
        "--no-candidate-boost",
        action="store_false",
        dest="candidate_boost",
        help="Disable candidate-based boosting.",
    )
    parser.set_defaults(candidate_boost=True)
    parser.add_argument(
        "--candidate-quantile",
        type=float,
        default=0.999,
        help="Initial candidate quantile.",
    )
    parser.add_argument(
        "--candidate-min-quantile",
        type=float,
        default=0.975,
        help="Minimum candidate quantile when auto-relaxing.",
    )
    parser.add_argument(
        "--candidate-min-gap-seconds",
        type=float,
        default=0.08,
        help="Minimum candidate gap for peak extraction.",
    )
    parser.add_argument(
        "--candidate-max-peaks",
        type=int,
        default=300,
        help="Maximum candidate peaks.",
    )
    parser.add_argument(
        "--candidate-score-mode",
        choices=["onset", "energy", "hybrid"],
        default="hybrid",
        help="Candidate peak score mode.",
    )
    parser.add_argument(
        "--candidate-energy-weight",
        type=float,
        default=1.0,
        help="Relative-energy weight in hybrid mode.",
    )
    parser.add_argument(
        "--candidate-onset-weight",
        type=float,
        default=2.5,
        help="Onset weight in hybrid mode.",
    )
    parser.add_argument(
        "--candidate-max-region-ms",
        type=float,
        default=200.0,
        help="Reject candidate regions longer than this duration.",
    )
    parser.add_argument(
        "--candidate-auto-relax",
        action="store_true",
        help="Auto-relax candidate quantile when peak count is too low.",
    )
    parser.add_argument(
        "--no-candidate-auto-relax",
        action="store_false",
        dest="candidate_auto_relax",
        help="Disable candidate auto-relax.",
    )
    parser.set_defaults(candidate_auto_relax=True)
    parser.add_argument(
        "--candidate-min-peaks",
        type=int,
        default=48,
        help="Minimum target candidate peaks for auto-relaxing.",
    )
    parser.add_argument(
        "--candidate-offset-seconds",
        type=float,
        default=0.18,
        help="Multi-offset clip rescoring offset.",
    )
    parser.add_argument(
        "--candidate-highpass-hz",
        type=float,
        default=2200.0,
        help="Candidate-only high-pass cutoff.",
    )
    parser.add_argument(
        "--candidate-radius-seconds",
        type=float,
        default=0.30,
        help="Boost radius around candidate events on timeline.",
    )

    # Rally clustering
    parser.add_argument(
        "--max-hit-gap-seconds",
        type=float,
        default=3.5,
        help="Max interval for consecutive hits in one rally.",
    )
    parser.add_argument(
        "--min-hits-per-rally",
        type=int,
        default=4,
        help="Minimum hits to keep a rally.",
    )
    parser.add_argument(
        "--min-rally-duration",
        type=float,
        default=2.5,
        help="Minimum rally duration (seconds).",
    )

    # Scoring
    parser.add_argument(
        "--alpha-density",
        type=float,
        default=0.45,
        help="Weight for hit density term.",
    )
    parser.add_argument(
        "--beta-entropy",
        type=float,
        default=0.35,
        help="Weight for movement entropy term.",
    )
    parser.add_argument(
        "--gamma-position",
        type=float,
        default=0.20,
        help="Weight for kitchen-line position bonus term.",
    )
    parser.add_argument(
        "--kitchen-tolerance-m",
        type=float,
        default=1.2,
        help="Distance tolerance from kitchen line for position bonus.",
    )

    # Selection and padding
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of final highlights to keep.",
    )
    parser.add_argument(
        "--pre-pad-seconds",
        type=float,
        default=2.0,
        help="Padding before selected rally.",
    )
    parser.add_argument(
        "--post-pad-seconds",
        type=float,
        default=2.5,
        help="Padding after selected rally.",
    )
    parser.add_argument(
        "--tail-search-seconds",
        type=float,
        default=4.0,
        help=(
            "After rally last-hit time, search this window on probability timeline "
            "to recover missed tail hits."
        ),
    )
    parser.add_argument(
        "--tail-hit-prob",
        type=float,
        default=0.30,
        help="Low threshold used for tail-hit recovery on timeline.",
    )
    parser.add_argument(
        "--tail-max-extra-seconds",
        type=float,
        default=4.0,
        help="Maximum extension added to rally end by tail-hit recovery.",
    )
    parser.add_argument(
        "--post-pad-hit-gap-scale",
        type=float,
        default=0.5,
        help="Extra post-pad = scale * median hit gap inside rally.",
    )
    parser.add_argument(
        "--post-pad-hit-gap-max",
        type=float,
        default=1.5,
        help="Maximum extra seconds added by hit-gap adaptive post-pad.",
    )
    parser.add_argument(
        "--max-overlap-ratio",
        type=float,
        default=0.5,
        help="Suppress clips with overlap ratio above this threshold.",
    )

    # Clip export
    parser.add_argument(
        "--export-clips",
        action="store_true",
        help="Export final highlight clips with ffmpeg.",
    )
    parser.add_argument(
        "--ffmpeg-mode",
        choices=["copy", "reencode"],
        default="copy",
        help="Clip export mode: keyframe copy or re-encode for precise cutting.",
    )
    parser.add_argument(
        "--ffmpeg-crf",
        type=int,
        default=20,
        help="CRF for re-encode mode.",
    )
    return parser.parse_args()


def robust_minmax(values: Sequence[float], low_q=0.1, high_q=0.9) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return arr
    lo = float(np.quantile(arr, low_q))
    hi = float(np.quantile(arr, high_q))
    denom = hi - lo
    if denom <= 1e-8:
        if float(np.max(arr) - np.min(arr)) <= 1e-8:
            return np.ones_like(arr) * 0.5
        lo = float(np.min(arr))
        hi = float(np.max(arr))
        denom = hi - lo
    out = (arr - lo) / max(denom, 1e-8)
    return np.clip(out, 0.0, 1.0)


def get_video_duration_seconds(video_path: Path) -> float:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        if fps > 0 and frame_count > 0:
            return frame_count / fps

        # Fallback: seek to end and read msec
        cap.set(cv2.CAP_PROP_POS_AVI_RATIO, 1.0)
        t_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
        return max(t_ms / 1000.0, 0.0)
    finally:
        cap.release()


def _find_first_existing_column(
    fieldnames: Iterable[str], candidates: Sequence[str]
) -> Optional[str]:
    lowercase = {name.lower(): name for name in fieldnames}
    for candidate in candidates:
        found = lowercase.get(candidate.lower())
        if found is not None:
            return found
    return None


def load_hit_events_from_csv(csv_path: Path, prob_threshold: float) -> List[Dict[str, float]]:
    with csv_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {csv_path}")
        time_col = _find_first_existing_column(
            reader.fieldnames,
            ["time_sec", "hit_time_sec", "timestamp", "time", "t", "peak_time_sec"],
        )
        if time_col is None:
            raise ValueError(
                "Could not find time column in hits CSV. "
                "Expected one of: time_sec, hit_time_sec, timestamp, peak_time_sec."
            )
        prob_col = _find_first_existing_column(
            reader.fieldnames,
            ["p_hit", "prob", "probability", "score", "confidence"],
        )
        hit_flag_col = _find_first_existing_column(
            reader.fieldnames,
            ["is_hit", "hit", "pred_label", "label"],
        )

        events: List[Dict[str, float]] = []
        for row in reader:
            raw_time = row.get(time_col, "")
            if raw_time is None or str(raw_time).strip() == "":
                continue
            try:
                t_sec = float(raw_time)
            except ValueError:
                continue

            prob = 1.0
            if prob_col is not None:
                raw_prob = row.get(prob_col, "")
                try:
                    prob = float(raw_prob)
                except (TypeError, ValueError):
                    prob = 0.0

            keep = True
            if hit_flag_col is not None:
                raw_flag = row.get(hit_flag_col, "")
                try:
                    keep = float(raw_flag) > 0
                except (TypeError, ValueError):
                    keep = str(raw_flag).strip().lower() in {"true", "hit", "yes"}

            if keep and prob >= prob_threshold:
                events.append({"time_sec": t_sec, "p_hit": prob})

    events.sort(key=lambda x: x["time_sec"])
    return events


def merge_intervals(intervals: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if not intervals:
        return []
    sorted_intervals = sorted(intervals, key=lambda x: x[0])
    merged = [sorted_intervals[0]]
    for start, end in sorted_intervals[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def load_gameplay_intervals_csv(intervals_csv: Path) -> List[Tuple[float, float]]:
    with intervals_csv.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {intervals_csv}")
        start_col = _find_first_existing_column(
            reader.fieldnames,
            ["start_sec", "start", "start_time", "begin_sec", "t_start"],
        )
        end_col = _find_first_existing_column(
            reader.fieldnames,
            ["end_sec", "end", "end_time", "finish_sec", "t_end"],
        )
        if start_col is None or end_col is None:
            raise ValueError(
                "Could not find start/end columns in intervals CSV. "
                "Expected start_sec and end_sec."
            )
        intervals = []
        for row in reader:
            raw_start = row.get(start_col, "")
            raw_end = row.get(end_col, "")
            try:
                start = float(raw_start)
                end = float(raw_end)
            except (TypeError, ValueError):
                continue
            if end > start:
                intervals.append((max(0.0, start), max(0.0, end)))
    return merge_intervals(intervals)


def point_in_intervals(t_sec: float, intervals: Sequence[Tuple[float, float]]) -> bool:
    for start, end in intervals:
        if start <= t_sec <= end:
            return True
    return False


def overlap_seconds(
    a_start: float, a_end: float, b_start: float, b_end: float
) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def coverage_ratio_in_intervals(
    start_sec: float, end_sec: float, intervals: Sequence[Tuple[float, float]]
) -> float:
    duration = max(1e-6, end_sec - start_sec)
    covered = 0.0
    for i_start, i_end in intervals:
        covered += overlap_seconds(start_sec, end_sec, i_start, i_end)
    return float(np.clip(covered / duration, 0.0, 1.0))


def best_interval_for_window(
    start_sec: float, end_sec: float, intervals: Sequence[Tuple[float, float]]
) -> Optional[Tuple[float, float]]:
    best = None
    best_overlap = 0.0
    for i_start, i_end in intervals:
        ov = overlap_seconds(start_sec, end_sec, i_start, i_end)
        if ov > best_overlap:
            best_overlap = ov
            best = (i_start, i_end)
    return best


def extract_hit_events_from_timeline(
    patch_times: np.ndarray,
    hit_probs: np.ndarray,
    threshold: float,
    min_gap_seconds: float,
) -> List[Dict[str, float]]:
    if patch_times.size == 0:
        return []

    mask = hit_probs >= threshold
    if not np.any(mask):
        return []

    idxs = np.where(mask)[0]
    groups: List[List[int]] = []
    current = [int(idxs[0])]
    for idx in idxs[1:]:
        idx = int(idx)
        if idx == current[-1] + 1:
            current.append(idx)
        else:
            groups.append(current)
            current = [idx]
    groups.append(current)

    events: List[Dict[str, float]] = []
    for g in groups:
        local_probs = hit_probs[g]
        best_local = int(np.argmax(local_probs))
        best_idx = g[best_local]
        events.append(
            {
                "time_sec": float(patch_times[best_idx]),
                "p_hit": float(hit_probs[best_idx]),
            }
        )

    # Refractory suppression by probability
    events.sort(key=lambda x: x["p_hit"], reverse=True)
    selected: List[Dict[str, float]] = []
    for ev in events:
        t = ev["time_sec"]
        if all(abs(t - kept["time_sec"]) >= min_gap_seconds for kept in selected):
            selected.append(ev)
    selected.sort(key=lambda x: x["time_sec"])
    return selected


def infer_hit_events_from_video(
    args,
) -> Tuple[List[Dict[str, float]], np.ndarray, np.ndarray]:
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device(
        "cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"[Inference] device={device}")
    model = pvi.load_binary_model(
        checkpoint_path=str(ckpt_path),
        use_v3=args.v3_backbone,
        device=device,
    )

    wav, sr = pvi.load_audio_from_video(str(args.video))
    wav_raw = wav
    wav_infer = wav_raw
    if args.highpass_hz > 0:
        print(f"[Inference] base highpass={args.highpass_hz:.1f}Hz")
        wav_infer = torchaudio.functional.highpass_biquad(
            wav_infer,
            sample_rate=sr,
            cutoff_freq=float(args.highpass_hz),
        )

    params.PATCH_HOP_LENGTH = float(args.patch_hop_seconds)
    waveform_transform = WaveformToMelSpec(device)
    patch_times, hit_probs = pvi.build_timeline(
        model=model,
        waveform_transform=waveform_transform,
        wav=wav_infer,
        sr=sr,
        device=device,
        batch_size=args.batch_size,
    )
    hit_probs = pvi.temporal_max_expand(
        hit_probs=hit_probs,
        hop_seconds=float(args.patch_hop_seconds),
        expand_seconds=float(args.expand_seconds),
    )

    if args.candidate_boost:
        candidate_streams = [("base", wav_infer.mean(dim=0).detach().cpu())]
        if args.candidate_highpass_hz > 0:
            candidate_wav_hp = torchaudio.functional.highpass_biquad(
                wav_raw,
                sample_rate=sr,
                cutoff_freq=float(args.candidate_highpass_hz),
            )
            candidate_streams.append(
                (
                    f"hp{int(round(args.candidate_highpass_hz))}",
                    candidate_wav_hp.mean(dim=0).detach().cpu(),
                )
            )

        candidate_sets = []
        for source_name, waveform_1d in candidate_streams:
            times, scores, threshold, quantile = pvi.detect_peak_candidates(
                waveform_1d=waveform_1d,
                sample_rate=sr,
                threshold_quantile=float(args.candidate_quantile),
                min_quantile=float(args.candidate_min_quantile),
                min_gap_seconds=float(args.candidate_min_gap_seconds),
                max_peaks=int(args.candidate_max_peaks),
                mode=args.candidate_score_mode,
                auto_relax=bool(args.candidate_auto_relax),
                min_target_peaks=int(args.candidate_min_peaks),
                energy_weight=float(args.candidate_energy_weight),
                onset_weight=float(args.candidate_onset_weight),
                max_region_ms=float(args.candidate_max_region_ms),
            )
            print(
                f"[Candidate:{source_name}] quantile={quantile:.4f} "
                f"threshold={threshold:.6f} peaks={len(times)}"
            )
            if len(times) > 0:
                candidate_sets.append((source_name, times, scores))

        merge_gap = max(0.03, float(args.candidate_min_gap_seconds) * 0.75)
        merged_times, _, _ = pvi.merge_candidate_sets(
            candidate_sets=candidate_sets,
            merge_gap_seconds=merge_gap,
            max_peaks=int(args.candidate_max_peaks),
        )
        if len(merged_times) > 0:
            rescored = []
            for source_name, waveform_1d in candidate_streams:
                probs = pvi.score_candidate_clips(
                    model=model,
                    waveform_transform=waveform_transform,
                    waveform_1d=waveform_1d,
                    sample_rate=sr,
                    candidate_times=merged_times,
                    device=device,
                    batch_size=args.batch_size,
                    clip_sec=params.PATCH_WINDOW_LENGTH,
                    offset_seconds=float(args.candidate_offset_seconds),
                )
                rescored.append((source_name, probs))

            prob_matrix = np.stack([row[1] for row in rescored], axis=0)
            candidate_probs = np.max(prob_matrix, axis=0)
            hit_probs = pvi.apply_candidate_boost(
                patch_times=patch_times,
                hit_probs=hit_probs,
                candidate_times=merged_times,
                candidate_probs=candidate_probs,
                radius_seconds=float(args.candidate_radius_seconds),
            )
            print(
                f"[Candidate] merged={len(merged_times)} "
                f"fused_p_hit(max)={float(candidate_probs.max()):.3f}"
            )

    events = extract_hit_events_from_timeline(
        patch_times=patch_times,
        hit_probs=hit_probs,
        threshold=float(args.threshold),
        min_gap_seconds=float(args.event_min_gap_seconds),
    )
    print(
        f"[Inference] extracted_hit_events={len(events)} "
        f"threshold={args.threshold:.3f} min_gap={args.event_min_gap_seconds:.3f}s"
    )
    return events, patch_times, hit_probs


def load_trajectory_tracks(
    trajectory_path: Path,
) -> Tuple[List[TrackSeries], Dict[str, float]]:
    payload = json.loads(trajectory_path.read_text(encoding="utf-8"))
    traj_items = payload.get("trajectories", [])
    if not isinstance(traj_items, list) or not traj_items:
        raise ValueError(f"No trajectories found in: {trajectory_path}")

    tracks: List[TrackSeries] = []
    for traj in traj_items:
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
        times_arr = np.asarray(times, dtype=np.float32)[order]
        x_arr = np.asarray(xs, dtype=np.float32)[order]
        y_arr = np.asarray(ys, dtype=np.float32)[order]

        dt = np.diff(times_arr)
        dx = np.diff(x_arr)
        dy = np.diff(y_arr)
        valid = dt > 1e-6
        if np.any(valid):
            speed = np.sqrt(dx[valid] ** 2 + dy[valid] ** 2) / dt[valid]
            movement_p95 = float(np.quantile(speed, 0.95))
        else:
            movement_p95 = 0.0

        coverage = float(times_arr[-1] - times_arr[0] + 1e-3)
        score = coverage * (1.0 + min(movement_p95, 4.0))
        tracks.append(
            TrackSeries(
                track_id=int(traj.get("track_id", len(tracks))),
                timestamps=times_arr,
                world_x=x_arr,
                world_y=y_arr,
                median_y=float(np.median(y_arr)),
                movement_p95=movement_p95,
                score=score,
            )
        )

    if len(tracks) < 2:
        raise RuntimeError(
            "Not enough valid trajectory tracks to score highlights. "
            f"Got {len(tracks)} tracks."
        )

    meta = {
        "court_length": float(payload.get("court_length", 13.41)),
        "court_width": float(payload.get("court_width", 6.1)),
        "total_frames": float(payload.get("total_frames", 0)),
    }
    return tracks, meta


def select_player_tracks(
    tracks: List[TrackSeries], court_length: float
) -> Tuple[TrackSeries, TrackSeries]:
    midline = court_length / 2.0
    far_side = [t for t in tracks if t.median_y <= midline]
    near_side = [t for t in tracks if t.median_y > midline]

    if far_side and near_side:
        far = max(far_side, key=lambda t: t.score)
        near = max(near_side, key=lambda t: t.score)
        if far.track_id != near.track_id:
            return far, near

    # Fallback: choose top2 by score with largest median_y separation.
    sorted_tracks = sorted(tracks, key=lambda t: t.score, reverse=True)
    if len(sorted_tracks) == 2:
        return sorted_tracks[0], sorted_tracks[1]

    best_pair = (sorted_tracks[0], sorted_tracks[1])
    best_sep = abs(sorted_tracks[0].median_y - sorted_tracks[1].median_y)
    top_n = min(8, len(sorted_tracks))
    for i in range(top_n):
        for j in range(i + 1, top_n):
            sep = abs(sorted_tracks[i].median_y - sorted_tracks[j].median_y)
            if sep > best_sep:
                best_sep = sep
                best_pair = (sorted_tracks[i], sorted_tracks[j])
    return best_pair


def cluster_rallies(
    hit_events: List[Dict[str, float]],
    max_gap_seconds: float,
    min_hits: int,
    min_duration: float,
) -> List[Dict[str, float]]:
    if not hit_events:
        return []

    events = sorted(hit_events, key=lambda x: x["time_sec"])
    clusters: List[List[Dict[str, float]]] = []
    current = [events[0]]
    for ev in events[1:]:
        if (ev["time_sec"] - current[-1]["time_sec"]) <= max_gap_seconds:
            current.append(ev)
        else:
            clusters.append(current)
            current = [ev]
    clusters.append(current)

    rallies: List[Dict[str, float]] = []
    for idx, cluster in enumerate(clusters):
        start_t = float(cluster[0]["time_sec"])
        end_t = float(cluster[-1]["time_sec"])
        duration = max(1e-6, end_t - start_t)
        num_hits = len(cluster)
        if num_hits < min_hits or duration < min_duration:
            continue
        mean_prob = float(np.mean([e["p_hit"] for e in cluster]))
        max_prob = float(np.max([e["p_hit"] for e in cluster]))
        rallies.append(
            {
                "rally_id": idx,
                "start_sec": start_t,
                "end_sec": end_t,
                "duration_sec": duration,
                "num_hits": num_hits,
                "density": num_hits / duration,
                "mean_p_hit": mean_prob,
                "max_p_hit": max_prob,
                "hit_times": [float(e["time_sec"]) for e in cluster],
            }
        )
    return rallies


def rally_median_hit_gap_seconds(rally: Dict[str, float]) -> float:
    hit_times = np.asarray(rally.get("hit_times", []), dtype=np.float32)
    if hit_times.size < 2:
        return 0.0
    diffs = np.diff(hit_times)
    diffs = diffs[np.isfinite(diffs) & (diffs > 1e-5)]
    if diffs.size == 0:
        return 0.0
    return float(np.median(diffs))


def refine_rally_end_with_timeline(
    rally_end_sec: float,
    patch_times: Optional[np.ndarray],
    hit_probs: Optional[np.ndarray],
    search_seconds: float,
    prob_threshold: float,
    max_extra_seconds: float,
) -> Tuple[float, float, int]:
    if patch_times is None or hit_probs is None:
        return float(rally_end_sec), 0.0, 0
    if patch_times.size == 0 or hit_probs.size == 0:
        return float(rally_end_sec), 0.0, 0

    search = min(max(0.0, float(search_seconds)), max(0.0, float(max_extra_seconds)))
    if search <= 1e-6:
        return float(rally_end_sec), 0.0, 0

    left = float(rally_end_sec)
    right = left + search
    in_window = (patch_times > left) & (patch_times <= right)
    if not np.any(in_window):
        return float(rally_end_sec), 0.0, 0

    local_times = patch_times[in_window]
    local_probs = hit_probs[in_window]
    tail_max_prob = float(np.max(local_probs))
    tail_hits = local_probs >= float(prob_threshold)
    if not np.any(tail_hits):
        return float(rally_end_sec), tail_max_prob, 0

    refined = float(local_times[tail_hits][-1])
    refined = min(refined, left + max(0.0, float(max_extra_seconds)))
    support = int(np.sum(tail_hits))
    return max(float(rally_end_sec), refined), tail_max_prob, support


def _window_speeds_and_acc(
    track: TrackSeries, start_sec: float, end_sec: float
) -> Tuple[np.ndarray, np.ndarray]:
    mask = (track.timestamps >= start_sec) & (track.timestamps <= end_sec)
    idx = np.where(mask)[0]
    if idx.size < 3:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    t = track.timestamps[idx]
    x = track.world_x[idx]
    y = track.world_y[idx]
    dt = np.diff(t)
    valid = dt > 1e-6
    if not np.any(valid):
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    dx = np.diff(x)[valid]
    dy = np.diff(y)[valid]
    dt_valid = dt[valid]
    speed = np.sqrt(dx**2 + dy**2) / dt_valid
    if speed.size < 2:
        return speed.astype(np.float32), np.array([], dtype=np.float32)

    speed_t = t[1:][valid]
    dt_acc = np.diff(speed_t)
    valid_acc = dt_acc > 1e-6
    if np.any(valid_acc):
        acc = np.diff(speed)[valid_acc] / dt_acc[valid_acc]
    else:
        acc = np.array([], dtype=np.float32)
    return speed.astype(np.float32), acc.astype(np.float32)


def _common_time_bins(
    track_a: TrackSeries, track_b: TrackSeries, start_sec: float, end_sec: float
) -> List[Tuple[float, float]]:
    a_mask = (track_a.timestamps >= start_sec) & (track_a.timestamps <= end_sec)
    b_mask = (track_b.timestamps >= start_sec) & (track_b.timestamps <= end_sec)
    if not np.any(a_mask) or not np.any(b_mask):
        return []

    a_times = track_a.timestamps[a_mask]
    a_y = track_a.world_y[a_mask]
    b_times = track_b.timestamps[b_mask]
    b_y = track_b.world_y[b_mask]

    # Use 0.1s bins to align trajectories sampled at slightly different timestamps.
    a_map = {int(round(float(t) * 10.0)): float(y) for t, y in zip(a_times, a_y)}
    b_map = {int(round(float(t) * 10.0)): float(y) for t, y in zip(b_times, b_y)}
    common = sorted(set(a_map.keys()) & set(b_map.keys()))
    return [(a_map[k], b_map[k]) for k in common]


def compute_rally_features(
    rallies: List[Dict[str, float]],
    track_far: TrackSeries,
    track_near: TrackSeries,
    court_length: float,
    kitchen_tolerance_m: float,
) -> List[Dict[str, float]]:
    if not rallies:
        return rallies

    # Dynamic court alignment from selected two players.
    far_med = track_far.median_y
    near_med = track_near.median_y
    if far_med > near_med:
        far_med, near_med = near_med, far_med
        track_far, track_near = track_near, track_far

    mid_y = (far_med + near_med) / 2.0
    observed_span = max(near_med - far_med, 1e-6)
    nominal_span = max(court_length, 1e-6)
    scale_ratio = float(np.clip(observed_span / nominal_span, 0.5, 2.0))
    kitchen_offset = 2.13 * scale_ratio
    far_kitchen = mid_y - kitchen_offset
    near_kitchen = mid_y + kitchen_offset
    tol = max(0.2, kitchen_tolerance_m * scale_ratio)

    entropy_raw = []
    pos_raw = []
    for rally in rallies:
        start = float(rally["start_sec"])
        end = float(rally["end_sec"])

        speed_far, acc_far = _window_speeds_and_acc(track_far, start, end)
        speed_near, acc_near = _window_speeds_and_acc(track_near, start, end)
        speed_all = (
            np.concatenate([speed_far, speed_near])
            if (speed_far.size + speed_near.size) > 0
            else np.array([], dtype=np.float32)
        )
        acc_all = (
            np.concatenate([np.abs(acc_far), np.abs(acc_near)])
            if (acc_far.size + acc_near.size) > 0
            else np.array([], dtype=np.float32)
        )
        # Suppress trajectory glitches from dominating entropy score.
        if speed_all.size > 0:
            speed_all = np.clip(speed_all, 0.0, 8.0)
        if acc_all.size > 0:
            acc_all = np.clip(acc_all, 0.0, 20.0)

        if speed_all.size > 0:
            speed_std = float(np.std(speed_all))
            speed_p95 = float(np.quantile(speed_all, 0.95))
        else:
            speed_std = 0.0
            speed_p95 = 0.0
        if acc_all.size > 0:
            acc_p95 = float(np.quantile(acc_all, 0.95))
        else:
            acc_p95 = 0.0

        # Robust "movement entropy" proxy
        entropy = 0.45 * speed_std + 0.35 * speed_p95 + 0.20 * acc_p95
        entropy_raw.append(entropy)
        rally["entropy_raw"] = entropy

        pairs = _common_time_bins(track_far, track_near, start, end)
        if not pairs:
            pos = 0.0
        else:
            frame_scores = []
            for y_far, y_near in pairs:
                far_score = max(0.0, 1.0 - abs(y_far - far_kitchen) / tol)
                near_score = max(0.0, 1.0 - abs(y_near - near_kitchen) / tol)
                frame_scores.append(min(far_score, near_score))
            pos = float(np.mean(frame_scores)) if frame_scores else 0.0
        pos_raw.append(pos)
        rally["position_raw"] = pos

    entropy_norm = robust_minmax(entropy_raw)
    pos_norm = robust_minmax(pos_raw)
    density_norm = robust_minmax([float(r["density"]) for r in rallies])

    for i, rally in enumerate(rallies):
        rally["density_norm"] = float(density_norm[i])
        rally["entropy_norm"] = float(entropy_norm[i])
        rally["position_norm"] = float(pos_norm[i])
        rally["kitchen_far_line"] = float(far_kitchen)
        rally["kitchen_near_line"] = float(near_kitchen)
    return rallies


def overlap_ratio(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    if inter <= 0:
        return 0.0
    a_len = max(1e-6, a_end - a_start)
    b_len = max(1e-6, b_end - b_start)
    return inter / min(a_len, b_len)


def suppress_overlaps(
    candidates: List[Dict[str, float]], max_overlap: float, top_k: int
) -> List[Dict[str, float]]:
    selected: List[Dict[str, float]] = []
    for cand in sorted(candidates, key=lambda x: x["score"], reverse=True):
        keep = True
        for kept in selected:
            r = overlap_ratio(
                cand["clip_start_sec"],
                cand["clip_end_sec"],
                kept["clip_start_sec"],
                kept["clip_end_sec"],
            )
            if r > max_overlap:
                keep = False
                break
        if keep:
            selected.append(cand)
            if len(selected) >= top_k:
                break
    return selected


def save_csv(rows: List[Dict], output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with output_path.open("w", encoding="utf-8", newline="") as file:
            file.write("")
        return

    fieldnames: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def export_clip(
    ffmpeg_bin: str,
    input_video: Path,
    output_video: Path,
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
            str(input_video),
            "-c",
            "copy",
            str(output_video),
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
            str(input_video),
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
            str(output_video),
        ]
    subprocess.run(cmd, check=True)


def validate_args(args):
    if args.patch_hop_seconds <= 0:
        raise ValueError("--patch-hop-seconds must be > 0")
    if args.expand_seconds < 0:
        raise ValueError("--expand-seconds must be >= 0")
    if args.threshold < 0 or args.threshold > 1:
        raise ValueError("--threshold must be in [0, 1]")
    if args.event_min_gap_seconds <= 0:
        raise ValueError("--event-min-gap-seconds must be > 0")
    if args.candidate_quantile <= 0 or args.candidate_quantile >= 1:
        raise ValueError("--candidate-quantile must be in (0, 1)")
    if args.candidate_min_quantile <= 0 or args.candidate_min_quantile >= 1:
        raise ValueError("--candidate-min-quantile must be in (0, 1)")
    if args.candidate_min_quantile > args.candidate_quantile:
        raise ValueError("--candidate-min-quantile must be <= --candidate-quantile")
    if args.max_hit_gap_seconds <= 0:
        raise ValueError("--max-hit-gap-seconds must be > 0")
    if args.min_hits_per_rally <= 0:
        raise ValueError("--min-hits-per-rally must be > 0")
    if args.min_rally_duration <= 0:
        raise ValueError("--min-rally-duration must be > 0")
    if args.top_k <= 0:
        raise ValueError("--top-k must be > 0")
    if args.max_overlap_ratio < 0 or args.max_overlap_ratio > 1:
        raise ValueError("--max-overlap-ratio must be in [0, 1]")
    if args.min_valid_coverage < 0 or args.min_valid_coverage > 1:
        raise ValueError("--min-valid-coverage must be in [0, 1]")
    if args.pre_pad_seconds < 0 or args.post_pad_seconds < 0:
        raise ValueError("--pre-pad-seconds and --post-pad-seconds must be >= 0")
    if args.tail_search_seconds < 0:
        raise ValueError("--tail-search-seconds must be >= 0")
    if args.tail_max_extra_seconds < 0:
        raise ValueError("--tail-max-extra-seconds must be >= 0")
    if args.tail_hit_prob < 0 or args.tail_hit_prob > 1:
        raise ValueError("--tail-hit-prob must be in [0, 1]")
    if args.post_pad_hit_gap_scale < 0:
        raise ValueError("--post-pad-hit-gap-scale must be >= 0")
    if args.post_pad_hit_gap_max < 0:
        raise ValueError("--post-pad-hit-gap-max must be >= 0")


def main():
    args = parse_args()
    validate_args(args)

    video_path = Path(args.video)
    traj_path = Path(args.trajectory_json)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not traj_path.exists():
        raise FileNotFoundError(f"Trajectory JSON not found: {traj_path}")

    gameplay_intervals: List[Tuple[float, float]] = []
    if args.gameplay_intervals_csv:
        intervals_path = Path(args.gameplay_intervals_csv)
        if not intervals_path.exists():
            raise FileNotFoundError(f"gameplay intervals CSV not found: {intervals_path}")
        gameplay_intervals = load_gameplay_intervals_csv(intervals_path)
        if not gameplay_intervals:
            raise RuntimeError(
                "No valid intervals found in gameplay intervals CSV. "
                "Check columns and values."
            )
        total_valid = sum(end - start for start, end in gameplay_intervals)
        print(
            f"[Gameplay] loaded intervals={len(gameplay_intervals)} "
            f"valid_total={total_valid:.3f}s"
        )

    print("[Stage] Loading hit events...")
    patch_times: Optional[np.ndarray] = None
    hit_probs: Optional[np.ndarray] = None
    if args.hits_csv:
        hits_csv_path = Path(args.hits_csv)
        if not hits_csv_path.exists():
            raise FileNotFoundError(f"hits CSV not found: {hits_csv_path}")
        hit_events = load_hit_events_from_csv(
            hits_csv_path, prob_threshold=args.threshold
        )
        print(f"[Hits] loaded from CSV: {len(hit_events)}")
    else:
        hit_events, patch_times, hit_probs = infer_hit_events_from_video(args)
        print(f"[Hits] inferred from audio: {len(hit_events)}")

    if not hit_events:
        raise RuntimeError(
            "No hit events available. Lower --threshold or provide a richer hits CSV."
        )

    if gameplay_intervals:
        before_hits = len(hit_events)
        hit_events = [
            ev for ev in hit_events if point_in_intervals(float(ev["time_sec"]), gameplay_intervals)
        ]
        print(f"[Gameplay] hit_events kept={len(hit_events)}/{before_hits}")
        if not hit_events:
            raise RuntimeError(
                "All hit events were filtered by gameplay intervals. "
                "Check interval generation or lower event threshold."
            )

    hit_rows = [
        {"time_sec": f"{ev['time_sec']:.6f}", "p_hit": f"{ev['p_hit']:.6f}"}
        for ev in hit_events
    ]
    hit_csv_out = output_dir / "hit_events.csv"
    save_csv(hit_rows, hit_csv_out)
    print(f"[Output] {hit_csv_out}")

    print("[Stage] Clustering rallies...")
    rallies = cluster_rallies(
        hit_events=hit_events,
        max_gap_seconds=float(args.max_hit_gap_seconds),
        min_hits=int(args.min_hits_per_rally),
        min_duration=float(args.min_rally_duration),
    )
    print(f"[Rally] kept={len(rallies)}")
    if not rallies:
        raise RuntimeError(
            "No rallies survived clustering filters. "
            "Try increasing --max-hit-gap-seconds or lowering min hit/duration."
        )

    print("[Stage] Loading trajectories and scoring...")
    tracks, traj_meta = load_trajectory_tracks(traj_path)
    track_far, track_near = select_player_tracks(
        tracks, court_length=traj_meta["court_length"]
    )
    print(
        f"[Tracks] selected far(track_id={track_far.track_id}, median_y={track_far.median_y:.3f}) "
        f"near(track_id={track_near.track_id}, median_y={track_near.median_y:.3f})"
    )
    rallies = compute_rally_features(
        rallies=rallies,
        track_far=track_far,
        track_near=track_near,
        court_length=float(traj_meta["court_length"]),
        kitchen_tolerance_m=float(args.kitchen_tolerance_m),
    )

    for rally in rallies:
        base_score = (
            float(args.alpha_density) * float(rally["density_norm"])
            + float(args.beta_entropy) * float(rally["entropy_norm"])
            + float(args.gamma_position) * float(rally["position_norm"])
        )
        rally["score"] = base_score

    video_duration = get_video_duration_seconds(video_path)
    print(f"[Video] duration={video_duration:.3f}s")
    for rally in rallies:
        rally_end_raw = float(rally["end_sec"])
        rally_end_refined, tail_max_prob, tail_support_points = refine_rally_end_with_timeline(
            rally_end_sec=rally_end_raw,
            patch_times=patch_times,
            hit_probs=hit_probs,
            search_seconds=float(args.tail_search_seconds),
            prob_threshold=float(args.tail_hit_prob),
            max_extra_seconds=float(args.tail_max_extra_seconds),
        )
        rally["end_sec_refined"] = float(rally_end_refined)
        rally["end_refine_delta"] = float(rally_end_refined - rally_end_raw)
        rally["tail_max_prob"] = float(tail_max_prob)
        rally["tail_support_points"] = int(tail_support_points)

        median_hit_gap = rally_median_hit_gap_seconds(rally)
        adaptive_post_extra = min(
            float(args.post_pad_hit_gap_max),
            float(args.post_pad_hit_gap_scale) * median_hit_gap,
        )
        total_post_pad = float(args.post_pad_seconds) + adaptive_post_extra
        rally["median_hit_gap"] = float(median_hit_gap)
        rally["adaptive_post_pad_extra"] = float(adaptive_post_extra)
        rally["total_post_pad"] = float(total_post_pad)

        clip_start = max(0.0, float(rally["start_sec"]) - float(args.pre_pad_seconds))
        clip_end = min(video_duration, float(rally_end_refined) + total_post_pad)
        if gameplay_intervals:
            best_interval = best_interval_for_window(
                float(rally["start_sec"]),
                float(rally_end_refined),
                gameplay_intervals,
            )
            if best_interval is not None:
                i_start, i_end = best_interval
                rally["matched_interval_start"] = float(i_start)
                rally["matched_interval_end"] = float(i_end)
                if args.clamp_to_gameplay_interval:
                    clip_start = max(clip_start, i_start)
                    clip_end = min(clip_end, i_end)
            else:
                rally["matched_interval_start"] = -1.0
                rally["matched_interval_end"] = -1.0
        else:
            rally["matched_interval_start"] = -1.0
            rally["matched_interval_end"] = -1.0
        if clip_end <= clip_start:
            clip_end = min(video_duration, clip_start + 0.1)
        rally["clip_start_sec"] = clip_start
        rally["clip_end_sec"] = clip_end
        rally["clip_duration_sec"] = clip_end - clip_start
        if gameplay_intervals:
            rally["valid_coverage"] = coverage_ratio_in_intervals(
                clip_start, clip_end, gameplay_intervals
            )
        else:
            rally["valid_coverage"] = 1.0

    refined_count = sum(1 for r in rallies if float(r.get("end_refine_delta", 0.0)) > 1e-4)
    if refined_count > 0:
        max_delta = max(float(r.get("end_refine_delta", 0.0)) for r in rallies)
        print(
            f"[TailRecover] refined_rallies={refined_count}/{len(rallies)} "
            f"max_end_shift={max_delta:.3f}s"
        )

    if gameplay_intervals:
        before_rallies = len(rallies)
        rallies = [
            r for r in rallies if float(r["valid_coverage"]) >= float(args.min_valid_coverage)
        ]
        print(
            f"[Gameplay] rallies kept={len(rallies)}/{before_rallies} "
            f"(min_valid_coverage={args.min_valid_coverage:.2f})"
        )
        if not rallies:
            raise RuntimeError(
                "No rallies passed valid coverage gate. "
                "Try lowering --min-valid-coverage."
            )

    # Save all rallies before top-k suppression
    rallies_out_rows = []
    for row in sorted(rallies, key=lambda x: x["start_sec"]):
        rallies_out_rows.append(
            {
                "rally_id": row["rally_id"],
                "start_sec": f"{row['start_sec']:.3f}",
                "end_sec": f"{row['end_sec']:.3f}",
                "end_sec_refined": f"{row['end_sec_refined']:.3f}",
                "end_refine_delta": f"{row['end_refine_delta']:.3f}",
                "duration_sec": f"{row['duration_sec']:.3f}",
                "num_hits": row["num_hits"],
                "density": f"{row['density']:.6f}",
                "density_norm": f"{row['density_norm']:.6f}",
                "entropy_raw": f"{row['entropy_raw']:.6f}",
                "entropy_norm": f"{row['entropy_norm']:.6f}",
                "position_raw": f"{row['position_raw']:.6f}",
                "position_norm": f"{row['position_norm']:.6f}",
                "mean_p_hit": f"{row['mean_p_hit']:.6f}",
                "max_p_hit": f"{row['max_p_hit']:.6f}",
                "tail_max_prob": f"{row['tail_max_prob']:.6f}",
                "tail_support_points": row["tail_support_points"],
                "median_hit_gap": f"{row['median_hit_gap']:.6f}",
                "adaptive_post_pad_extra": f"{row['adaptive_post_pad_extra']:.3f}",
                "total_post_pad": f"{row['total_post_pad']:.3f}",
                "score": f"{row['score']:.6f}",
                "clip_start_sec": f"{row['clip_start_sec']:.3f}",
                "clip_end_sec": f"{row['clip_end_sec']:.3f}",
                "clip_duration_sec": f"{row['clip_duration_sec']:.3f}",
                "valid_coverage": f"{row['valid_coverage']:.6f}",
                "matched_interval_start": f"{row['matched_interval_start']:.3f}",
                "matched_interval_end": f"{row['matched_interval_end']:.3f}",
                "kitchen_far_line": f"{row['kitchen_far_line']:.3f}",
                "kitchen_near_line": f"{row['kitchen_near_line']:.3f}",
            }
        )

    rallies_csv = output_dir / "rallies.csv"
    save_csv(rallies_out_rows, rallies_csv)
    print(f"[Output] {rallies_csv}")

    selected = suppress_overlaps(
        candidates=rallies,
        max_overlap=float(args.max_overlap_ratio),
        top_k=int(args.top_k),
    )
    selected = sorted(selected, key=lambda x: x["score"], reverse=True)
    if not selected:
        raise RuntimeError("No highlights selected after overlap suppression.")

    highlights_rows = []
    for rank, row in enumerate(selected, start=1):
        highlights_rows.append(
            {
                "rank": rank,
                "rally_id": row["rally_id"],
                "score": f"{row['score']:.6f}",
                "start_sec": f"{row['start_sec']:.3f}",
                "end_sec": f"{row['end_sec']:.3f}",
                "end_sec_refined": f"{row['end_sec_refined']:.3f}",
                "end_refine_delta": f"{row['end_refine_delta']:.3f}",
                "clip_start_sec": f"{row['clip_start_sec']:.3f}",
                "clip_end_sec": f"{row['clip_end_sec']:.3f}",
                "clip_duration_sec": f"{row['clip_duration_sec']:.3f}",
                "matched_interval_start": f"{row['matched_interval_start']:.3f}",
                "matched_interval_end": f"{row['matched_interval_end']:.3f}",
                "num_hits": row["num_hits"],
                "density": f"{row['density']:.6f}",
                "valid_coverage": f"{row['valid_coverage']:.6f}",
                "entropy_norm": f"{row['entropy_norm']:.6f}",
                "position_norm": f"{row['position_norm']:.6f}",
                "mean_p_hit": f"{row['mean_p_hit']:.6f}",
                "max_p_hit": f"{row['max_p_hit']:.6f}",
                "tail_max_prob": f"{row['tail_max_prob']:.6f}",
                "tail_support_points": row["tail_support_points"],
                "total_post_pad": f"{row['total_post_pad']:.3f}",
            }
        )

    highlights_csv = output_dir / "highlights.csv"
    save_csv(highlights_rows, highlights_csv)
    print(f"[Output] {highlights_csv}")

    if args.export_clips:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise RuntimeError("ffmpeg not found in PATH, cannot export clips.")
        clips_dir = output_dir / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)

        for rank, row in enumerate(selected, start=1):
            start_sec = float(row["clip_start_sec"])
            end_sec = float(row["clip_end_sec"])
            clip_name = (
                f"highlight_{rank:02d}_"
                f"s{start_sec:08.3f}_e{end_sec:08.3f}.mp4"
            )
            clip_path = clips_dir / clip_name
            export_clip(
                ffmpeg_bin=ffmpeg_bin,
                input_video=video_path,
                output_video=clip_path,
                start_sec=start_sec,
                end_sec=end_sec,
                mode=args.ffmpeg_mode,
                crf=int(args.ffmpeg_crf),
            )
            print(f"[Clip] {clip_path}")

    print("[Done] Highlight segmentation completed.")


if __name__ == "__main__":
    main()

