import argparse
import bisect
import csv
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


def format_seconds_mmss(seconds: float, decimals: int = 3) -> str:
    """Format seconds as mm:ss(.sss), keeping minutes unbounded for long videos."""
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


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Split pickleball rallies from hit events CSV using time clustering. "
            "Supports optional gameplay-interval gating for audio+trajectory fusion."
        )
    )
    parser.add_argument(
        "--hit-events-csv",
        required=True,
        help=(
            "Input CSV containing hit events. Supported time columns include "
            "time_sec/hit_time_sec/timestamp."
        ),
    )
    parser.add_argument(
        "--output-json",
        required=True,
        help="Output rally JSON path.",
    )
    parser.add_argument(
        "--output-csv",
        default=None,
        help="Optional output rally CSV path.",
    )
    parser.add_argument(
        "--prob-threshold",
        type=float,
        default=0.0,
        help=(
            "Minimum probability/confidence for keeping hit events when a "
            "probability column exists."
        ),
    )

    # Optional multimodal gating
    parser.add_argument(
        "--gameplay-intervals-csv",
        default=None,
        help=(
            "Optional gameplay intervals CSV (columns like start_sec,end_sec). "
            "Used for multimodal fusion with hit events."
        ),
    )
    parser.add_argument(
        "--interval-margin-seconds",
        type=float,
        default=0.12,
        help="Tolerance when testing hit timestamps against gameplay intervals.",
    )
    parser.add_argument(
        "--gameplay-gate-mode",
        choices=["soft", "hard", "off"],
        default="soft",
        help=(
            "How to fuse gameplay intervals: "
            "soft=cluster first then filter rallies by valid coverage (recommended), "
            "hard=remove hits outside intervals before clustering, "
            "off=do not use intervals for filtering."
        ),
    )
    parser.add_argument(
        "--min-valid-coverage",
        type=float,
        default=0.10,
        help=(
            "Minimum rally gameplay coverage in [0,1] when gameplay-gate-mode=soft. "
            "Coverage is based on hit timestamps that fall inside gameplay intervals."
        ),
    )

    # Rally clustering
    parser.add_argument(
        "--max-hit-gap-seconds",
        type=float,
        default=3.5,
        help="Max gap between consecutive hits in one rally cluster.",
    )
    parser.add_argument(
        "--min-hits-per-rally",
        type=int,
        default=4,
        help="Minimum number of hits required to keep a rally.",
    )
    parser.add_argument(
        "--min-rally-duration",
        type=float,
        default=2.5,
        help="Minimum rally duration in seconds.",
    )
    parser.add_argument(
        "--internal-split-gap-seconds",
        type=float,
        default=2.2,
        help=(
            "Split a clustered rally at internal long gaps when both sides are sparse. "
            "<=0 disables this anti-merge split."
        ),
    )
    parser.add_argument(
        "--internal-split-max-side-hits",
        type=int,
        default=4,
        help="Max hits allowed on each side of a split candidate gap.",
    )
    parser.add_argument(
        "--internal-split-min-cluster-hits",
        type=int,
        default=6,
        help="Only apply internal split on clusters with at least this many hits.",
    )
    parser.add_argument(
        "--motion-bridge-mode",
        choices=["off", "on", "auto"],
        default="auto",
        help=(
            "Motion-aware merge of adjacent audio clusters across long gaps. "
            "auto=enable only when --trajectory-json is provided."
        ),
    )
    parser.add_argument(
        "--motion-bridge-min-gap-seconds",
        type=float,
        default=-1.0,
        help=(
            "Minimum gap to consider for motion bridge merge. "
            "<0 means auto=max_hit_gap_seconds+0.6."
        ),
    )
    parser.add_argument(
        "--motion-bridge-max-gap-seconds",
        type=float,
        default=9.0,
        help="Maximum adjacent gap eligible for motion bridge merge.",
    )
    parser.add_argument(
        "--motion-bridge-min-active-ratio",
        type=float,
        default=0.38,
        help="Minimum active motion-bin ratio required inside the bridge gap window.",
    )
    parser.add_argument(
        "--motion-bridge-min-presence-ratio",
        type=float,
        default=0.65,
        help="Minimum trajectory presence-bin ratio required inside the bridge gap window.",
    )
    parser.add_argument(
        "--motion-bridge-max-active-ratio",
        type=float,
        default=0.66,
        help=(
            "Maximum active motion-bin ratio allowed in the bridge gap window. "
            "Helps suppress replay/camera-pan over-merges."
        ),
    )
    parser.add_argument(
        "--motion-bridge-min-active-bins",
        type=int,
        default=6,
        help="Minimum active bins required to allow a bridge merge.",
    )
    parser.add_argument(
        "--motion-bridge-min-presence-bins",
        type=int,
        default=6,
        help="Minimum presence bins required to allow a bridge merge.",
    )
    parser.add_argument(
        "--motion-bridge-max-side-hits",
        type=int,
        default=4,
        help=(
            "At least one side of the bridge must have <= this hit count. "
            "Used to avoid over-merging two already-strong rallies."
        ),
    )
    parser.add_argument(
        "--motion-bridge-allow-tiny-pair",
        action="store_true",
        help=(
            "Allow bridge merge when both sides are tiny (<=2 hits). "
            "Default is disabled to reduce false merges around sparse noise hits."
        ),
    )
    parser.add_argument(
        "--motion-bridge-pause-seconds",
        type=float,
        default=1.0,
        help=(
            "Block bridge merge when dual-slow pause lasts at least this long inside gap. "
            "<=0 disables pause blocking."
        ),
    )
    parser.add_argument(
        "--camera-cut-speed-threshold",
        type=float,
        default=-1.0,
        help=(
            "Camera-cut detector speed threshold. <=0 means auto from motion stats."
        ),
    )
    parser.add_argument(
        "--camera-cut-guard-seconds",
        type=float,
        default=2.0,
        help=(
            "Mask trajectory signal around detected camera-cut bins for bridge/tail. "
            "<=0 disables camera-cut masking."
        ),
    )

    # Optional clip enrichment (keeps strict start/end untouched)
    parser.add_argument(
        "--pre-pad-seconds",
        type=float,
        default=0.8,
        help="Padding added before strict rally start for clip boundaries.",
    )
    parser.add_argument(
        "--post-pad-seconds",
        type=float,
        default=1.0,
        help="Padding added after strict rally end for clip boundaries.",
    )
    parser.add_argument(
        "--video-duration-seconds",
        type=float,
        default=0.0,
        help="Optional max duration used to clamp clip_end_sec. <=0 disables clamping.",
    )
    parser.add_argument(
        "--strict-start-backoff-seconds",
        type=float,
        default=0.0,
        help=(
            "Optional start-time backoff on strict rally boundaries. "
            "Applied before clip padding and clamped by neighbor gap."
        ),
    )
    parser.add_argument(
        "--strict-end-extend-seconds",
        type=float,
        default=0.0,
        help=(
            "Optional end-time extension on strict rally boundaries. "
            "Applied before clip padding and clamped by neighbor gap."
        ),
    )
    parser.add_argument(
        "--strict-boundary-min-gap-seconds",
        type=float,
        default=0.08,
        help=(
            "Minimum gap preserved between adjacent strict rally boundaries "
            "after start/end refinement."
        ),
    )
    parser.add_argument(
        "--clamp-to-gameplay-interval",
        action="store_true",
        help="Clamp padded clip boundaries inside the matched gameplay interval.",
    )

    # Trajectory-aware tail extension (fix missed last-hit audio)
    parser.add_argument(
        "--trajectory-json",
        default=None,
        help=(
            "Optional trajectory JSON for motion-tail fusion. "
            "When provided, rally end can be extended if trajectory keeps moving."
        ),
    )
    parser.add_argument(
        "--tail-max-extend-seconds",
        type=float,
        default=3.0,
        help="Max seconds to extend rally tail after the last detected hit.",
    )
    parser.add_argument(
        "--tail-small-rally-max-extend-seconds",
        type=float,
        default=1.2,
        help=(
            "Extra cap for sparse rallies (hits <= --tail-small-rally-max-hits). "
            "Set <0 to disable this cap."
        ),
    )
    parser.add_argument(
        "--tail-small-rally-max-hits",
        type=int,
        default=4,
        help="Apply sparse-rally tail cap when num_hits <= this value.",
    )
    parser.add_argument(
        "--tail-inactive-stop-seconds",
        type=float,
        default=0.8,
        help="Stop extending if no active motion is seen for this long.",
    )
    parser.add_argument(
        "--tail-bin-seconds",
        type=float,
        default=0.08,
        help="Time bin size for trajectory motion activity timeline.",
    )
    parser.add_argument(
        "--tail-speed-threshold",
        type=float,
        default=-1.0,
        help=(
            "Motion speed threshold. <=0 means auto-estimate from trajectory "
            "statistics (recommended)."
        ),
    )
    parser.add_argument(
        "--dual-slow-speed-threshold",
        type=float,
        default=-1.0,
        help=(
            "Dual-player slow-speed threshold for pause checks. <=0 means auto by coordinate system."
        ),
    )
    parser.add_argument(
        "--dual-slow-min-tracks",
        type=int,
        default=2,
        help="Minimum distinct tracks required to mark a bin as dual-slow.",
    )
    parser.add_argument(
        "--tail-next-hit-guard-seconds",
        type=float,
        default=0.06,
        help="Keep at least this margin before the next hit when extending tail.",
    )
    parser.add_argument(
        "--tail-min-extend-seconds",
        type=float,
        default=0.20,
        help="Ignore very small tail extension below this duration.",
    )
    parser.add_argument(
        "--tail-min-active-bins",
        type=int,
        default=4,
        help="Minimum active motion bins required to allow tail extension.",
    )
    parser.add_argument(
        "--tail-min-active-ratio",
        type=float,
        default=0.55,
        help="Minimum active-bin ratio in the scanned tail window to allow extension.",
    )
    parser.add_argument(
        "--tail-pre-window-seconds",
        type=float,
        default=1.2,
        help="Look-back window before rally end for dynamic motion thresholding.",
    )
    parser.add_argument(
        "--tail-dynamic-speed-ratio",
        type=float,
        default=0.90,
        help="Dynamic tail speed threshold ratio against pre-window median speed.",
    )
    parser.add_argument(
        "--tail-oof-grace-seconds",
        type=float,
        default=0.80,
        help=(
            "Out-of-frame fallback extension when pre-window trajectory presence is low. "
            "Set 0 to disable."
        ),
    )
    parser.add_argument(
        "--tail-oof-presence-ratio",
        type=float,
        default=0.25,
        help="If pre-window trajectory presence ratio is below this value, enable OOF fallback.",
    )
    parser.add_argument(
        "--tail-dual-slow-stop-seconds",
        type=float,
        default=1.5,
        help=(
            "Stop tail extension when dual-slow condition lasts this long. "
            "<=0 disables this stop condition."
        ),
    )

    parser.add_argument(
        "--round-decimals",
        type=int,
        default=3,
        help="Decimal digits for saved time values.",
    )
    return parser.parse_args()


def _find_first_existing_column(
    fieldnames: Iterable[str], candidates: Sequence[str]
) -> Optional[str]:
    lowercase = {str(name).strip().lstrip("\ufeff").lower(): name for name in fieldnames}
    for candidate in candidates:
        found = lowercase.get(candidate.lower())
        if found is not None:
            return found
    return None


def load_gameplay_intervals_csv(path: Path) -> List[Tuple[float, float]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")

        start_col = _find_first_existing_column(
            reader.fieldnames,
            ["start_sec", "start", "clip_start_sec", "begin", "t0"],
        )
        end_col = _find_first_existing_column(
            reader.fieldnames,
            ["end_sec", "end", "clip_end_sec", "stop", "t1"],
        )
        if start_col is None or end_col is None:
            raise ValueError(
                "Gameplay intervals CSV must include start/end columns "
                "(e.g., start_sec,end_sec)."
            )

        intervals: List[Tuple[float, float]] = []
        for row in reader:
            try:
                s = float(row.get(start_col, ""))
                e = float(row.get(end_col, ""))
            except (TypeError, ValueError):
                continue
            if e <= s:
                continue
            intervals.append((s, e))

    intervals.sort(key=lambda x: x[0])
    merged: List[Tuple[float, float]] = []
    for s, e in intervals:
        if not merged or s > merged[-1][1]:
            merged.append((s, e))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
    return merged


def point_in_intervals(t: float, intervals: Sequence[Tuple[float, float]], margin: float = 0.0) -> bool:
    tm = float(t)
    mg = max(0.0, float(margin))
    for s, e in intervals:
        if tm >= (float(s) - mg) and tm <= (float(e) + mg):
            return True
    return False


def best_interval_for_window(
    start_sec: float,
    end_sec: float,
    intervals: Sequence[Tuple[float, float]],
) -> Optional[Tuple[float, float]]:
    if not intervals:
        return None

    best = None
    best_overlap = -1.0
    a0 = float(start_sec)
    a1 = float(end_sec)

    for s, e in intervals:
        b0 = float(s)
        b1 = float(e)
        overlap = max(0.0, min(a1, b1) - max(a0, b0))
        if overlap > best_overlap:
            best_overlap = overlap
            best = (b0, b1)

    if best is not None and best_overlap > 0:
        return best

    # Fallback: find interval that contains center point
    center = 0.5 * (a0 + a1)
    for s, e in intervals:
        if center >= s and center <= e:
            return (s, e)
    return best


def load_hit_events_from_csv(
    csv_path: Path,
    prob_threshold: float,
) -> List[Dict[str, float]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {csv_path}")

        time_col = _find_first_existing_column(
            reader.fieldnames,
            ["time_sec", "hit_time_sec", "timestamp", "time", "t", "peak_time_sec"],
        )
        if time_col is None:
            raise ValueError(
                "No hit-time column found. Expected one of: "
                "time_sec, hit_time_sec, timestamp, time, t, peak_time_sec."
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
                    keep = str(raw_flag).strip().lower() in {"1", "true", "yes", "hit"}

            if keep and prob >= prob_threshold:
                events.append({"time_sec": t_sec, "p_hit": prob})

    events.sort(key=lambda x: x["time_sec"])
    return events


def filter_hit_events_by_intervals(
    hit_events: List[Dict[str, float]],
    intervals: Sequence[Tuple[float, float]],
    margin: float,
) -> List[Dict[str, float]]:
    if not intervals:
        return list(hit_events)
    return [
        ev
        for ev in hit_events
        if point_in_intervals(float(ev["time_sec"]), intervals, margin=margin)
    ]



def compute_interval_overlap_seconds(
    start_sec: float,
    end_sec: float,
    intervals: Sequence[Tuple[float, float]],
    margin: float = 0.0,
) -> float:
    if not intervals:
        return 0.0
    a0 = float(start_sec)
    a1 = float(end_sec)
    if a1 <= a0:
        return 0.0
    mg = max(0.0, float(margin))
    total = 0.0
    for s, e in intervals:
        b0 = float(s) - mg
        b1 = float(e) + mg
        if b1 <= b0:
            continue
        total += max(0.0, min(a1, b1) - max(a0, b0))
    return max(0.0, min(total, a1 - a0))


def _split_sparse_cluster_on_gap(
    cluster: List[Dict[str, float]],
    split_gap_seconds: float,
    max_side_hits: int,
    min_cluster_hits: int,
) -> List[List[Dict[str, float]]]:
    if split_gap_seconds <= 0:
        return [cluster]
    if len(cluster) < max(2, int(min_cluster_hits)):
        return [cluster]

    n = len(cluster)
    best_idx = None
    best_gap = float(split_gap_seconds)

    for i in range(n - 1):
        left_n = i + 1
        right_n = n - left_n
        if left_n <= 0 or right_n <= 0:
            continue
        if left_n > int(max_side_hits) or right_n > int(max_side_hits):
            continue

        gap = float(cluster[i + 1]["time_sec"]) - float(cluster[i]["time_sec"])
        if gap >= float(split_gap_seconds) and gap > best_gap:
            best_gap = gap
            best_idx = i

    if best_idx is None:
        return [cluster]

    left = cluster[: best_idx + 1]
    right = cluster[best_idx + 1 :]
    return (
        _split_sparse_cluster_on_gap(left, split_gap_seconds, max_side_hits, min_cluster_hits)
        + _split_sparse_cluster_on_gap(right, split_gap_seconds, max_side_hits, min_cluster_hits)
    )


def _build_clusters_by_gap(
    hit_events: List[Dict[str, float]],
    max_gap_seconds: float,
) -> List[List[Dict[str, float]]]:
    if not hit_events:
        return []

    clusters_raw: List[List[Dict[str, float]]] = []
    current = [hit_events[0]]
    for ev in hit_events[1:]:
        if (float(ev["time_sec"]) - float(current[-1]["time_sec"])) <= float(max_gap_seconds):
            current.append(ev)
        else:
            clusters_raw.append(current)
            current = [ev]
    clusters_raw.append(current)
    return clusters_raw


def _cluster_motion_window_stats(
    start_sec: float,
    end_sec: float,
    motion_activity: Optional[Dict[str, object]],
) -> Dict[str, float]:
    if motion_activity is None:
        return {
            "num_bins": 0,
            "active_count": 0,
            "presence_count": 0,
            "active_ratio": 0.0,
            "presence_ratio": 0.0,
            "mean_speed": 0.0,
        }

    bin_seconds = float(motion_activity.get("bin_seconds", 0.0) or 0.0)
    if bin_seconds <= 0:
        return {
            "num_bins": 0,
            "active_count": 0,
            "presence_count": 0,
            "active_ratio": 0.0,
            "presence_ratio": 0.0,
            "mean_speed": 0.0,
        }

    s0 = float(start_sec)
    s1 = float(end_sec)
    if not math.isfinite(s0) or not math.isfinite(s1) or s1 <= s0:
        return {
            "num_bins": 0,
            "active_count": 0,
            "presence_count": 0,
            "active_ratio": 0.0,
            "presence_ratio": 0.0,
            "mean_speed": 0.0,
        }

    start_bin = int(math.floor(s0 / bin_seconds))
    end_bin = int(math.floor(max(s0 + 1e-6, s1 - 1e-9) / bin_seconds))
    if end_bin < start_bin:
        end_bin = start_bin

    active_bins = motion_activity.get("active_bins_set", set())
    if not isinstance(active_bins, set):
        active_bins = set(active_bins)
    presence_bins = motion_activity.get("presence_bins_set", set())
    if not isinstance(presence_bins, set):
        presence_bins = set(presence_bins)
    bin_max_speed = motion_activity.get("bin_max_speed", {})
    if not isinstance(bin_max_speed, dict):
        bin_max_speed = {}

    num_bins = max(1, end_bin - start_bin + 1)
    active_count = 0
    presence_count = 0
    speed_sum = 0.0

    for bi in range(start_bin, end_bin + 1):
        if bi in active_bins:
            active_count += 1
        if bi in presence_bins:
            presence_count += 1
        speed_sum += float(bin_max_speed.get(bi, 0.0) or 0.0)

    return {
        "num_bins": int(num_bins),
        "active_count": int(active_count),
        "presence_count": int(presence_count),
        "active_ratio": float(active_count) / float(num_bins),
        "presence_ratio": float(presence_count) / float(num_bins),
        "mean_speed": float(speed_sum) / float(num_bins),
    }


def _window_bin_bounds(
    start_sec: float,
    end_sec: float,
    bin_seconds: float,
) -> Optional[Tuple[int, int]]:
    bs = float(bin_seconds)
    if bs <= 0:
        return None
    s0 = float(start_sec)
    s1 = float(end_sec)
    if not math.isfinite(s0) or not math.isfinite(s1) or s1 <= s0:
        return None

    b0 = int(math.floor(s0 / bs))
    b1 = int(math.floor(max(s0 + 1e-6, s1 - 1e-9) / bs))
    if b1 < b0:
        b1 = b0
    return (b0, b1)


def _window_overlaps_bins(
    mask_bins: Sequence[int],
    start_sec: float,
    end_sec: float,
    bin_seconds: float,
) -> bool:
    bounds = _window_bin_bounds(start_sec, end_sec, bin_seconds)
    if bounds is None:
        return False
    b0, b1 = bounds
    mask = set(mask_bins)
    for bi in range(b0, b1 + 1):
        if bi in mask:
            return True
    return False


def _window_max_consecutive_bins(
    mask_bins: Sequence[int],
    start_sec: float,
    end_sec: float,
    bin_seconds: float,
) -> int:
    bounds = _window_bin_bounds(start_sec, end_sec, bin_seconds)
    if bounds is None:
        return 0
    b0, b1 = bounds
    mask = set(mask_bins)

    best = 0
    cur = 0
    for bi in range(b0, b1 + 1):
        if bi in mask:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return int(best)


def _window_has_dual_slow_pause(
    motion_activity: Optional[Dict[str, object]],
    start_sec: float,
    end_sec: float,
    min_pause_seconds: float,
) -> bool:
    if motion_activity is None:
        return False
    min_pause = max(0.0, float(min_pause_seconds))
    if min_pause <= 0:
        return False

    bin_seconds = float(motion_activity.get("bin_seconds", 0.0) or 0.0)
    if bin_seconds <= 0:
        return False

    dual_slow_bins = motion_activity.get("dual_slow_bins_set", set())
    if not isinstance(dual_slow_bins, set):
        dual_slow_bins = set(dual_slow_bins)
    if not dual_slow_bins:
        return False

    max_run = _window_max_consecutive_bins(dual_slow_bins, start_sec, end_sec, bin_seconds)
    return (float(max_run) * bin_seconds) >= min_pause


def _window_has_camera_cut(
    motion_activity: Optional[Dict[str, object]],
    start_sec: float,
    end_sec: float,
) -> bool:
    if motion_activity is None:
        return False
    bin_seconds = float(motion_activity.get("bin_seconds", 0.0) or 0.0)
    if bin_seconds <= 0:
        return False

    cut_bins = motion_activity.get("cut_guard_bins_set", set())
    if not isinstance(cut_bins, set):
        cut_bins = set(cut_bins)
    if not cut_bins:
        return False

    return _window_overlaps_bins(cut_bins, start_sec, end_sec, bin_seconds)


def merge_clusters_with_motion_bridge(
    clusters: List[List[Dict[str, float]]],
    motion_activity: Optional[Dict[str, object]],
    min_gap_seconds: float,
    max_gap_seconds: float,
    min_active_ratio: float,
    max_active_ratio: float,
    min_presence_ratio: float,
    min_active_bins: int,
    min_presence_bins: int,
    max_side_hits: int,
    allow_tiny_pair: bool,
    pause_seconds: float,
) -> Tuple[List[List[Dict[str, float]]], Dict[str, float]]:
    stats: Dict[str, float] = {
        "enabled": bool(motion_activity is not None),
        "num_candidates": 0,
        "num_merged": 0,
        "num_blocked_by_pause": 0,
        "num_blocked_by_camera_cut": 0,
        "max_merged_gap_sec": 0.0,
        "avg_merged_gap_sec": 0.0,
    }

    if not clusters:
        return [], stats
    if motion_activity is None:
        return [list(c) for c in clusters], stats

    min_gap = max(0.0, float(min_gap_seconds))
    max_gap = max(min_gap, float(max_gap_seconds))
    thr_active_ratio = max(0.0, min(1.0, float(min_active_ratio)))
    thr_active_ratio_max = max(thr_active_ratio, min(1.0, float(max_active_ratio)))
    thr_presence_ratio = max(0.0, min(1.0, float(min_presence_ratio)))
    thr_active_bins = max(1, int(min_active_bins))
    thr_presence_bins = max(1, int(min_presence_bins))
    side_hits_limit = max(1, int(max_side_hits))
    allow_tiny_pair_flag = bool(allow_tiny_pair)
    pause_sec = max(0.0, float(pause_seconds))

    merged_gap_sum = 0.0
    out: List[List[Dict[str, float]]] = []
    current = list(clusters[0])

    for nxt_src in clusters[1:]:
        nxt = list(nxt_src)
        gap = float(nxt[0]["time_sec"]) - float(current[-1]["time_sec"])

        should_merge = False
        if gap >= min_gap and gap <= max_gap:
            stats["num_candidates"] = int(stats["num_candidates"]) + 1
            if min(len(current), len(nxt)) <= side_hits_limit:
                gap_start = float(current[-1]["time_sec"])
                gap_end = float(nxt[0]["time_sec"])

                # NOTE (temporary): 1.md logic is disabled for A/B testing.
                # Disabled:
                # 1) camera-cut masking in bridge
                # 2) dual-slow pause blocking in bridge
                # Keep only original motion bridge ratio/bins checks.
                tiny_pair = len(current) <= 2 and len(nxt) <= 2
                # Rescue only a trailing singleton after a short sparse cluster,
                # e.g. [a,b] + [c] where c is a missed-hit anchor near rally end.
                tiny_pair_rescue = tiny_pair and len(current) >= 2 and len(nxt) == 1
                # Avoid over-merging when a strong left rally is followed by tiny right noise.
                trailing_tiny = len(current) >= 3 and len(nxt) <= 2 and gap <= 5.2
                # Avoid dragging a tiny prelude into a large new rally block.
                leading_tiny_into_large = len(current) <= 2 and len(nxt) >= 8

                if trailing_tiny or leading_tiny_into_large:
                    should_merge = False
                elif tiny_pair and not allow_tiny_pair_flag and not tiny_pair_rescue:
                    should_merge = False
                else:
                    m = _cluster_motion_window_stats(
                        start_sec=gap_start,
                        end_sec=gap_end,
                        motion_activity=motion_activity,
                    )
                    if (
                        int(m["active_count"]) >= thr_active_bins
                        and int(m["presence_count"]) >= thr_presence_bins
                        and float(m["active_ratio"]) >= thr_active_ratio
                        and float(m["active_ratio"]) <= thr_active_ratio_max
                        and float(m["presence_ratio"]) >= thr_presence_ratio
                    ):
                        should_merge = True

        if should_merge:
            current.extend(nxt)
            stats["num_merged"] = int(stats["num_merged"]) + 1
            stats["max_merged_gap_sec"] = max(float(stats["max_merged_gap_sec"]), float(gap))
            merged_gap_sum += float(gap)
        else:
            out.append(current)
            current = nxt

    out.append(current)

    if int(stats["num_merged"]) > 0:
        stats["avg_merged_gap_sec"] = float(merged_gap_sum) / float(int(stats["num_merged"]))

    return out, stats


def cluster_rallies(
    hit_events: List[Dict[str, float]],
    max_gap_seconds: float,
    min_hits: int,
    min_duration: float,
    internal_split_gap_seconds: float,
    internal_split_max_side_hits: int,
    internal_split_min_cluster_hits: int,
    motion_activity: Optional[Dict[str, object]],
    motion_bridge_enabled: bool,
    motion_bridge_min_gap_seconds: float,
    motion_bridge_max_gap_seconds: float,
    motion_bridge_min_active_ratio: float,
    motion_bridge_max_active_ratio: float,
    motion_bridge_min_presence_ratio: float,
    motion_bridge_min_active_bins: int,
    motion_bridge_min_presence_bins: int,
    motion_bridge_max_side_hits: int,
    motion_bridge_allow_tiny_pair: bool,
    motion_bridge_pause_seconds: float,
) -> Tuple[List[Dict[str, float]], Dict[str, float]]:
    if not hit_events:
        return [], {
            "enabled": bool(motion_bridge_enabled),
            "num_candidates": 0,
            "num_merged": 0,
            "num_blocked_by_pause": 0,
            "num_blocked_by_camera_cut": 0,
            "max_merged_gap_sec": 0.0,
            "avg_merged_gap_sec": 0.0,
            "num_clusters_initial": 0,
            "num_clusters_after_sparse_split": 0,
            "num_clusters_after_motion_bridge": 0,
        }

    clusters_raw = _build_clusters_by_gap(hit_events, max_gap_seconds=float(max_gap_seconds))

    clusters_split: List[List[Dict[str, float]]] = []
    for c in clusters_raw:
        parts = _split_sparse_cluster_on_gap(
            cluster=c,
            split_gap_seconds=float(internal_split_gap_seconds),
            max_side_hits=int(internal_split_max_side_hits),
            min_cluster_hits=int(internal_split_min_cluster_hits),
        )
        clusters_split.extend(parts)

    bridge_stats: Dict[str, float] = {
        "enabled": bool(motion_bridge_enabled and motion_activity is not None),
        "num_candidates": 0,
        "num_merged": 0,
        "num_blocked_by_pause": 0,
        "num_blocked_by_camera_cut": 0,
        "max_merged_gap_sec": 0.0,
        "avg_merged_gap_sec": 0.0,
    }

    if motion_bridge_enabled and motion_activity is not None:
        clusters_final, bridge_core = merge_clusters_with_motion_bridge(
            clusters=clusters_split,
            motion_activity=motion_activity,
            min_gap_seconds=float(motion_bridge_min_gap_seconds),
            max_gap_seconds=float(motion_bridge_max_gap_seconds),
            min_active_ratio=float(motion_bridge_min_active_ratio),
            max_active_ratio=float(motion_bridge_max_active_ratio),
            min_presence_ratio=float(motion_bridge_min_presence_ratio),
            min_active_bins=int(motion_bridge_min_active_bins),
            min_presence_bins=int(motion_bridge_min_presence_bins),
            max_side_hits=int(motion_bridge_max_side_hits),
            allow_tiny_pair=bool(motion_bridge_allow_tiny_pair),
            pause_seconds=float(motion_bridge_pause_seconds),
        )
        bridge_stats.update(bridge_core)
    else:
        clusters_final = clusters_split

    bridge_stats["num_clusters_initial"] = int(len(clusters_raw))
    bridge_stats["num_clusters_after_sparse_split"] = int(len(clusters_split))
    bridge_stats["num_clusters_after_motion_bridge"] = int(len(clusters_final))

    rallies: List[Dict[str, float]] = []
    for idx, cluster in enumerate(clusters_final):
        start_t = float(cluster[0]["time_sec"])
        end_t = float(cluster[-1]["time_sec"])
        duration = max(1e-6, end_t - start_t)
        num_hits = len(cluster)
        if num_hits < int(min_hits) or duration < float(min_duration):
            continue

        probs = [float(e["p_hit"]) for e in cluster]
        rallies.append(
            {
                "rally_id": len(rallies),
                "cluster_id": idx,
                "start_sec": start_t,
                "end_sec": end_t,
                "duration_sec": duration,
                "num_hits": num_hits,
                "density": num_hits / duration,
                "mean_p_hit": sum(probs) / len(probs),
                "max_p_hit": max(probs),
                "hit_times": [float(e["time_sec"]) for e in cluster],
            }
        )
    return rallies, bridge_stats



def annotate_rallies_with_gameplay_coverage(
    rallies: List[Dict[str, float]],
    intervals: Sequence[Tuple[float, float]],
    margin: float,
) -> List[Dict[str, float]]:
    out: List[Dict[str, float]] = []
    for row in rallies:
        r = dict(row)
        hit_times = [float(t) for t in r.get("hit_times", [])]
        valid_hit_count = sum(
            1 for t in hit_times if point_in_intervals(t, intervals, margin=margin)
        )
        num_hits = max(1, len(hit_times))
        valid_hit_ratio = float(valid_hit_count) / float(num_hits)

        start_t = float(r["start_sec"])
        end_t = float(r["end_sec"])
        r["tail_camera_cut_blocked"] = False
        r["tail_dual_slow_stop_used"] = False
        dur = max(1e-6, end_t - start_t)
        valid_overlap_sec = compute_interval_overlap_seconds(
            start_t, end_t, intervals, margin=margin
        )
        valid_time_ratio = max(0.0, min(1.0, valid_overlap_sec / dur))

        # Conservative combined coverage robust to boundary noise.
        valid_coverage = max(valid_hit_ratio, valid_time_ratio)

        r["valid_hit_count"] = int(valid_hit_count)
        r["valid_hit_ratio"] = float(valid_hit_ratio)
        r["valid_overlap_sec"] = float(valid_overlap_sec)
        r["valid_time_ratio"] = float(valid_time_ratio)
        r["valid_coverage"] = float(valid_coverage)
        out.append(r)
    return out


def filter_rallies_by_valid_coverage(
    rallies: List[Dict[str, float]],
    min_valid_coverage: float,
) -> List[Dict[str, float]]:
    threshold = float(min_valid_coverage)
    return [r for r in rallies if float(r.get("valid_coverage", 0.0)) >= threshold]



def _frame_timestamp(frame: Dict[str, float], fps: float) -> Optional[float]:
    ts = frame.get("timestamp")
    if ts is not None:
        try:
            ts_v = float(ts)
            if math.isfinite(ts_v):
                return ts_v
        except (TypeError, ValueError):
            pass

    if fps > 0:
        fi = frame.get("frame_index")
        if fi is not None:
            try:
                return float(fi) / float(fps)
            except (TypeError, ValueError):
                pass
    return None


def _frame_xy(frame: Dict[str, float]) -> Optional[Tuple[float, float]]:
    for xk, yk in [
        ("smoothed_x", "smoothed_y"),
        ("world_x", "world_y"),
        ("pixel_x", "pixel_y"),
    ]:
        xv = frame.get(xk)
        yv = frame.get(yk)
        if xv is None or yv is None:
            continue
        try:
            x = float(xv)
            y = float(yv)
        except (TypeError, ValueError):
            continue
        if math.isfinite(x) and math.isfinite(y):
            return (x, y)
    return None


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    qq = min(1.0, max(0.0, float(q)))
    idx = int(qq * (len(sorted_values) - 1))
    return float(sorted_values[idx])


def _auto_motion_speed_threshold(speeds_sorted: Sequence[float], coordinate_system: str) -> float:
    if not speeds_sorted:
        return 0.0
    p25 = _percentile(speeds_sorted, 0.25)
    p50 = _percentile(speeds_sorted, 0.50)
    if str(coordinate_system).lower() == "court":
        # world coords (meters): conservative threshold to suppress jitter
        return max(0.28, 1.15 * p25, 0.85 * p50)
    return max(8.0, 1.15 * p25, 0.85 * p50)


def load_motion_activity_from_trajectory(
    trajectory_json_path: Path,
    bin_seconds: float,
    speed_threshold: float,
    dual_slow_speed_threshold: float,
    dual_slow_min_tracks: int,
    camera_cut_speed_threshold: float,
    camera_cut_guard_seconds: float,
) -> Dict[str, object]:
    payload = json.loads(trajectory_json_path.read_text(encoding="utf-8"))
    trajectories = payload.get("trajectories", [])
    fps = float(payload.get("fps", 0.0) or payload.get("video_fps", 0.0) or 0.0)
    coordinate_system = str(payload.get("coordinate_system", ""))
    image_width = float(payload.get("image_width", 0.0) or 0.0)
    image_height = float(payload.get("image_height", 0.0) or 0.0)

    speed_events: List[Tuple[float, float]] = []
    speed_samples: List[float] = []
    presence_bins: set = set()
    bin_track_speed: Dict[int, Dict[int, float]] = {}

    bin_sec = float(bin_seconds)

    for tr_idx, tr in enumerate(trajectories):
        frames = tr.get("frames", [])
        if not isinstance(frames, list) or len(frames) < 2:
            continue

        tid_raw = tr.get("track_id", tr_idx)
        try:
            tid = int(tid_raw)
        except (TypeError, ValueError):
            tid = int(tr_idx)

        for f0, f1 in zip(frames, frames[1:]):
            if not isinstance(f0, dict) or not isinstance(f1, dict):
                continue

            t0 = _frame_timestamp(f0, fps)
            t1 = _frame_timestamp(f1, fps)
            if t0 is None or t1 is None:
                continue
            dt = float(t1) - float(t0)
            if dt <= 1e-6:
                continue

            xy0 = _frame_xy(f0)
            xy1 = _frame_xy(f1)
            if xy0 is None or xy1 is None:
                continue

            speed = math.hypot(float(xy1[0]) - float(xy0[0]), float(xy1[1]) - float(xy0[1])) / dt
            if not math.isfinite(speed):
                continue

            bi = int(math.floor(float(t1) / float(bin_sec))) if bin_sec > 0 else 0
            speed_samples.append(float(speed))
            speed_events.append((float(t1), float(speed)))
            presence_bins.add(bi)

            by_track = bin_track_speed.get(bi)
            if by_track is None:
                by_track = {}
                bin_track_speed[bi] = by_track
            prev = float(by_track.get(tid, 0.0) or 0.0)
            if float(speed) > prev:
                by_track[tid] = float(speed)

    if not speed_samples or not speed_events or bin_sec <= 0:
        return {
            "trajectory_json": str(trajectory_json_path),
            "coordinate_system": coordinate_system,
            "bin_seconds": float(bin_seconds),
            "speed_threshold": 0.0,
            "speed_upper_bound": 0.0,
            "dual_slow_speed_threshold": 0.0,
            "dual_slow_min_tracks": int(max(1, int(dual_slow_min_tracks))),
            "camera_cut_speed_threshold": 0.0,
            "camera_cut_guard_seconds": float(max(0.0, float(camera_cut_guard_seconds))),
            "num_speed_samples": 0,
            "num_speed_events": 0,
            "num_active_bins": 0,
            "active_bins_set": set(),
            "num_presence_bins": 0,
            "presence_bins_set": set(),
            "num_dual_slow_bins": 0,
            "dual_slow_bins_set": set(),
            "num_cut_bins": 0,
            "cut_bins_set": set(),
            "num_cut_guard_bins": 0,
            "cut_guard_bins_set": set(),
            "bin_max_speed": {},
        }

    speed_samples.sort()
    speed_thr = float(speed_threshold) if speed_threshold > 0 else _auto_motion_speed_threshold(speed_samples, coordinate_system)

    diag = math.hypot(image_width, image_height) if image_width > 0 and image_height > 0 else 2200.0
    if str(coordinate_system).lower() == "court":
        speed_upper = max(6.0, 2.8 * speed_thr)
    else:
        speed_upper = max(120.0, 2.8 * speed_thr, 0.08 * diag)

    if float(dual_slow_speed_threshold) > 0:
        dual_slow_thr = float(dual_slow_speed_threshold)
    elif str(coordinate_system).lower() == "court":
        dual_slow_thr = max(0.35, min(0.90, 0.55 * speed_thr))
    else:
        dual_slow_thr = max(12.0, min(48.0, 0.35 * speed_thr))

    if float(camera_cut_speed_threshold) > 0:
        cut_speed_thr = float(camera_cut_speed_threshold)
    elif str(coordinate_system).lower() == "court":
        cut_speed_thr = max(6.0, 3.2 * speed_thr)
    else:
        cut_speed_thr = max(160.0, 3.8 * speed_thr, 0.10 * diag)

    dual_min_tracks = max(1, int(dual_slow_min_tracks))
    cut_guard_sec = max(0.0, float(camera_cut_guard_seconds))

    active_bins: set = set()
    bin_max_speed: Dict[int, float] = {}
    cut_bins: set = set()

    for t, v in speed_events:
        bi = int(math.floor(float(t) / bin_sec))

        if v >= cut_speed_thr:
            cut_bins.add(bi)

        if v > speed_upper:
            continue

        prev = bin_max_speed.get(bi, 0.0)
        if v > prev:
            bin_max_speed[bi] = float(v)
        if v >= speed_thr:
            active_bins.add(bi)

    dual_slow_bins: set = set()
    for bi, track_speed_map in bin_track_speed.items():
        if not isinstance(track_speed_map, dict):
            continue
        vals = [float(v) for v in track_speed_map.values() if math.isfinite(float(v))]
        if len(vals) < dual_min_tracks:
            continue
        vals.sort(reverse=True)
        if vals[dual_min_tracks - 1] <= dual_slow_thr:
            dual_slow_bins.add(int(bi))

    cut_guard_bins: set = set()
    if cut_guard_sec > 0 and cut_bins:
        guard_bins = int(math.ceil(cut_guard_sec / bin_sec))
        for bi in cut_bins:
            for bj in range(int(bi) - guard_bins, int(bi) + guard_bins + 1):
                cut_guard_bins.add(int(bj))

    return {
        "trajectory_json": str(trajectory_json_path),
        "coordinate_system": coordinate_system,
        "bin_seconds": bin_sec,
        "speed_threshold": float(speed_thr),
        "speed_upper_bound": float(speed_upper),
        "dual_slow_speed_threshold": float(dual_slow_thr),
        "dual_slow_min_tracks": int(dual_min_tracks),
        "camera_cut_speed_threshold": float(cut_speed_thr),
        "camera_cut_guard_seconds": float(cut_guard_sec),
        "num_speed_samples": int(len(speed_samples)),
        "num_speed_events": int(len(speed_events)),
        "num_active_bins": int(len(active_bins)),
        "active_bins_set": active_bins,
        "num_presence_bins": int(len(presence_bins)),
        "presence_bins_set": presence_bins,
        "num_dual_slow_bins": int(len(dual_slow_bins)),
        "dual_slow_bins_set": dual_slow_bins,
        "num_cut_bins": int(len(cut_bins)),
        "cut_bins_set": cut_bins,
        "num_cut_guard_bins": int(len(cut_guard_bins)),
        "cut_guard_bins_set": cut_guard_bins,
        "bin_max_speed": bin_max_speed,
    }


def extend_rallies_with_motion_tail(
    rallies: List[Dict[str, float]],
    hit_events_all: Sequence[Dict[str, float]],
    motion_activity: Dict[str, object],
    max_extend_seconds: float,
    small_rally_max_extend_seconds: float,
    small_rally_max_hits: int,
    inactive_stop_seconds: float,
    next_hit_guard_seconds: float,
    min_extend_seconds: float,
    min_active_bins: int,
    min_active_ratio: float,
    pre_window_seconds: float,
    dynamic_speed_ratio: float,
    oof_grace_seconds: float,
    oof_presence_ratio: float,
    tail_dual_slow_stop_seconds: float,
) -> Tuple[List[Dict[str, float]], Dict[str, float]]:
    out: List[Dict[str, float]] = []

    bin_seconds = float(motion_activity.get("bin_seconds", 0.0) or 0.0)
    active_bins = motion_activity.get("active_bins_set", set())
    if not isinstance(active_bins, set):
        active_bins = set(active_bins)
    bin_max_speed = motion_activity.get("bin_max_speed", {})
    if not isinstance(bin_max_speed, dict):
        bin_max_speed = {}
    presence_bins = motion_activity.get("presence_bins_set", set())
    if not isinstance(presence_bins, set):
        presence_bins = set(presence_bins)
    speed_thr_global = float(motion_activity.get("speed_threshold", 0.0) or 0.0)
    speed_upper = float(motion_activity.get("speed_upper_bound", 0.0) or 0.0)
    dual_slow_bins = motion_activity.get("dual_slow_bins_set", set())
    if not isinstance(dual_slow_bins, set):
        dual_slow_bins = set(dual_slow_bins)
    cut_guard_bins = motion_activity.get("cut_guard_bins_set", set())
    if not isinstance(cut_guard_bins, set):
        cut_guard_bins = set(cut_guard_bins)

    hit_times = sorted(float(ev["time_sec"]) for ev in hit_events_all)

    if bin_seconds <= 0 or not active_bins:
        for row in rallies:
            r = dict(row)
            r["tail_motion_used"] = False
            r["tail_oof_fallback_used"] = False
            r["tail_camera_cut_blocked"] = False
            r["tail_dual_slow_stop_used"] = False
            r["tail_extended_by_motion_sec"] = 0.0
            r["tail_extended_to_sec"] = float(r["end_sec"])
            out.append(r)
        return out, {
            "enabled": True,
            "num_rallies_extended": 0,
            "total_extension_sec": 0.0,
            "max_extension_sec": 0.0,
        }

    max_extend = max(0.0, float(max_extend_seconds))
    sparse_cap = float(small_rally_max_extend_seconds)
    sparse_hits_thr = max(1, int(small_rally_max_hits))
    inactive_stop = max(0.0, float(inactive_stop_seconds))
    next_hit_guard = max(0.0, float(next_hit_guard_seconds))
    min_extend = max(0.0, float(min_extend_seconds))
    min_active_bins_int = max(1, int(min_active_bins))
    min_active_ratio_f = min(1.0, max(0.0, float(min_active_ratio)))
    pre_window = max(bin_seconds, float(pre_window_seconds))
    dynamic_ratio = max(0.1, float(dynamic_speed_ratio))
    oof_grace = max(0.0, float(oof_grace_seconds))
    oof_presence = min(1.0, max(0.0, float(oof_presence_ratio)))
    dual_slow_stop = max(0.0, float(tail_dual_slow_stop_seconds))

    extended_count = 0
    extended_total = 0.0

    for row in rallies:
        r = dict(row)
        start_t = float(r["start_sec"])
        end_t = float(r["end_sec"])

        next_idx = bisect.bisect_right(hit_times, end_t + 1e-9)
        next_hit = hit_times[next_idx] if next_idx < len(hit_times) else float("inf")

        max_extend_local = max_extend
        if sparse_cap >= 0 and int(r.get("num_hits", 0) or 0) <= sparse_hits_thr:
            max_extend_local = min(max_extend_local, max(0.0, sparse_cap))

        cap = end_t + max_extend_local
        if math.isfinite(next_hit):
            cap = min(cap, float(next_hit) - next_hit_guard)

        new_end = end_t
        if cap > end_t + min_extend:
            end_bin = int(math.floor(end_t / bin_seconds))
            pre_start_bin = int(math.floor(max(0.0, end_t - pre_window) / bin_seconds))
            pre_speeds = [
                float(bin_max_speed.get(bi, 0.0))
                for bi in range(pre_start_bin, end_bin + 1)
                if bi in bin_max_speed
            ]
            pre_ref_speed = speed_thr_global
            if pre_speeds:
                pre_speeds.sort()
                pre_ref_speed = _percentile(pre_speeds, 0.50)

            pre_ref_cap = pre_ref_speed
            if speed_thr_global > 0:
                pre_ref_cap = min(pre_ref_speed, speed_thr_global * 1.8)

            dynamic_thr = max(speed_thr_global, pre_ref_cap * dynamic_ratio)
            if speed_upper > 0:
                dynamic_thr = min(dynamic_thr, speed_upper)

            start_bin = end_bin + 1
            cap_bin = int(math.floor(cap / bin_seconds))

            last_active_t = None
            active_count = 0
            bins_seen = 0
            bins_seen_to_last_active = 0
            dual_slow_run_bins = 0
            for bi in range(start_bin, cap_bin + 1):
                bins_seen += 1
                t_right = (bi + 1) * bin_seconds

                # NOTE (temporary): 1.md tail camera-cut masking is disabled for A/B testing.
                # if bi in cut_guard_bins:
                #     r["tail_camera_cut_blocked"] = True
                #     break

                # NOTE (temporary): 1.md tail dual-slow stopping is disabled for A/B testing.
                # if dual_slow_stop > 0:
                #     if bi in dual_slow_bins:
                #         dual_slow_run_bins += 1
                #         if float(dual_slow_run_bins) * bin_seconds >= dual_slow_stop:
                #             r["tail_dual_slow_stop_used"] = True
                #             break
                #     else:
                #         dual_slow_run_bins = 0

                v_bin = float(bin_max_speed.get(bi, 0.0))
                is_active = v_bin >= dynamic_thr and (speed_upper <= 0 or v_bin <= speed_upper)
                if is_active:
                    active_count += 1
                    last_active_t = t_right
                    bins_seen_to_last_active = bins_seen
                elif last_active_t is not None and (t_right - last_active_t) > inactive_stop:
                    break

            if last_active_t is not None:
                activity_ratio = float(active_count) / float(max(1, bins_seen_to_last_active))
                if active_count >= min_active_bins_int and activity_ratio >= min_active_ratio_f:
                    candidate_end = min(cap, float(last_active_t))
                    if candidate_end - end_t >= min_extend:
                        new_end = candidate_end

            # Out-of-frame fallback: if trajectory presence is low near rally end,
            # give a small grace extension (bounded by cap).
            if new_end <= end_t + 1e-9 and oof_grace > 0:
                bins_total = max(1, end_bin - pre_start_bin + 1)
                present_cnt = sum(1 for bi in range(pre_start_bin, end_bin + 1) if bi in presence_bins)
                present_ratio = float(present_cnt) / float(bins_total)
                if present_ratio < oof_presence:
                    candidate_end = min(cap, end_t + oof_grace)
                    if candidate_end - end_t >= min_extend:
                        new_end = candidate_end
                        r["tail_oof_fallback_used"] = True

        delta = max(0.0, new_end - end_t)
        if "tail_oof_fallback_used" not in r:
            r["tail_oof_fallback_used"] = False

        if delta > 0:
            r["end_sec"] = float(new_end)
            r["duration_sec"] = max(1e-6, float(new_end) - start_t)
            r["density"] = float(r["num_hits"]) / float(r["duration_sec"])
            r["tail_motion_used"] = not bool(r.get("tail_oof_fallback_used", False))
            extended_count += 1
            extended_total += delta
        else:
            r["tail_motion_used"] = False

        r["tail_extended_by_motion_sec"] = float(delta)
        r["tail_extended_to_sec"] = float(new_end)
        out.append(r)

    return out, {
        "enabled": True,
        "num_rallies_extended": int(extended_count),
        "total_extension_sec": float(extended_total),
        "max_extension_sec": float(max((r.get("tail_extended_by_motion_sec", 0.0) for r in out), default=0.0)),
    }


def reindex_rally_ids(rallies: List[Dict[str, float]]) -> List[Dict[str, float]]:
    out: List[Dict[str, float]] = []
    for new_id, row in enumerate(rallies):
        r = dict(row)
        r["rally_id"] = int(new_id)
        out.append(r)
    return out


def refine_strict_rally_bounds(
    rallies: List[Dict[str, float]],
    start_backoff_seconds: float,
    end_extend_seconds: float,
    min_gap_seconds: float,
    video_duration_seconds: float,
) -> List[Dict[str, float]]:
    backoff = max(0.0, float(start_backoff_seconds))
    extend = max(0.0, float(end_extend_seconds))
    min_gap = max(0.0, float(min_gap_seconds))
    video_dur = float(video_duration_seconds)

    if (backoff <= 0 and extend <= 0) or not rallies:
        return [dict(r) for r in rallies]

    ordered = sorted((dict(r) for r in rallies), key=lambda x: float(x["start_sec"]))
    out: List[Dict[str, float]] = []
    n = len(ordered)

    for i, row in enumerate(ordered):
        original_start = float(row["start_sec"])
        original_end = float(row["end_sec"])
        if original_end <= original_start:
            original_end = original_start + 1e-6

        new_start = max(0.0, original_start - backoff)
        new_end = original_end + extend

        if i > 0:
            prev_end = float(out[-1]["end_sec"])
            new_start = max(new_start, prev_end + min_gap)

        if i < n - 1:
            next_start = float(ordered[i + 1]["start_sec"])
            new_end = min(new_end, next_start - min_gap)

        if video_dur > 0:
            new_end = min(new_end, video_dur)
            new_start = min(new_start, max(0.0, video_dur - 1e-6))

        if new_end <= new_start:
            new_start = original_start
            new_end = original_end
            if video_dur > 0:
                new_start = min(new_start, max(0.0, video_dur - 1e-6))
                new_end = min(new_end, video_dur)
            if new_end <= new_start:
                new_end = new_start + 1e-6

        row["start_sec"] = float(new_start)
        row["end_sec"] = float(new_end)
        row["duration_sec"] = max(1e-6, float(new_end - new_start))
        row["density"] = float(row["num_hits"]) / float(row["duration_sec"])
        out.append(row)

    return out


def enrich_clip_bounds(
    rallies: List[Dict[str, float]],
    pre_pad_seconds: float,
    post_pad_seconds: float,
    video_duration_seconds: float,
    gameplay_intervals: Sequence[Tuple[float, float]],
    clamp_to_gameplay_interval: bool,
) -> List[Dict[str, float]]:
    out: List[Dict[str, float]] = []
    video_dur = float(video_duration_seconds)

    for row in rallies:
        r = dict(row)
        start_t = float(r["start_sec"])
        end_t = float(r["end_sec"])

        clip_start = start_t - float(pre_pad_seconds)
        clip_end = end_t + float(post_pad_seconds)

        matched_interval = best_interval_for_window(start_t, end_t, gameplay_intervals)
        if matched_interval is not None:
            r["matched_interval_start"] = float(matched_interval[0])
            r["matched_interval_end"] = float(matched_interval[1])
            if clamp_to_gameplay_interval:
                clip_start = max(clip_start, float(matched_interval[0]))
                clip_end = min(clip_end, float(matched_interval[1]))
        else:
            r["matched_interval_start"] = -1.0
            r["matched_interval_end"] = -1.0

        clip_start = max(0.0, clip_start)
        if video_dur > 0:
            clip_end = min(video_dur, clip_end)

        if clip_end <= clip_start:
            clip_end = clip_start + 0.1
            if video_dur > 0:
                clip_end = min(video_dur, clip_end)

        r["clip_start_sec"] = float(clip_start)
        r["clip_end_sec"] = float(clip_end)
        r["clip_duration_sec"] = float(clip_end - clip_start)
        out.append(r)

    return out


def save_rallies_csv(rows: List[Dict[str, float]], output_csv: Path, decimals: int):
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    timecode_decimals = min(3, max(0, int(decimals)))
    include_clip = any(
        ("clip_start_sec" in row) or ("clip_end_sec" in row) or ("clip_duration_sec" in row)
        for row in rows
    )
    include_camera_cut = any("camera_cut" in row for row in rows)
    include_coverage = any(
        ("valid_coverage" in row)
        or ("valid_hit_ratio" in row)
        or ("valid_time_ratio" in row)
        for row in rows
    )
    include_tail = any(
        ("tail_extended_by_motion_sec" in row)
        or ("tail_motion_used" in row)
        or ("tail_oof_fallback_used" in row)
        or ("tail_camera_cut_blocked" in row)
        or ("tail_dual_slow_stop_used" in row)
        for row in rows
    )

    headers = [
        "rally_id",
        "cluster_id",
        "start_sec",
        "start_mmss",
        "end_sec",
        "end_mmss",
        "duration_sec",
        "duration_mmss",
    ]
    if include_clip:
        headers.extend(
            [
                "clip_start_sec",
                "clip_start_mmss",
                "clip_end_sec",
                "clip_end_mmss",
                "clip_duration_sec",
                "clip_duration_mmss",
            ]
        )
    if include_coverage:
        headers.extend([
            "valid_hit_count",
            "valid_hit_ratio",
            "valid_overlap_sec",
            "valid_overlap_mmss",
            "valid_time_ratio",
            "valid_coverage",
        ])
    if include_camera_cut:
        headers.append("camera_cut")
    if include_tail:
        headers.extend([
            "tail_motion_used",
            "tail_oof_fallback_used",
            "tail_camera_cut_blocked",
            "tail_dual_slow_stop_used",
            "tail_extended_by_motion_sec",
            "tail_extended_by_motion_mmss",
            "tail_extended_to_sec",
            "tail_extended_to_mmss",
        ])
    headers.extend(["num_hits", "density", "mean_p_hit", "max_p_hit", "hit_times", "hit_times_mmss"])

    with output_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        for row in rows:
            start_sec = float(row["start_sec"])
            end_sec = float(row["end_sec"])
            duration_sec = float(row["duration_sec"])
            values = [
                row["rally_id"],
                row["cluster_id"],
                round(start_sec, decimals),
                format_seconds_mmss(start_sec, timecode_decimals),
                round(end_sec, decimals),
                format_seconds_mmss(end_sec, timecode_decimals),
                round(duration_sec, decimals),
                format_seconds_mmss(duration_sec, timecode_decimals),
            ]
            if include_clip:
                clip_start = float(row.get("clip_start_sec", row["start_sec"]))
                clip_end = float(row.get("clip_end_sec", row["end_sec"]))
                clip_duration = float(
                    row.get(
                        "clip_duration_sec",
                        float(row["end_sec"]) - float(row["start_sec"]),
                    )
                )
                values.extend(
                    [
                        round(clip_start, decimals),
                        format_seconds_mmss(clip_start, timecode_decimals),
                        round(clip_end, decimals),
                        format_seconds_mmss(clip_end, timecode_decimals),
                        round(clip_duration, decimals),
                        format_seconds_mmss(clip_duration, timecode_decimals),
                    ]
                )
            if include_coverage:
                valid_overlap_sec = float(row.get("valid_overlap_sec", 0.0))
                values.extend(
                    [
                        int(row.get("valid_hit_count", 0)),
                        round(float(row.get("valid_hit_ratio", 0.0)), 6),
                        round(valid_overlap_sec, decimals),
                        format_seconds_mmss(valid_overlap_sec, timecode_decimals),
                        round(float(row.get("valid_time_ratio", 0.0)), 6),
                        round(float(row.get("valid_coverage", 0.0)), 6),
                    ]
                )
            if include_camera_cut:
                values.append(1 if bool(row.get("camera_cut", False)) else 0)
            if include_tail:
                tail_extended_by_motion_sec = float(row.get("tail_extended_by_motion_sec", 0.0))
                tail_extended_to_sec = float(row.get("tail_extended_to_sec", row.get("end_sec", 0.0)))
                values.extend(
                    [
                        1 if bool(row.get("tail_motion_used", False)) else 0,
                        1 if bool(row.get("tail_oof_fallback_used", False)) else 0,
                        1 if bool(row.get("tail_camera_cut_blocked", False)) else 0,
                        1 if bool(row.get("tail_dual_slow_stop_used", False)) else 0,
                        round(tail_extended_by_motion_sec, decimals),
                        format_seconds_mmss(tail_extended_by_motion_sec, timecode_decimals),
                        round(tail_extended_to_sec, decimals),
                        format_seconds_mmss(tail_extended_to_sec, timecode_decimals),
                    ]
                )
            hit_times = [round(float(t), decimals) for t in row["hit_times"]]
            hit_times_mmss = [
                format_seconds_mmss(float(t), timecode_decimals) for t in row["hit_times"]
            ]
            values.extend(
                [
                    row["num_hits"],
                    round(float(row["density"]), 6),
                    round(float(row["mean_p_hit"]), 6),
                    round(float(row["max_p_hit"]), 6),
                    json.dumps(hit_times, ensure_ascii=False),
                    json.dumps(hit_times_mmss, ensure_ascii=False),
                ]
            )
            writer.writerow(values)


def main():
    args = parse_args()
    if args.prob_threshold < 0 or args.prob_threshold > 1:
        raise ValueError("--prob-threshold must be in [0, 1]")
    if args.max_hit_gap_seconds <= 0:
        raise ValueError("--max-hit-gap-seconds must be > 0")
    if args.min_hits_per_rally <= 0:
        raise ValueError("--min-hits-per-rally must be > 0")
    if args.min_rally_duration <= 0:
        raise ValueError("--min-rally-duration must be > 0")
    if args.round_decimals < 0:
        raise ValueError("--round-decimals must be >= 0")
    if args.strict_start_backoff_seconds < 0:
        raise ValueError("--strict-start-backoff-seconds must be >= 0")
    if args.strict_end_extend_seconds < 0:
        raise ValueError("--strict-end-extend-seconds must be >= 0")
    if args.strict_boundary_min_gap_seconds < 0:
        raise ValueError("--strict-boundary-min-gap-seconds must be >= 0")
    if args.interval_margin_seconds < 0:
        raise ValueError("--interval-margin-seconds must be >= 0")
    if args.pre_pad_seconds < 0 or args.post_pad_seconds < 0:
        raise ValueError("--pre-pad-seconds/--post-pad-seconds must be >= 0")
    if args.min_valid_coverage < 0 or args.min_valid_coverage > 1:
        raise ValueError("--min-valid-coverage must be in [0, 1]")
    if args.tail_max_extend_seconds < 0:
        raise ValueError("--tail-max-extend-seconds must be >= 0")
    if args.tail_small_rally_max_extend_seconds >= 0 and args.tail_small_rally_max_extend_seconds > args.tail_max_extend_seconds:
        raise ValueError("--tail-small-rally-max-extend-seconds must be <= --tail-max-extend-seconds or <0 to disable")
    if args.tail_small_rally_max_hits <= 0:
        raise ValueError("--tail-small-rally-max-hits must be > 0")
    if args.tail_inactive_stop_seconds < 0:
        raise ValueError("--tail-inactive-stop-seconds must be >= 0")
    if args.tail_bin_seconds <= 0:
        raise ValueError("--tail-bin-seconds must be > 0")
    if args.tail_next_hit_guard_seconds < 0:
        raise ValueError("--tail-next-hit-guard-seconds must be >= 0")
    if args.tail_min_extend_seconds < 0:
        raise ValueError("--tail-min-extend-seconds must be >= 0")
    if args.tail_min_active_bins <= 0:
        raise ValueError("--tail-min-active-bins must be > 0")
    if args.tail_min_active_ratio < 0 or args.tail_min_active_ratio > 1:
        raise ValueError("--tail-min-active-ratio must be in [0, 1]")
    if args.tail_pre_window_seconds <= 0:
        raise ValueError("--tail-pre-window-seconds must be > 0")
    if args.tail_dynamic_speed_ratio <= 0:
        raise ValueError("--tail-dynamic-speed-ratio must be > 0")
    if args.internal_split_gap_seconds < 0:
        raise ValueError("--internal-split-gap-seconds must be >= 0")
    if args.internal_split_max_side_hits <= 0:
        raise ValueError("--internal-split-max-side-hits must be > 0")
    if args.internal_split_min_cluster_hits < 2:
        raise ValueError("--internal-split-min-cluster-hits must be >= 2")
    if args.motion_bridge_min_gap_seconds >= 0 and args.motion_bridge_min_gap_seconds > args.motion_bridge_max_gap_seconds:
        raise ValueError("--motion-bridge-min-gap-seconds must be <= --motion-bridge-max-gap-seconds")
    if args.motion_bridge_max_gap_seconds < 0:
        raise ValueError("--motion-bridge-max-gap-seconds must be >= 0")
    if args.motion_bridge_min_active_ratio < 0 or args.motion_bridge_min_active_ratio > 1:
        raise ValueError("--motion-bridge-min-active-ratio must be in [0, 1]")
    if args.motion_bridge_max_active_ratio < 0 or args.motion_bridge_max_active_ratio > 1:
        raise ValueError("--motion-bridge-max-active-ratio must be in [0, 1]")
    if args.motion_bridge_max_active_ratio < args.motion_bridge_min_active_ratio:
        raise ValueError("--motion-bridge-max-active-ratio must be >= --motion-bridge-min-active-ratio")
    if args.motion_bridge_min_presence_ratio < 0 or args.motion_bridge_min_presence_ratio > 1:
        raise ValueError("--motion-bridge-min-presence-ratio must be in [0, 1]")
    if args.motion_bridge_min_active_bins <= 0:
        raise ValueError("--motion-bridge-min-active-bins must be > 0")
    if args.motion_bridge_min_presence_bins <= 0:
        raise ValueError("--motion-bridge-min-presence-bins must be > 0")
    if args.motion_bridge_max_side_hits <= 0:
        raise ValueError("--motion-bridge-max-side-hits must be > 0")
    if args.motion_bridge_pause_seconds < 0:
        raise ValueError("--motion-bridge-pause-seconds must be >= 0")
    if args.camera_cut_guard_seconds < 0:
        raise ValueError("--camera-cut-guard-seconds must be >= 0")
    if args.dual_slow_min_tracks <= 0:
        raise ValueError("--dual-slow-min-tracks must be > 0")
    if args.tail_dual_slow_stop_seconds < 0:
        raise ValueError("--tail-dual-slow-stop-seconds must be >= 0")
    if args.tail_oof_grace_seconds < 0:
        raise ValueError("--tail-oof-grace-seconds must be >= 0")
    if args.tail_oof_presence_ratio < 0 or args.tail_oof_presence_ratio > 1:
        raise ValueError("--tail-oof-presence-ratio must be in [0, 1]")

    csv_path = Path(args.hit_events_csv)
    out_json = Path(args.output_json)
    out_csv = Path(args.output_csv) if args.output_csv else None
    trajectory_path = Path(args.trajectory_json) if args.trajectory_json else None
    if not csv_path.exists():
        raise FileNotFoundError(f"hit events CSV not found: {csv_path}")
    if trajectory_path is not None and not trajectory_path.exists():
        raise FileNotFoundError(f"trajectory JSON not found: {trajectory_path}")

    gameplay_intervals: List[Tuple[float, float]] = []
    if args.gameplay_intervals_csv:
        intervals_path = Path(args.gameplay_intervals_csv)
        if not intervals_path.exists():
            raise FileNotFoundError(f"gameplay intervals CSV not found: {intervals_path}")
        gameplay_intervals = load_gameplay_intervals_csv(intervals_path)

    hit_events_all = load_hit_events_from_csv(csv_path, prob_threshold=float(args.prob_threshold))
    if not hit_events_all:
        raise RuntimeError(
            "No hit events after filtering. Lower --prob-threshold or check CSV columns."
        )

    # Safety guard: avoid collapsing rallies when provided video duration is shorter
    # than detected hit timeline (common when reusing a wrong duration argument).
    effective_video_duration = float(args.video_duration_seconds)
    if effective_video_duration > 0:
        max_hit_time = max(float(ev.get("time_sec", 0.0)) for ev in hit_events_all)
        if effective_video_duration + 0.05 < max_hit_time:
            print(
                "[Warn] --video-duration-seconds is smaller than max hit time "
                f"({effective_video_duration:.3f}s < {max_hit_time:.3f}s). "
                "Disable duration clamp for this run."
            )
            effective_video_duration = 0.0

    gate_mode = str(args.gameplay_gate_mode).lower()
    if not gameplay_intervals:
        gate_mode = "off"

    if gate_mode == "hard":
        hit_events = filter_hit_events_by_intervals(
            hit_events_all,
            intervals=gameplay_intervals,
            margin=float(args.interval_margin_seconds),
        )
        if args.gameplay_intervals_csv and not hit_events:
            raise RuntimeError(
                "All hit events were removed by gameplay intervals in hard mode. "
                "Try gameplay-gate-mode=soft or increasing --interval-margin-seconds."
            )
    else:
        # soft/off mode: keep all audio hit candidates for clustering.
        hit_events = hit_events_all

    motion_activity: Optional[Dict[str, object]] = None
    if trajectory_path is not None:
        motion_activity = load_motion_activity_from_trajectory(
            trajectory_json_path=trajectory_path,
            bin_seconds=float(args.tail_bin_seconds),
            speed_threshold=float(args.tail_speed_threshold),
            dual_slow_speed_threshold=float(args.dual_slow_speed_threshold),
            dual_slow_min_tracks=int(args.dual_slow_min_tracks),
            camera_cut_speed_threshold=float(args.camera_cut_speed_threshold),
            camera_cut_guard_seconds=float(args.camera_cut_guard_seconds),
        )

    motion_bridge_mode = str(args.motion_bridge_mode).lower()
    if motion_bridge_mode == "auto":
        motion_bridge_enabled = motion_activity is not None
    elif motion_bridge_mode == "on":
        motion_bridge_enabled = motion_activity is not None
    else:
        motion_bridge_enabled = False

    motion_bridge_min_gap_seconds = float(args.motion_bridge_min_gap_seconds)
    if motion_bridge_min_gap_seconds < 0:
        motion_bridge_min_gap_seconds = float(args.max_hit_gap_seconds) + 0.6

    rallies, motion_bridge_stats = cluster_rallies(
        hit_events=hit_events,
        max_gap_seconds=float(args.max_hit_gap_seconds),
        min_hits=int(args.min_hits_per_rally),
        min_duration=float(args.min_rally_duration),
        internal_split_gap_seconds=float(args.internal_split_gap_seconds),
        internal_split_max_side_hits=int(args.internal_split_max_side_hits),
        internal_split_min_cluster_hits=int(args.internal_split_min_cluster_hits),
        motion_activity=motion_activity,
        motion_bridge_enabled=bool(motion_bridge_enabled),
        motion_bridge_min_gap_seconds=float(motion_bridge_min_gap_seconds),
        motion_bridge_max_gap_seconds=float(args.motion_bridge_max_gap_seconds),
        motion_bridge_min_active_ratio=float(args.motion_bridge_min_active_ratio),
        motion_bridge_max_active_ratio=float(args.motion_bridge_max_active_ratio),
        motion_bridge_min_presence_ratio=float(args.motion_bridge_min_presence_ratio),
        motion_bridge_min_active_bins=int(args.motion_bridge_min_active_bins),
        motion_bridge_min_presence_bins=int(args.motion_bridge_min_presence_bins),
        motion_bridge_max_side_hits=int(args.motion_bridge_max_side_hits),
        motion_bridge_allow_tiny_pair=bool(args.motion_bridge_allow_tiny_pair),
        motion_bridge_pause_seconds=float(args.motion_bridge_pause_seconds),
    )

    rallies = refine_strict_rally_bounds(
        rallies=rallies,
        start_backoff_seconds=float(args.strict_start_backoff_seconds),
        end_extend_seconds=float(args.strict_end_extend_seconds),
        min_gap_seconds=float(args.strict_boundary_min_gap_seconds),
        video_duration_seconds=float(effective_video_duration),
    )

    rallies_before_coverage = len(rallies)
    if gameplay_intervals and gate_mode == "soft":
        rallies = annotate_rallies_with_gameplay_coverage(
            rallies=rallies,
            intervals=gameplay_intervals,
            margin=float(args.interval_margin_seconds),
        )
        rallies = filter_rallies_by_valid_coverage(
            rallies=rallies,
            min_valid_coverage=float(args.min_valid_coverage),
        )
    elif gameplay_intervals:
        rallies = annotate_rallies_with_gameplay_coverage(
            rallies=rallies,
            intervals=gameplay_intervals,
            margin=float(args.interval_margin_seconds),
        )
    else:
        for r in rallies:
            r["valid_hit_count"] = int(r["num_hits"])
            r["valid_hit_ratio"] = 1.0
            r["valid_overlap_sec"] = float(r["duration_sec"])
            r["valid_time_ratio"] = 1.0
            r["valid_coverage"] = 1.0

    motion_tail_stats: Dict[str, float] = {
        "enabled": bool(motion_activity is not None),
        "num_rallies_extended": 0,
        "total_extension_sec": 0.0,
        "max_extension_sec": 0.0,
    }

    if motion_activity is not None:
        if rallies:
            rallies, motion_tail_stats = extend_rallies_with_motion_tail(
                rallies=rallies,
                hit_events_all=hit_events_all,
                motion_activity=motion_activity,
                max_extend_seconds=float(args.tail_max_extend_seconds),
                small_rally_max_extend_seconds=float(args.tail_small_rally_max_extend_seconds),
                small_rally_max_hits=int(args.tail_small_rally_max_hits),
                inactive_stop_seconds=float(args.tail_inactive_stop_seconds),
                next_hit_guard_seconds=float(args.tail_next_hit_guard_seconds),
                min_extend_seconds=float(args.tail_min_extend_seconds),
                min_active_bins=int(args.tail_min_active_bins),
                min_active_ratio=float(args.tail_min_active_ratio),
                pre_window_seconds=float(args.tail_pre_window_seconds),
                dynamic_speed_ratio=float(args.tail_dynamic_speed_ratio),
                oof_grace_seconds=float(args.tail_oof_grace_seconds),
                oof_presence_ratio=float(args.tail_oof_presence_ratio),
                tail_dual_slow_stop_seconds=float(args.tail_dual_slow_stop_seconds),
            )
    else:
        for r in rallies:
            r["tail_motion_used"] = False
            r["tail_oof_fallback_used"] = False
            r["tail_camera_cut_blocked"] = False
            r["tail_dual_slow_stop_used"] = False
            r["tail_extended_by_motion_sec"] = 0.0
            r["tail_extended_to_sec"] = float(r["end_sec"])

    for r in rallies:
        r.setdefault("tail_motion_used", False)
        r.setdefault("tail_oof_fallback_used", False)
        r.setdefault("tail_camera_cut_blocked", False)
        r.setdefault("tail_dual_slow_stop_used", False)
        r.setdefault("tail_extended_by_motion_sec", 0.0)
        r.setdefault("tail_extended_to_sec", float(r["end_sec"]))
        if motion_activity is not None:
            r["camera_cut"] = bool(_window_has_camera_cut(
                motion_activity,
                float(r.get("start_sec", 0.0)),
                float(r.get("end_sec", 0.0)),
            ))
        else:
            r["camera_cut"] = False

    rallies = reindex_rally_ids(rallies)

    rallies = enrich_clip_bounds(
        rallies=rallies,
        pre_pad_seconds=float(args.pre_pad_seconds),
        post_pad_seconds=float(args.post_pad_seconds),
        video_duration_seconds=float(effective_video_duration),
        gameplay_intervals=gameplay_intervals,
        clamp_to_gameplay_interval=bool(args.clamp_to_gameplay_interval),
    )

    motion_activity_payload = None
    if motion_activity is not None:
        motion_activity_payload = {
            "trajectory_json": str(motion_activity.get("trajectory_json", "")),
            "coordinate_system": str(motion_activity.get("coordinate_system", "")),
            "bin_seconds": float(motion_activity.get("bin_seconds", 0.0) or 0.0),
            "speed_threshold": float(motion_activity.get("speed_threshold", 0.0) or 0.0),
            "speed_upper_bound": float(motion_activity.get("speed_upper_bound", 0.0) or 0.0),
            "dual_slow_speed_threshold": float(motion_activity.get("dual_slow_speed_threshold", 0.0) or 0.0),
            "dual_slow_min_tracks": int(motion_activity.get("dual_slow_min_tracks", 0) or 0),
            "camera_cut_speed_threshold": float(motion_activity.get("camera_cut_speed_threshold", 0.0) or 0.0),
            "camera_cut_guard_seconds": float(motion_activity.get("camera_cut_guard_seconds", 0.0) or 0.0),
            "num_speed_samples": int(motion_activity.get("num_speed_samples", 0) or 0),
            "num_speed_events": int(motion_activity.get("num_speed_events", 0) or 0),
            "num_active_bins": int(motion_activity.get("num_active_bins", 0) or 0),
            "num_presence_bins": int(motion_activity.get("num_presence_bins", 0) or 0),
            "num_dual_slow_bins": int(motion_activity.get("num_dual_slow_bins", 0) or 0),
            "num_cut_bins": int(motion_activity.get("num_cut_bins", 0) or 0),
            "num_cut_guard_bins": int(motion_activity.get("num_cut_guard_bins", 0) or 0),
        }

    payload = {
        "source_hit_events_csv": str(csv_path),
        "source_gameplay_intervals_csv": str(args.gameplay_intervals_csv) if args.gameplay_intervals_csv else None,
        "source_trajectory_json": str(trajectory_path) if trajectory_path else None,
        "params": {
            "prob_threshold": float(args.prob_threshold),
            "max_hit_gap_seconds": float(args.max_hit_gap_seconds),
            "min_hits_per_rally": int(args.min_hits_per_rally),
            "min_rally_duration": float(args.min_rally_duration),
            "internal_split_gap_seconds": float(args.internal_split_gap_seconds),
            "internal_split_max_side_hits": int(args.internal_split_max_side_hits),
            "internal_split_min_cluster_hits": int(args.internal_split_min_cluster_hits),
            "motion_bridge_mode": motion_bridge_mode,
            "motion_bridge_min_gap_seconds": float(motion_bridge_min_gap_seconds),
            "motion_bridge_max_gap_seconds": float(args.motion_bridge_max_gap_seconds),
            "motion_bridge_min_active_ratio": float(args.motion_bridge_min_active_ratio),
            "motion_bridge_max_active_ratio": float(args.motion_bridge_max_active_ratio),
            "motion_bridge_min_presence_ratio": float(args.motion_bridge_min_presence_ratio),
            "motion_bridge_min_active_bins": int(args.motion_bridge_min_active_bins),
            "motion_bridge_min_presence_bins": int(args.motion_bridge_min_presence_bins),
            "motion_bridge_max_side_hits": int(args.motion_bridge_max_side_hits),
            "motion_bridge_allow_tiny_pair": bool(args.motion_bridge_allow_tiny_pair),
            "motion_bridge_pause_seconds": float(args.motion_bridge_pause_seconds),
            "camera_cut_speed_threshold": float(args.camera_cut_speed_threshold),
            "camera_cut_guard_seconds": float(args.camera_cut_guard_seconds),
            "interval_margin_seconds": float(args.interval_margin_seconds),
            "gameplay_gate_mode": gate_mode,
            "min_valid_coverage": float(args.min_valid_coverage),
            "trajectory_json": str(trajectory_path) if trajectory_path else None,
            "tail_max_extend_seconds": float(args.tail_max_extend_seconds),
            "tail_small_rally_max_extend_seconds": float(args.tail_small_rally_max_extend_seconds),
            "tail_small_rally_max_hits": int(args.tail_small_rally_max_hits),
            "tail_inactive_stop_seconds": float(args.tail_inactive_stop_seconds),
            "tail_bin_seconds": float(args.tail_bin_seconds),
            "tail_speed_threshold": float(args.tail_speed_threshold),
            "dual_slow_speed_threshold": float(args.dual_slow_speed_threshold),
            "dual_slow_min_tracks": int(args.dual_slow_min_tracks),
            "tail_next_hit_guard_seconds": float(args.tail_next_hit_guard_seconds),
            "tail_min_extend_seconds": float(args.tail_min_extend_seconds),
            "tail_min_active_bins": int(args.tail_min_active_bins),
            "tail_min_active_ratio": float(args.tail_min_active_ratio),
            "tail_pre_window_seconds": float(args.tail_pre_window_seconds),
            "tail_dynamic_speed_ratio": float(args.tail_dynamic_speed_ratio),
            "tail_oof_grace_seconds": float(args.tail_oof_grace_seconds),
            "tail_oof_presence_ratio": float(args.tail_oof_presence_ratio),
            "tail_dual_slow_stop_seconds": float(args.tail_dual_slow_stop_seconds),
            "pre_pad_seconds": float(args.pre_pad_seconds),
            "post_pad_seconds": float(args.post_pad_seconds),
            "video_duration_seconds": float(args.video_duration_seconds),
            "effective_video_duration_seconds": float(effective_video_duration),
            "strict_start_backoff_seconds": float(args.strict_start_backoff_seconds),
            "strict_end_extend_seconds": float(args.strict_end_extend_seconds),
            "strict_boundary_min_gap_seconds": float(args.strict_boundary_min_gap_seconds),
            "clamp_to_gameplay_interval": bool(args.clamp_to_gameplay_interval),
            "round_decimals": int(args.round_decimals),
        },
        "motion_activity": motion_activity_payload,
        "motion_tail_stats": {
            "enabled": bool(motion_tail_stats.get("enabled", False)),
            "num_rallies_extended": int(motion_tail_stats.get("num_rallies_extended", 0) or 0),
            "total_extension_sec": round(float(motion_tail_stats.get("total_extension_sec", 0.0) or 0.0), args.round_decimals),
            "max_extension_sec": round(float(motion_tail_stats.get("max_extension_sec", 0.0) or 0.0), args.round_decimals),
        },
        "motion_bridge_stats": {
            "enabled": bool(motion_bridge_stats.get("enabled", False)),
            "num_candidates": int(motion_bridge_stats.get("num_candidates", 0) or 0),
            "num_merged": int(motion_bridge_stats.get("num_merged", 0) or 0),
            "num_blocked_by_pause": int(motion_bridge_stats.get("num_blocked_by_pause", 0) or 0),
            "num_blocked_by_camera_cut": int(motion_bridge_stats.get("num_blocked_by_camera_cut", 0) or 0),
            "max_merged_gap_sec": round(float(motion_bridge_stats.get("max_merged_gap_sec", 0.0) or 0.0), args.round_decimals),
            "avg_merged_gap_sec": round(float(motion_bridge_stats.get("avg_merged_gap_sec", 0.0) or 0.0), args.round_decimals),
            "num_clusters_initial": int(motion_bridge_stats.get("num_clusters_initial", 0) or 0),
            "num_clusters_after_sparse_split": int(motion_bridge_stats.get("num_clusters_after_sparse_split", 0) or 0),
            "num_clusters_after_motion_bridge": int(motion_bridge_stats.get("num_clusters_after_motion_bridge", 0) or 0),
        },
        "num_hit_events_all": len(hit_events_all),
        "num_hit_events_after_gameplay_filter": len(hit_events),
        "num_gameplay_intervals": len(gameplay_intervals),
        "num_rallies_before_coverage_filter": int(rallies_before_coverage),
        "num_rallies": len(rallies),
        "rally": [
            [
                round(float(r["start_sec"]), args.round_decimals),
                round(float(r["end_sec"]), args.round_decimals),
            ]
            for r in rallies
        ],
        "rally_clip": [
            [
                round(float(r["clip_start_sec"]), args.round_decimals),
                round(float(r["clip_end_sec"]), args.round_decimals),
            ]
            for r in rallies
        ],
        "rallies": [
            {
                "rally_id": int(r["rally_id"]),
                "cluster_id": int(r["cluster_id"]),
                "start_sec": round(float(r["start_sec"]), args.round_decimals),
                "end_sec": round(float(r["end_sec"]), args.round_decimals),
                "duration_sec": round(float(r["duration_sec"]), args.round_decimals),
                "clip_start_sec": round(float(r["clip_start_sec"]), args.round_decimals),
                "clip_end_sec": round(float(r["clip_end_sec"]), args.round_decimals),
                "clip_duration_sec": round(float(r["clip_duration_sec"]), args.round_decimals),
                "num_hits": int(r["num_hits"]),
                "density": round(float(r["density"]), 6),
                "mean_p_hit": round(float(r["mean_p_hit"]), 6),
                "max_p_hit": round(float(r["max_p_hit"]), 6),
                "valid_hit_count": int(r.get("valid_hit_count", 0)),
                "valid_hit_ratio": round(float(r.get("valid_hit_ratio", 0.0)), 6),
                "valid_overlap_sec": round(float(r.get("valid_overlap_sec", 0.0)), args.round_decimals),
                "valid_time_ratio": round(float(r.get("valid_time_ratio", 0.0)), 6),
                "valid_coverage": round(float(r.get("valid_coverage", 0.0)), 6),
                "camera_cut": bool(r.get("camera_cut", False)),
                "tail_motion_used": bool(r.get("tail_motion_used", False)),
                "tail_oof_fallback_used": bool(r.get("tail_oof_fallback_used", False)),
                "tail_camera_cut_blocked": bool(r.get("tail_camera_cut_blocked", False)),
                "tail_dual_slow_stop_used": bool(r.get("tail_dual_slow_stop_used", False)),
                "tail_extended_by_motion_sec": round(float(r.get("tail_extended_by_motion_sec", 0.0)), args.round_decimals),
                "tail_extended_to_sec": round(float(r.get("tail_extended_to_sec", r["end_sec"])), args.round_decimals),
                "matched_interval_start": round(float(r.get("matched_interval_start", -1.0)), args.round_decimals),
                "matched_interval_end": round(float(r.get("matched_interval_end", -1.0)), args.round_decimals),
                "hit_times": [
                    round(float(t), args.round_decimals) for t in r["hit_times"]
                ],
            }
            for r in rallies
        ],
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if out_csv is not None:
        save_rallies_csv(rallies, out_csv, decimals=int(args.round_decimals))

    print(
        f"[Done] hits_all={len(hit_events_all)} "
        f"hits_after_filter={len(hit_events)} "
        f"rallies_before_coverage={rallies_before_coverage} "
        f"rallies={len(rallies)} gate_mode={gate_mode} "
        f"bridge_merged={int(motion_bridge_stats.get('num_merged', 0))} "
        f"tail_extended={int(motion_tail_stats.get('num_rallies_extended', 0))}"
    )
    print(f"[Output] {out_json}")
    if out_csv is not None:
        print(f"[Output] {out_csv}")


if __name__ == "__main__":
    main()




