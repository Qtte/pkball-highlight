
import argparse
import csv
import json
import math
import random
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


SPLIT_TUNE_KEYS = [
    "prob_threshold",
    "max_hit_gap_seconds",
    "min_hits_per_rally",
    "min_rally_duration",
    "internal_split_gap_seconds",
    "internal_split_max_side_hits",
    "internal_split_min_cluster_hits",
    "interval_margin_seconds",
    "min_valid_coverage",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="One-click: video -> hit_events -> rallies -> target JSON format."
    )
    parser.add_argument("--video", required=True, help="Input video path.")
    parser.add_argument(
        "--output-dir",
        default="trajectory2d_outputs",
        help="Output directory for generated files.",
    )
    parser.add_argument(
        "--match-id",
        default=None,
        help="Target rally_id prefix, e.g. match_001. Default: video stem.",
    )
    parser.add_argument(
        "--trajectory-json",
        default=None,
        help=(
            "Optional trajectory JSON for motion-tail fusion in rally splitting. "
            "If not set, split is audio-only."
        ),
    )
    parser.add_argument(
        "--gameplay-intervals-csv",
        default=None,
        help=(
            "Optional gameplay intervals CSV for soft/hard gating in split stage. "
            "If not set, gate behaves like off."
        ),
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Fallback FPS for frame conversion when trajectory FPS is unavailable.",
    )

    # Hit extraction defaults (current best for dataset_0327 pipeline)
    parser.add_argument(
        "--checkpoint",
        default="hit_ckpt_transfer_dataset0327_stratified_20260327_e12.pt",
    )
    parser.add_argument("--threshold", type=float, default=0.26)
    parser.add_argument("--event-min-gap-seconds", type=float, default=0.12)
    parser.add_argument("--patch-hop-seconds", type=float, default=0.12)
    parser.add_argument("--expand-seconds", type=float, default=0.00)

    # Rally split defaults (tuned)
    parser.add_argument("--prob-threshold", type=float, default=0.40)
    parser.add_argument("--max-hit-gap-seconds", type=float, default=3.8)
    parser.add_argument("--min-hits-per-rally", type=int, default=2)
    parser.add_argument("--min-rally-duration", type=float, default=2.0)
    parser.add_argument("--internal-split-gap-seconds", type=float, default=1.8)
    parser.add_argument("--internal-split-max-side-hits", type=int, default=3)
    parser.add_argument("--internal-split-min-cluster-hits", type=int, default=7)

    parser.add_argument(
        "--gameplay-gate-mode", choices=["off", "soft", "hard"], default="soft"
    )
    parser.add_argument("--interval-margin-seconds", type=float, default=0.16)
    parser.add_argument("--min-valid-coverage", type=float, default=0.35)

    parser.add_argument("--motion-bridge-mode", choices=["off", "on", "auto"], default="auto")
    parser.add_argument("--motion-bridge-min-gap-seconds", type=float, default=3.2)
    parser.add_argument("--motion-bridge-max-gap-seconds", type=float, default=6.8)
    parser.add_argument("--motion-bridge-min-active-ratio", type=float, default=0.35)
    parser.add_argument("--motion-bridge-max-active-ratio", type=float, default=0.685)
    parser.add_argument("--motion-bridge-min-presence-ratio", type=float, default=0.65)
    parser.add_argument("--motion-bridge-min-active-bins", type=int, default=6)
    parser.add_argument("--motion-bridge-min-presence-bins", type=int, default=6)
    parser.add_argument("--motion-bridge-max-side-hits", type=int, default=4)
    parser.add_argument("--motion-bridge-allow-tiny-pair", action="store_true")
    parser.add_argument("--motion-bridge-pause-seconds", type=float, default=1.0)
    parser.add_argument("--camera-cut-speed-threshold", type=float, default=-1.0)
    parser.add_argument("--camera-cut-guard-seconds", type=float, default=2.0)
    parser.add_argument("--dual-slow-speed-threshold", type=float, default=-1.0)
    parser.add_argument("--dual-slow-min-tracks", type=int, default=2)

    parser.add_argument("--pre-pad-seconds", type=float, default=0.35)
    parser.add_argument("--post-pad-seconds", type=float, default=0.55)
    parser.add_argument(
        "--video-duration-seconds",
        type=float,
        default=0.0,
        help="Optional video duration clamp. <=0 disables clamp.",
    )

    # Strict boundary refinement
    parser.add_argument("--strict-start-backoff-seconds", type=float, default=0.5)
    parser.add_argument("--strict-end-extend-seconds", type=float, default=0.1)
    parser.add_argument("--strict-boundary-min-gap-seconds", type=float, default=0.08)

    # Tail extension (trajectory fusion)
    parser.add_argument("--tail-max-extend-seconds", type=float, default=3.6)
    parser.add_argument("--tail-small-rally-max-extend-seconds", type=float, default=1.2)
    parser.add_argument("--tail-small-rally-max-hits", type=int, default=4)
    parser.add_argument("--tail-inactive-stop-seconds", type=float, default=1.2)
    parser.add_argument("--tail-next-hit-guard-seconds", type=float, default=0.06)
    parser.add_argument("--tail-min-extend-seconds", type=float, default=0.12)
    parser.add_argument("--tail-min-active-bins", type=int, default=2)
    parser.add_argument("--tail-min-active-ratio", type=float, default=0.25)
    parser.add_argument("--tail-pre-window-seconds", type=float, default=1.2)
    parser.add_argument("--tail-dynamic-speed-ratio", type=float, default=0.85)
    parser.add_argument("--tail-oof-grace-seconds", type=float, default=1.4)
    parser.add_argument("--tail-oof-presence-ratio", type=float, default=0.45)
    parser.add_argument("--tail-dual-slow-stop-seconds", type=float, default=1.5)

    parser.add_argument(
        "--auto-generalize",
        dest="auto_generalize",
        action="store_true",
        help="Auto-search split params per video for better cross-video generalization.",
    )
    parser.add_argument(
        "--no-auto-generalize",
        dest="auto_generalize",
        action="store_false",
        help="Disable auto-search and use given split params directly.",
    )
    parser.set_defaults(auto_generalize=True)
    parser.add_argument(
        "--auto-generalize-candidates",
        type=int,
        default=8,
        help="Number of split candidates to test in auto-generalize mode.",
    )
    parser.add_argument(
        "--auto-generalize-report-json",
        default=None,
        help="Optional report path. Default: <output-dir>/<video_stem>.auto_generalize.report.json",
    )

    return parser.parse_args()


def run_cmd(cmd: Sequence[str]) -> None:
    print("[Run]", " ".join(str(x) for x in cmd))
    subprocess.run(cmd, check=True)


def clamp(value: float, lo: float, hi: float) -> float:
    return max(float(lo), min(float(hi), float(value)))


def clamp_int(value: int, lo: int, hi: int) -> int:
    return max(int(lo), min(int(hi), int(round(float(value)))))


def q(values: Sequence[float], quantile: float, default: float) -> float:
    if not values:
        return float(default)
    arr = sorted(float(v) for v in values)
    if len(arr) == 1:
        return float(arr[0])
    qq = clamp(float(quantile), 0.0, 1.0)
    pos = qq * (len(arr) - 1)
    i0 = int(math.floor(pos))
    i1 = int(math.ceil(pos))
    if i0 == i1:
        return float(arr[i0])
    frac = pos - i0
    return float(arr[i0] * (1.0 - frac) + arr[i1] * frac)


def median(values: Sequence[float], default: float) -> float:
    if not values:
        return float(default)
    return float(statistics.median(float(v) for v in values))


def asym_penalty(value: float, lo: float, hi: float, low_scale: float = 1.0, high_scale: float = 1.0) -> float:
    v = float(value)
    if v < float(lo):
        return float(low_scale) * (float(lo) - v) / max(1e-6, abs(float(lo)))
    if v > float(hi):
        return float(high_scale) * (v - float(hi)) / max(1e-6, abs(float(hi)))
    return 0.0


def _find_first_existing_column(fieldnames: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    lower = {str(name).strip().lower(): name for name in fieldnames}
    for cand in candidates:
        key = str(cand).strip().lower()
        if key in lower:
            return str(lower[key])
    return None


def load_hit_events_from_csv(csv_path: Path) -> List[Dict[str, float]]:
    if not csv_path.exists():
        return []

    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            return []
        time_col = _find_first_existing_column(
            reader.fieldnames,
            ["time_sec", "hit_time_sec", "timestamp", "time", "t", "peak_time_sec"],
        )
        if time_col is None:
            return []
        prob_col = _find_first_existing_column(
            reader.fieldnames,
            ["p_hit", "prob", "probability", "score", "confidence"],
        )

        events: List[Dict[str, float]] = []
        for row in reader:
            raw_t = row.get(time_col, "")
            if raw_t is None or str(raw_t).strip() == "":
                continue
            try:
                t_sec = float(raw_t)
            except ValueError:
                continue
            if not math.isfinite(t_sec):
                continue

            prob = 1.0
            if prob_col is not None:
                raw_prob = row.get(prob_col, "")
                try:
                    prob = float(raw_prob)
                except (TypeError, ValueError):
                    prob = 0.0
            events.append({"time_sec": float(t_sec), "p_hit": float(prob)})

    events.sort(key=lambda x: float(x["time_sec"]))
    return events


def load_gameplay_total_seconds(csv_path: Path) -> float:
    if not csv_path.exists():
        return 0.0
    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            return 0.0
        start_col = _find_first_existing_column(reader.fieldnames, ["start_sec", "start", "interval_start", "s"])
        end_col = _find_first_existing_column(reader.fieldnames, ["end_sec", "end", "interval_end", "e"])
        if start_col is None or end_col is None:
            return 0.0

        total = 0.0
        for row in reader:
            try:
                s = float(row.get(start_col, ""))
                e = float(row.get(end_col, ""))
            except (TypeError, ValueError):
                continue
            if math.isfinite(s) and math.isfinite(e) and e > s:
                total += (e - s)
        return float(total)


def infer_effective_duration_seconds(
    gameplay_intervals_csv: Optional[str],
    video_duration_seconds: float,
    hit_events: Sequence[Dict[str, float]],
) -> float:
    if gameplay_intervals_csv:
        total = load_gameplay_total_seconds(Path(gameplay_intervals_csv))
        if total > 0:
            return float(total)
    if float(video_duration_seconds) > 0:
        return float(video_duration_seconds)
    if hit_events:
        return float(max(float(ev["time_sec"]) for ev in hit_events) + 1.0)
    return 0.0

def split_params_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "prob_threshold": float(args.prob_threshold),
        "max_hit_gap_seconds": float(args.max_hit_gap_seconds),
        "min_hits_per_rally": int(args.min_hits_per_rally),
        "min_rally_duration": float(args.min_rally_duration),
        "internal_split_gap_seconds": float(args.internal_split_gap_seconds),
        "internal_split_max_side_hits": int(args.internal_split_max_side_hits),
        "internal_split_min_cluster_hits": int(args.internal_split_min_cluster_hits),
        "interval_margin_seconds": float(args.interval_margin_seconds),
        "min_valid_coverage": float(args.min_valid_coverage),
    }


def normalize_split_params(params: Dict[str, Any]) -> Dict[str, Any]:
    p = dict(params)
    p["prob_threshold"] = round(clamp(float(p["prob_threshold"]), 0.0, 0.95), 4)
    p["max_hit_gap_seconds"] = round(clamp(float(p["max_hit_gap_seconds"]), 2.0, 6.5), 3)
    p["min_hits_per_rally"] = clamp_int(int(p["min_hits_per_rally"]), 2, 6)
    p["min_rally_duration"] = round(clamp(float(p["min_rally_duration"]), 1.0, 4.5), 3)
    p["internal_split_gap_seconds"] = round(clamp(float(p["internal_split_gap_seconds"]), 0.8, 3.8), 3)
    p["internal_split_max_side_hits"] = clamp_int(int(p["internal_split_max_side_hits"]), 2, 8)
    p["internal_split_min_cluster_hits"] = clamp_int(int(p["internal_split_min_cluster_hits"]), 4, 14)
    p["interval_margin_seconds"] = round(clamp(float(p["interval_margin_seconds"]), 0.0, 0.5), 3)
    p["min_valid_coverage"] = round(clamp(float(p["min_valid_coverage"]), 0.0, 0.95), 3)

    if float(p["internal_split_gap_seconds"]) >= float(p["max_hit_gap_seconds"]):
        p["internal_split_gap_seconds"] = round(max(0.8, float(p["max_hit_gap_seconds"]) * 0.72), 3)
    return p


def build_adaptive_anchor_params(
    base_params: Dict[str, Any],
    hit_events: Sequence[Dict[str, float]],
    effective_duration_seconds: float,
    gameplay_gate_mode: str,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    anchor = normalize_split_params(base_params)
    if not hit_events:
        return anchor, {"hits_count": 0.0, "hits_per_minute": 0.0, "gap_q85": 0.0, "gap_q92": 0.0}

    times = sorted(float(ev["time_sec"]) for ev in hit_events)
    probs = sorted(float(ev.get("p_hit", 1.0)) for ev in hit_events)
    gaps = []
    for a, b in zip(times[:-1], times[1:]):
        g = b - a
        if 0.02 < g <= 12.0:
            gaps.append(g)
    short_gaps = [g for g in gaps if g <= 8.0]

    gap_q85 = q(short_gaps, 0.85, float(anchor["internal_split_gap_seconds"]) * 1.3)
    gap_q92 = q(short_gaps, 0.92, float(anchor["max_hit_gap_seconds"]))

    adaptive_max_gap = clamp(max(2.6, gap_q92 * 1.18), 2.6, 4.2)
    adaptive_split_gap = clamp(
        min(adaptive_max_gap - 1.20, max(1.1, gap_q85 * 0.65)),
        1.1,
        1.95,
    )

    duration_for_density = float(effective_duration_seconds)
    if duration_for_density <= 0:
        duration_for_density = max(1.0, float(times[-1] - times[0]))
    hits_per_min = len(times) / (duration_for_density / 60.0)

    if hits_per_min < 7.0:
        min_hits = 2
        min_duration = min(float(anchor["min_rally_duration"]), 1.5)
        prob_threshold = max(0.18, float(anchor["prob_threshold"]) - 0.07)
    elif hits_per_min > 16.0:
        min_hits = max(int(anchor["min_hits_per_rally"]), 3)
        min_duration = max(float(anchor["min_rally_duration"]), 1.8)
        prob_threshold = min(0.50, float(anchor["prob_threshold"]))
    else:
        min_hits = int(anchor["min_hits_per_rally"])
        min_duration = float(anchor["min_rally_duration"])
        prob_threshold = float(anchor["prob_threshold"])

    if str(gameplay_gate_mode).lower() == "off":
        min_valid_coverage = float(anchor["min_valid_coverage"])
    elif hits_per_min < 8.5:
        min_valid_coverage = max(0.10, float(anchor["min_valid_coverage"]) - 0.08)
    else:
        min_valid_coverage = float(anchor["min_valid_coverage"])

    anchor.update(
        {
            "prob_threshold": prob_threshold,
            "max_hit_gap_seconds": adaptive_max_gap,
            "min_hits_per_rally": min_hits,
            "min_rally_duration": min_duration,
            "internal_split_gap_seconds": adaptive_split_gap,
            "min_valid_coverage": min_valid_coverage,
        }
    )
    anchor = normalize_split_params(anchor)

    stats = {
        "hits_count": float(len(times)),
        "hits_per_minute": float(hits_per_min),
        "gap_q85": float(gap_q85),
        "gap_q92": float(gap_q92),
        "p_q25": float(q(probs, 0.25, float(anchor["prob_threshold"]))),
        "p_q50": float(q(probs, 0.50, float(anchor["prob_threshold"]))),
        "p_q75": float(q(probs, 0.75, float(anchor["prob_threshold"]))),
    }
    return anchor, stats


def dedupe_candidates(candidates: Sequence[Tuple[str, Dict[str, Any]]]) -> List[Tuple[str, Dict[str, Any]]]:
    out: List[Tuple[str, Dict[str, Any]]] = []
    seen = set()
    for name, params in candidates:
        p = normalize_split_params(params)
        key = tuple(p[k] for k in SPLIT_TUNE_KEYS)
        if key in seen:
            continue
        seen.add(key)
        out.append((str(name), p))
    return out


def build_auto_generalize_candidates(
    base_params: Dict[str, Any],
    anchor_params: Dict[str, Any],
    candidate_budget: int,
    seed_text: str,
) -> List[Tuple[str, Dict[str, Any]]]:
    base = normalize_split_params(base_params)
    anchor = normalize_split_params(anchor_params)

    def tweak(src: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
        p = dict(src)
        p.update(kwargs)
        return normalize_split_params(p)

    fixed = [
        ("base", base),
        ("adaptive_anchor", anchor),
        (
            "recall_soft",
            tweak(
                anchor,
                prob_threshold=float(anchor["prob_threshold"]) - 0.08,
                max_hit_gap_seconds=float(anchor["max_hit_gap_seconds"]) + 0.28,
                min_hits_per_rally=2,
                min_rally_duration=min(float(anchor["min_rally_duration"]), 1.4),
                internal_split_gap_seconds=float(anchor["internal_split_gap_seconds"]) - 0.12,
                internal_split_max_side_hits=int(anchor["internal_split_max_side_hits"]) + 1,
                internal_split_min_cluster_hits=int(anchor["internal_split_min_cluster_hits"]) - 1,
                min_valid_coverage=float(anchor["min_valid_coverage"]) - 0.08,
            ),
        ),
        (
            "recall_boost",
            tweak(
                anchor,
                prob_threshold=float(anchor["prob_threshold"]) - 0.12,
                max_hit_gap_seconds=float(anchor["max_hit_gap_seconds"]) + 0.45,
                min_hits_per_rally=2,
                min_rally_duration=1.2,
                internal_split_gap_seconds=min(1.6, float(anchor["internal_split_gap_seconds"]) - 0.20),
                internal_split_max_side_hits=int(anchor["internal_split_max_side_hits"]) + 1,
                internal_split_min_cluster_hits=max(5, int(anchor["internal_split_min_cluster_hits"]) - 2),
                interval_margin_seconds=float(anchor["interval_margin_seconds"]) + 0.02,
                min_valid_coverage=float(anchor["min_valid_coverage"]) - 0.12,
            ),
        ),
        (
            "balanced_split",
            tweak(
                anchor,
                prob_threshold=float(anchor["prob_threshold"]) - 0.05,
                max_hit_gap_seconds=float(anchor["max_hit_gap_seconds"]) + 0.12,
                min_hits_per_rally=max(2, int(anchor["min_hits_per_rally"])),
                min_rally_duration=min(1.6, float(anchor["min_rally_duration"])),
                internal_split_gap_seconds=min(1.75, float(anchor["internal_split_gap_seconds"])),
                internal_split_max_side_hits=3,
                internal_split_min_cluster_hits=max(6, int(anchor["internal_split_min_cluster_hits"])),
            ),
        ),
        (
            "balanced_legacy",
            tweak(
                anchor,
                prob_threshold=0.30,
                max_hit_gap_seconds=3.6,
                min_hits_per_rally=3,
                min_rally_duration=1.4,
                internal_split_gap_seconds=1.6,
                internal_split_max_side_hits=3,
                internal_split_min_cluster_hits=7,
                min_valid_coverage=min(0.20, float(anchor["min_valid_coverage"])),
            ),
        ),
        (
            "anti_merge",
            tweak(
                anchor,
                prob_threshold=float(anchor["prob_threshold"]) + 0.02,
                max_hit_gap_seconds=float(anchor["max_hit_gap_seconds"]) - 0.35,
                min_hits_per_rally=max(3, int(anchor["min_hits_per_rally"])),
                min_rally_duration=max(1.8, float(anchor["min_rally_duration"])),
                internal_split_gap_seconds=float(anchor["internal_split_gap_seconds"]) - 0.25,
                internal_split_max_side_hits=3,
                internal_split_min_cluster_hits=max(6, int(anchor["internal_split_min_cluster_hits"])),
                min_valid_coverage=float(anchor["min_valid_coverage"]) + 0.02,
            ),
        ),
        (
            "precision_guard",
            tweak(
                anchor,
                prob_threshold=float(anchor["prob_threshold"]) + 0.05,
                max_hit_gap_seconds=float(anchor["max_hit_gap_seconds"]) - 0.55,
                min_hits_per_rally=max(3, int(anchor["min_hits_per_rally"]) + 1),
                min_rally_duration=max(2.0, float(anchor["min_rally_duration"]) + 0.2),
                internal_split_gap_seconds=float(anchor["internal_split_gap_seconds"]) - 0.35,
                internal_split_max_side_hits=2,
                internal_split_min_cluster_hits=max(7, int(anchor["internal_split_min_cluster_hits"]) + 1),
                min_valid_coverage=float(anchor["min_valid_coverage"]) + 0.04,
            ),
        ),
    ]

    fixed = dedupe_candidates(fixed)
    budget = clamp_int(int(candidate_budget), 2, 24)
    if len(fixed) >= budget:
        return fixed[:budget]

    seed = int(sum(ord(ch) for ch in str(seed_text)) + len(fixed) * 97)
    rng = random.Random(seed)
    cands = list(fixed)
    while len(cands) < budget:
        src = anchor if rng.random() < 0.7 else base
        c = tweak(
            src,
            prob_threshold=float(src["prob_threshold"]) + rng.uniform(-0.12, 0.06),
            max_hit_gap_seconds=float(src["max_hit_gap_seconds"]) + rng.uniform(-0.55, 0.55),
            min_hits_per_rally=int(src["min_hits_per_rally"]) + rng.choice([-1, 0, 0, 1]),
            min_rally_duration=float(src["min_rally_duration"]) + rng.uniform(-0.45, 0.45),
            internal_split_gap_seconds=float(src["internal_split_gap_seconds"]) + rng.uniform(-0.35, 0.35),
            internal_split_max_side_hits=int(src["internal_split_max_side_hits"]) + rng.choice([-1, 0, 1]),
            internal_split_min_cluster_hits=int(src["internal_split_min_cluster_hits"]) + rng.choice([-2, -1, 0, 1]),
            interval_margin_seconds=float(src["interval_margin_seconds"]) + rng.uniform(-0.03, 0.05),
            min_valid_coverage=float(src["min_valid_coverage"]) + rng.uniform(-0.10, 0.06),
        )
        cands.append((f"jitter_{len(cands) + 1:02d}", c))
        cands = dedupe_candidates(cands)

    return cands[:budget]

def build_split_cmd(
    args: argparse.Namespace,
    hit_csv: Path,
    output_json: Path,
    output_csv: Optional[Path],
    overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[List[str], Dict[str, Any]]:
    params = split_params_from_args(args)
    if overrides:
        params.update(overrides)
    params = normalize_split_params(params)

    cmd: List[str] = [
        sys.executable,
        "scripts/split_rallies.py",
        "--hit-events-csv",
        str(hit_csv),
        "--output-json",
        str(output_json),
        "--prob-threshold",
        str(params["prob_threshold"]),
        "--max-hit-gap-seconds",
        str(params["max_hit_gap_seconds"]),
        "--min-hits-per-rally",
        str(params["min_hits_per_rally"]),
        "--min-rally-duration",
        str(params["min_rally_duration"]),
        "--internal-split-gap-seconds",
        str(params["internal_split_gap_seconds"]),
        "--internal-split-max-side-hits",
        str(params["internal_split_max_side_hits"]),
        "--internal-split-min-cluster-hits",
        str(params["internal_split_min_cluster_hits"]),
        "--interval-margin-seconds",
        str(params["interval_margin_seconds"]),
        "--gameplay-gate-mode",
        str(args.gameplay_gate_mode),
        "--min-valid-coverage",
        str(params["min_valid_coverage"]),
        "--strict-start-backoff-seconds",
        str(args.strict_start_backoff_seconds),
        "--strict-end-extend-seconds",
        str(args.strict_end_extend_seconds),
        "--strict-boundary-min-gap-seconds",
        str(args.strict_boundary_min_gap_seconds),
        "--pre-pad-seconds",
        str(args.pre_pad_seconds),
        "--post-pad-seconds",
        str(args.post_pad_seconds),
    ]

    if output_csv is not None:
        cmd.extend(["--output-csv", str(output_csv)])

    if args.gameplay_intervals_csv:
        cmd.extend(["--gameplay-intervals-csv", str(args.gameplay_intervals_csv)])

    if float(args.video_duration_seconds) > 0:
        cmd.extend(["--video-duration-seconds", str(args.video_duration_seconds)])

    if args.trajectory_json:
        cmd.extend(
            [
                "--trajectory-json",
                str(args.trajectory_json),
                "--tail-max-extend-seconds",
                str(args.tail_max_extend_seconds),
                "--tail-small-rally-max-extend-seconds",
                str(args.tail_small_rally_max_extend_seconds),
                "--tail-small-rally-max-hits",
                str(args.tail_small_rally_max_hits),
                "--tail-inactive-stop-seconds",
                str(args.tail_inactive_stop_seconds),
                "--tail-next-hit-guard-seconds",
                str(args.tail_next_hit_guard_seconds),
                "--tail-min-extend-seconds",
                str(args.tail_min_extend_seconds),
                "--tail-min-active-bins",
                str(args.tail_min_active_bins),
                "--tail-min-active-ratio",
                str(args.tail_min_active_ratio),
                "--tail-pre-window-seconds",
                str(args.tail_pre_window_seconds),
                "--tail-dynamic-speed-ratio",
                str(args.tail_dynamic_speed_ratio),
                "--tail-oof-grace-seconds",
                str(args.tail_oof_grace_seconds),
                "--tail-oof-presence-ratio",
                str(args.tail_oof_presence_ratio),
                "--motion-bridge-mode",
                str(args.motion_bridge_mode),
                "--motion-bridge-min-gap-seconds",
                str(args.motion_bridge_min_gap_seconds),
                "--motion-bridge-max-gap-seconds",
                str(args.motion_bridge_max_gap_seconds),
                "--motion-bridge-min-active-ratio",
                str(args.motion_bridge_min_active_ratio),
                "--motion-bridge-max-active-ratio",
                str(args.motion_bridge_max_active_ratio),
                "--motion-bridge-min-presence-ratio",
                str(args.motion_bridge_min_presence_ratio),
                "--motion-bridge-min-active-bins",
                str(args.motion_bridge_min_active_bins),
                "--motion-bridge-min-presence-bins",
                str(args.motion_bridge_min_presence_bins),
                "--motion-bridge-max-side-hits",
                str(args.motion_bridge_max_side_hits),
                "--motion-bridge-pause-seconds",
                str(args.motion_bridge_pause_seconds),
                "--camera-cut-speed-threshold",
                str(args.camera_cut_speed_threshold),
                "--camera-cut-guard-seconds",
                str(args.camera_cut_guard_seconds),
                "--dual-slow-speed-threshold",
                str(args.dual_slow_speed_threshold),
                "--dual-slow-min-tracks",
                str(args.dual_slow_min_tracks),
                "--tail-dual-slow-stop-seconds",
                str(args.tail_dual_slow_stop_seconds),
            ]
        )
        if bool(args.motion_bridge_allow_tiny_pair):
            cmd.append("--motion-bridge-allow-tiny-pair")

    return cmd, params


def score_split_payload(payload: Dict[str, Any], effective_duration_seconds: float, gameplay_gate_mode: str) -> Dict[str, float]:
    rallies_raw = payload.get("rallies", [])
    rallies = rallies_raw if isinstance(rallies_raw, list) else []
    if not rallies:
        return {
            "score": -1e9,
            "num_rallies": 0.0,
            "coverage": 0.0,
            "rallies_per_minute": 0.0,
            "median_duration_sec": 0.0,
            "p90_duration_sec": 0.0,
            "median_hits": 0.0,
            "hit_utilization": 0.0,
            "tiny_ratio": 1.0,
            "long_ratio": 1.0,
            "merge_suspect_ratio": 1.0,
            "penalty": 1e9,
        }

    durations = [max(0.0, float(r.get("duration_sec", 0.0))) for r in rallies]
    hits = [max(0, int(r.get("num_hits", 0))) for r in rallies]
    ends = [float(r.get("end_sec", 0.0)) for r in rallies]
    num_rallies = len(rallies)

    eff = float(effective_duration_seconds)
    if eff <= 0:
        params = payload.get("params", {}) if isinstance(payload.get("params"), dict) else {}
        for key in ["effective_video_duration_seconds", "video_duration_seconds"]:
            try:
                cand = float(params.get(key, 0.0))
            except (TypeError, ValueError):
                cand = 0.0
            if cand > 0:
                eff = cand
                break
    if eff <= 0:
        eff = max(1.0, max(ends) + 1.0)

    total_duration = float(sum(durations))
    coverage = total_duration / max(eff, 1e-6)
    rpm = float(num_rallies) / max(eff / 60.0, 1e-6)
    med_d = median(durations, 0.0)
    p90_d = q(durations, 0.90, med_d)
    med_h = median(hits, 0.0)
    p90_h = q(hits, 0.90, med_h)

    tiny_ratio = sum(1 for d in durations if d <= 2.2) / max(1, num_rallies)
    long_ratio = sum(1 for d in durations if d >= 16.0) / max(1, num_rallies)
    merge_ratio = sum(1 for d, h in zip(durations, hits) if d >= 22.0 or h >= 12) / max(1, num_rallies)

    hits_after = int(payload.get("num_hit_events_after_gameplay_filter", 0) or 0)
    hit_util = float(sum(hits)) / max(1.0, float(hits_after))

    bridge_stats = payload.get("motion_bridge_stats", {})
    if not isinstance(bridge_stats, dict):
        bridge_stats = {}
    bridge_ratio = float(bridge_stats.get("num_merged", 0) or 0) / max(1.0, float(num_rallies))

    gate_mode = str(gameplay_gate_mode).lower()
    if gate_mode == "off":
        cov_lo, cov_hi = 0.10, 0.66
    else:
        cov_lo, cov_hi = 0.13, 0.52

    penalty = 0.0
    penalty += 24.0 * asym_penalty(coverage, cov_lo, cov_hi, low_scale=1.7, high_scale=1.45)
    penalty += 14.0 * asym_penalty(rpm, 0.8, 3.6, low_scale=1.25, high_scale=1.45)
    penalty += 10.0 * asym_penalty(med_d, 3.0, 11.5, low_scale=1.05, high_scale=1.2)
    penalty += 6.0 * asym_penalty(p90_d, 5.5, 19.0, low_scale=1.0, high_scale=1.3)
    penalty += 8.0 * asym_penalty(med_h, 3.0, 8.5, low_scale=1.2, high_scale=1.05)
    penalty += 4.0 * asym_penalty(p90_h, 5.0, 12.0, low_scale=1.0, high_scale=1.0)
    penalty += 20.0 * max(0.0, 0.55 - hit_util)
    penalty += 10.0 * tiny_ratio
    penalty += 18.0 * long_ratio
    penalty += 16.0 * merge_ratio
    penalty += 8.0 * bridge_ratio

    return {
        "score": float(100.0 - penalty),
        "num_rallies": float(num_rallies),
        "coverage": float(coverage),
        "rallies_per_minute": float(rpm),
        "median_duration_sec": float(med_d),
        "p90_duration_sec": float(p90_d),
        "median_hits": float(med_h),
        "p90_hits": float(p90_h),
        "hit_utilization": float(hit_util),
        "tiny_ratio": float(tiny_ratio),
        "long_ratio": float(long_ratio),
        "merge_suspect_ratio": float(merge_ratio),
        "bridge_ratio": float(bridge_ratio),
        "penalty": float(penalty),
    }


def run_auto_generalize(
    args: argparse.Namespace,
    hit_csv: Path,
    output_dir: Path,
    stem: str,
    hit_events: Sequence[Dict[str, float]],
    effective_duration_seconds: float,
) -> Tuple[Optional[Dict[str, Any]], Optional[Path]]:
    if len(hit_events) < 8:
        print("[AutoGen] Skip: too few hit events for robust search.")
        return None, None

    base_params = split_params_from_args(args)
    anchor_params, anchor_stats = build_adaptive_anchor_params(
        base_params=base_params,
        hit_events=hit_events,
        effective_duration_seconds=effective_duration_seconds,
        gameplay_gate_mode=str(args.gameplay_gate_mode),
    )
    candidates = build_auto_generalize_candidates(
        base_params=base_params,
        anchor_params=anchor_params,
        candidate_budget=int(args.auto_generalize_candidates),
        seed_text=stem,
    )
    if len(candidates) <= 1:
        return normalize_split_params(base_params), None

    tmp_dir = output_dir / "_auto_generalize_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    total = len(candidates)
    for idx, (name, params) in enumerate(candidates, start=1):
        tmp_json = tmp_dir / f"{stem}.cand_{idx:02d}.rallies.json"
        cmd, _ = build_split_cmd(args, hit_csv, tmp_json, None, overrides=params)
        print(f"[AutoGen] Evaluate {idx}/{total}: profile={name}")
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as exc:
            print(f"[AutoGen] Candidate failed ({name}): {exc}")
            continue

        try:
            payload = json.loads(tmp_json.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[AutoGen] Candidate json parse failed ({name}): {exc}")
            continue

        metrics = score_split_payload(
            payload=payload,
            effective_duration_seconds=effective_duration_seconds,
            gameplay_gate_mode=str(args.gameplay_gate_mode),
        )
        results.append({"profile": str(name), "params": dict(params), "metrics": metrics})

        try:
            tmp_json.unlink()
        except OSError:
            pass

    if not results:
        return normalize_split_params(base_params), None

    results.sort(key=lambda x: float(x["metrics"]["score"]), reverse=True)
    top = results[: min(5, len(results))]

    # Recall-friendly tie-break: among near-top scores, prefer the candidate
    # with more rallies as long as long/merge ratios stay reasonable.
    best_score = float(results[0]["metrics"]["score"])
    near_top = [
        item
        for item in results
        if float(item["metrics"].get("score", -1e9)) >= best_score - 0.35
    ]
    coverage_cap = 0.58 if str(args.gameplay_gate_mode).lower() == "off" else 0.55
    safe_near_top = [
        item
        for item in near_top
        if float(item["metrics"].get("coverage", 0.0)) <= coverage_cap
        and float(item["metrics"].get("long_ratio", 1.0)) <= 0.18
        and float(item["metrics"].get("merge_suspect_ratio", 1.0)) <= 0.12
    ]
    if safe_near_top:
        best = max(
            safe_near_top,
            key=lambda x: (
                float(x["metrics"].get("num_rallies", 0.0)),
                float(x["metrics"].get("hit_utilization", 0.0)),
                float(x["metrics"].get("score", -1e9)),
            ),
        )
    else:
        best = results[0]

    report_path = (
        Path(args.auto_generalize_report_json)
        if args.auto_generalize_report_json
        else output_dir / f"{stem}.auto_generalize.report.json"
    )
    report = {
        "video": str(args.video),
        "effective_duration_seconds": float(effective_duration_seconds),
        "auto_generalize_candidates": int(len(candidates)),
        "anchor_stats": anchor_stats,
        "anchor_params": anchor_params,
        "base_params": normalize_split_params(base_params),
        "best": best,
        "top": top,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"[AutoGen] Selected profile={best['profile']} "
        f"score={float(best['metrics']['score']):.3f} "
        f"rallies={int(best['metrics']['num_rallies'])} "
        f"coverage={float(best['metrics']['coverage']):.3f}"
    )
    print(f"[AutoGen] Report: {report_path}")
    return dict(best["params"]), report_path


def validate_trajectory_matches_video(video_path: Path, trajectory_json_path: Path) -> None:
    if not trajectory_json_path.exists():
        raise FileNotFoundError(f"trajectory JSON not found: {trajectory_json_path}")

    try:
        payload = json.loads(trajectory_json_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse trajectory JSON: {trajectory_json_path}") from exc

    traj_video = str(payload.get("video", "")).strip()
    if not traj_video:
        return

    traj_stem = Path(traj_video).stem.lower()
    video_stem = video_path.stem.lower()
    if traj_stem and traj_stem != video_stem:
        raise ValueError(
            "trajectory-json seems to belong to another video: "
            f"video='{video_path.name}' vs trajectory.video='{traj_video}'."
        )

def main() -> None:
    args = parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"video not found: {video_path}")

    if args.trajectory_json:
        validate_trajectory_matches_video(video_path, Path(args.trajectory_json))

    if args.gameplay_intervals_csv and (not Path(args.gameplay_intervals_csv).exists()):
        raise FileNotFoundError(f"gameplay intervals CSV not found: {args.gameplay_intervals_csv}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = video_path.stem
    match_id = str(args.match_id or stem)

    hit_csv = output_dir / f"{stem}.hit_events.csv"
    hit_json = output_dir / f"{stem}.hit_events.json"
    rallies_json = output_dir / f"{stem}.rallies.json"
    rallies_csv = output_dir / f"{stem}.rallies.csv"
    target_json = output_dir / f"{stem}.target.json"

    # Step 1: audio hit events
    cmd1 = [
        sys.executable,
        "scripts/extract_hit_events_only.py",
        "--video",
        str(video_path),
        "--output-csv",
        str(hit_csv),
        "--output-json",
        str(hit_json),
        "--checkpoint",
        str(args.checkpoint),
        "--threshold",
        str(args.threshold),
        "--event-min-gap-seconds",
        str(args.event_min_gap_seconds),
        "--patch-hop-seconds",
        str(args.patch_hop_seconds),
        "--expand-seconds",
        str(args.expand_seconds),
        "--candidate-score-mode",
        "onset",
        "--candidate-onset-weight",
        "3.0",
        "--candidate-energy-weight",
        "0.8",
        "--candidate-quantile",
        "0.997",
        "--candidate-min-quantile",
        "0.95",
        "--candidate-min-gap-seconds",
        "0.06",
        "--candidate-max-region-ms",
        "240",
        "--candidate-auto-relax",
        "--candidate-min-peaks",
        "64",
        "--candidate-highpass-hz",
        "2200",
        "--candidate-radius-seconds",
        "0.35",
    ]
    run_cmd(cmd1)

    hit_events = load_hit_events_from_csv(hit_csv)
    effective_duration = infer_effective_duration_seconds(
        gameplay_intervals_csv=args.gameplay_intervals_csv,
        video_duration_seconds=float(args.video_duration_seconds),
        hit_events=hit_events,
    )

    split_overrides: Optional[Dict[str, Any]] = None
    auto_report_path: Optional[Path] = None
    if bool(args.auto_generalize):
        try:
            split_overrides, auto_report_path = run_auto_generalize(
                args=args,
                hit_csv=hit_csv,
                output_dir=output_dir,
                stem=stem,
                hit_events=hit_events,
                effective_duration_seconds=effective_duration,
            )
        except Exception as exc:
            print(f"[AutoGen] Failed, fallback to manual split params: {exc}")
            split_overrides = None

    # Step 2: rally splitting
    cmd2, used_split_params = build_split_cmd(
        args=args,
        hit_csv=hit_csv,
        output_json=rallies_json,
        output_csv=rallies_csv,
        overrides=split_overrides,
    )
    run_cmd(cmd2)

    # Step 3: convert to target format
    cmd3 = [
        sys.executable,
        "scripts/convert_rallies_format.py",
        "--input-rallies-json",
        str(rallies_json),
        "--output-json",
        str(target_json),
        "--match-id",
        match_id,
        "--fps",
        str(args.fps),
    ]
    if args.trajectory_json:
        cmd3.extend(["--trajectory-json", str(args.trajectory_json)])
    run_cmd(cmd3)

    print("[Done] video -> target json")
    print(f"[Output] {hit_csv}")
    print(f"[Output] {rallies_json}")
    print(f"[Output] {target_json}")
    print(f"[Split Params] {json.dumps(used_split_params, ensure_ascii=False)}")
    if auto_report_path is not None:
        print(f"[Output] {auto_report_path}")


if __name__ == "__main__":
    main()


