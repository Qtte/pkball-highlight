import argparse
import importlib.util
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def load_split_module(path: Path):
    spec = importlib.util.spec_from_file_location("split_rallies_module", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def extract_bracket_block(text: str, start_idx: int) -> str:
    i = text.find("[", start_idx)
    if i < 0:
        return ""
    depth = 0
    for j in range(i, len(text)):
        ch = text[j]
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return text[i : j + 1]
    return ""


def parse_gt_tolerant(path: Path) -> Dict[str, List[Tuple[float, float]]]:
    text = path.read_text(encoding="utf-8")
    key_pattern = re.compile(r'"([^\"]+)"\s*:')
    pair_pattern = re.compile(r"\[\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*\]")

    gt: Dict[str, List[Tuple[float, float]]] = {}
    for m in key_pattern.finditer(text):
        name = m.group(1).strip()
        if not name.lower().startswith("slice"):
            continue
        block = extract_bracket_block(text, m.end())
        if not block:
            continue
        pairs: List[Tuple[float, float]] = []
        for a, b in pair_pattern.findall(block):
            s = float(a)
            e = float(b)
            if e > s:
                pairs.append((s, e))
        if pairs:
            gt[name] = pairs
    return gt


def interval_iou(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    s1, e1 = a
    s2, e2 = b
    inter = max(0.0, min(e1, e2) - max(s1, s2))
    if inter <= 0:
        return 0.0
    union = (e1 - s1) + (e2 - s2) - inter
    if union <= 0:
        return 0.0
    return inter / union


def interval_overlap(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    s1, e1 = a
    s2, e2 = b
    return max(0.0, min(e1, e2) - max(s1, s2))


def match_intervals(
    gt: Sequence[Tuple[float, float]],
    pred: Sequence[Tuple[float, float]],
    iou_threshold: float,
) -> Tuple[List[Tuple[int, int, float]], List[int], List[int]]:
    cand: List[Tuple[float, int, int]] = []
    for i, g in enumerate(gt):
        for j, p in enumerate(pred):
            v = interval_iou(g, p)
            if v > 0:
                cand.append((v, i, j))
    cand.sort(reverse=True, key=lambda x: x[0])

    used_g = set()
    used_p = set()
    matches: List[Tuple[int, int, float]] = []
    for v, i, j in cand:
        if i in used_g or j in used_p:
            continue
        if v >= iou_threshold:
            used_g.add(i)
            used_p.add(j)
            matches.append((i, j, v))

    missed_g = [i for i in range(len(gt)) if i not in used_g]
    extra_p = [j for j in range(len(pred)) if j not in used_p]
    return matches, missed_g, extra_p


def evaluate_slice(
    gt: Sequence[Tuple[float, float]],
    pred: Sequence[Tuple[float, float]],
    iou_threshold: float,
) -> Dict[str, Any]:
    matches, missed_g, extra_p = match_intervals(gt, pred, iou_threshold=iou_threshold)

    tp = len(matches)
    fp = len(extra_p)
    fn = len(missed_g)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    start_err = []
    end_err = []
    dur_err = []
    early_end = 0
    for i, j, _ in matches:
        gs, ge = gt[i]
        ps, pe = pred[j]
        start_err.append(abs(ps - gs))
        end_err.append(abs(pe - ge))
        dur_err.append(abs((pe - ps) - (ge - gs)))
        if ge - pe >= 1.0:
            early_end += 1

    over_merge = 0
    for p in pred:
        overlap_ids = [idx for idx, g in enumerate(gt) if interval_overlap(g, p) >= 0.5]
        if len(overlap_ids) >= 2:
            over_merge += 1

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "start_mae": (sum(start_err) / len(start_err)) if start_err else 0.0,
        "end_mae": (sum(end_err) / len(end_err)) if end_err else 0.0,
        "dur_mae": (sum(dur_err) / len(dur_err)) if dur_err else 0.0,
        "early_end": early_end,
        "over_merge": over_merge,
    }


def pick_trajectory_path(base_dir: Path, slice_name: str) -> Optional[Path]:
    candidates = [
        base_dir / f"{slice_name}.trajectory2d.court.json",
        base_dir / f"{slice_name}.cleanid.trajectory2d.court.json",
        base_dir / f"{slice_name}.trajectory2d.json",
        base_dir / f"{slice_name}.cleanid.trajectory2d.json",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def default_params() -> Dict[str, Any]:
    return {
        "prob_threshold": 0.0,
        "max_hit_gap_seconds": 3.0,
        "min_hits_per_rally": 3,
        "min_rally_duration": 1.8,
        "internal_split_gap_seconds": 2.8,
        "internal_split_max_side_hits": 4,
        "internal_split_min_cluster_hits": 6,
        "motion_bridge_mode": "auto",
        "motion_bridge_min_gap_seconds": 3.2,
        "motion_bridge_max_gap_seconds": 6.8,
        "motion_bridge_min_active_ratio": 0.35,
        "motion_bridge_max_active_ratio": 0.685,
        "motion_bridge_min_presence_ratio": 0.65,
        "motion_bridge_min_active_bins": 6,
        "motion_bridge_min_presence_bins": 6,
        "motion_bridge_max_side_hits": 4,
        "motion_bridge_allow_tiny_pair": False,
        "motion_bridge_pause_seconds": 1.0,
        "tail_max_extend_seconds": 3.6,
        "tail_small_rally_max_extend_seconds": 1.2,
        "tail_small_rally_max_hits": 4,
        "tail_inactive_stop_seconds": 1.2,
        "tail_next_hit_guard_seconds": 0.06,
        "tail_min_extend_seconds": 0.12,
        "tail_min_active_bins": 2,
        "tail_min_active_ratio": 0.25,
        "tail_pre_window_seconds": 1.2,
        "tail_dynamic_speed_ratio": 0.85,
        "tail_oof_grace_seconds": 1.4,
        "tail_oof_presence_ratio": 0.45,
        "tail_dual_slow_stop_seconds": 1.5,
        "tail_bin_seconds": 0.08,
        "tail_speed_threshold": -1.0,
        "dual_slow_speed_threshold": -1.0,
        "dual_slow_min_tracks": 2,
        "camera_cut_speed_threshold": -1.0,
        "camera_cut_guard_seconds": 2.0,
    }


def random_candidate(rng: random.Random, base: Dict[str, Any]) -> Dict[str, Any]:
    p = dict(base)
    p["prob_threshold"] = round(rng.uniform(0.0, 0.22), 4)
    p["max_hit_gap_seconds"] = round(rng.uniform(2.7, 3.6), 3)
    p["min_hits_per_rally"] = int(rng.choice([2, 3, 3, 4]))
    p["min_rally_duration"] = round(rng.uniform(1.2, 2.3), 3)

    p["internal_split_gap_seconds"] = round(rng.uniform(2.0, 3.4), 3)
    p["internal_split_max_side_hits"] = int(rng.choice([3, 4, 4, 5]))
    p["internal_split_min_cluster_hits"] = int(rng.choice([4, 5, 6, 7]))

    min_gap = p["max_hit_gap_seconds"] + rng.uniform(0.2, 0.9)
    max_gap = max(min_gap + 0.8, rng.uniform(5.8, 8.2))
    p["motion_bridge_min_gap_seconds"] = round(min_gap, 3)
    p["motion_bridge_max_gap_seconds"] = round(max_gap, 3)
    min_active = rng.uniform(0.26, 0.45)
    max_active = max(min_active + 0.06, rng.uniform(0.62, 0.82))
    p["motion_bridge_min_active_ratio"] = round(min_active, 3)
    p["motion_bridge_max_active_ratio"] = round(min(0.9, max_active), 3)
    p["motion_bridge_min_presence_ratio"] = round(rng.uniform(0.50, 0.75), 3)
    p["motion_bridge_min_active_bins"] = int(rng.choice([4, 5, 6, 7, 8]))
    p["motion_bridge_min_presence_bins"] = int(rng.choice([4, 5, 6, 7, 8]))
    p["motion_bridge_max_side_hits"] = int(rng.choice([3, 4, 5]))
    p["motion_bridge_allow_tiny_pair"] = bool(rng.random() < 0.15)
    p["motion_bridge_pause_seconds"] = round(rng.uniform(0.6, 1.5), 3)

    p["tail_max_extend_seconds"] = round(rng.uniform(3.0, 5.0), 3)
    p["tail_small_rally_max_extend_seconds"] = round(rng.uniform(0.8, 1.8), 3)
    p["tail_small_rally_max_hits"] = int(rng.choice([3, 4, 5]))
    p["tail_inactive_stop_seconds"] = round(rng.uniform(0.8, 1.6), 3)
    p["tail_next_hit_guard_seconds"] = round(rng.uniform(0.04, 0.12), 3)
    p["tail_min_extend_seconds"] = round(rng.uniform(0.08, 0.22), 3)
    p["tail_min_active_bins"] = int(rng.choice([1, 2, 2, 3]))
    p["tail_min_active_ratio"] = round(rng.uniform(0.14, 0.35), 3)
    p["tail_pre_window_seconds"] = round(rng.uniform(1.0, 1.9), 3)
    p["tail_dynamic_speed_ratio"] = round(rng.uniform(0.72, 0.95), 3)
    p["tail_oof_grace_seconds"] = round(rng.uniform(1.0, 2.4), 3)
    p["tail_oof_presence_ratio"] = round(rng.uniform(0.24, 0.60), 3)
    p["tail_dual_slow_stop_seconds"] = round(rng.uniform(1.0, 2.2), 3)

    p["tail_small_rally_max_extend_seconds"] = min(
        p["tail_small_rally_max_extend_seconds"], p["tail_max_extend_seconds"]
    )
    return p


def manual_candidates(base: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    # Relax tail + recall bias
    a = dict(base)
    a.update(
        {
            "min_hits_per_rally": 2,
            "min_rally_duration": 1.2,
            "tail_max_extend_seconds": 4.8,
            "tail_inactive_stop_seconds": 1.5,
            "tail_min_active_bins": 1,
            "tail_min_active_ratio": 0.16,
            "tail_oof_grace_seconds": 2.1,
            "tail_oof_presence_ratio": 0.58,
            "motion_bridge_min_active_ratio": 0.28,
            "motion_bridge_max_active_ratio": 0.78,
            "motion_bridge_min_presence_ratio": 0.55,
        }
    )
    out.append(a)

    # Precision bias
    b = dict(base)
    b.update(
        {
            "prob_threshold": 0.10,
            "max_hit_gap_seconds": 2.8,
            "min_hits_per_rally": 4,
            "min_rally_duration": 2.1,
            "internal_split_gap_seconds": 2.3,
            "internal_split_max_side_hits": 3,
            "internal_split_min_cluster_hits": 6,
            "motion_bridge_min_active_ratio": 0.40,
            "motion_bridge_max_active_ratio": 0.66,
            "motion_bridge_min_presence_ratio": 0.68,
            "tail_max_extend_seconds": 3.2,
            "tail_min_active_ratio": 0.30,
            "tail_oof_grace_seconds": 1.1,
            "tail_oof_presence_ratio": 0.36,
        }
    )
    out.append(b)

    # Merge-suppression bias
    c = dict(base)
    c.update(
        {
            "internal_split_gap_seconds": 2.1,
            "internal_split_max_side_hits": 3,
            "motion_bridge_max_side_hits": 3,
            "motion_bridge_pause_seconds": 1.2,
            "motion_bridge_min_presence_ratio": 0.70,
            "tail_dual_slow_stop_seconds": 1.2,
        }
    )
    out.append(c)

    return out


def evaluate_params(
    sr,
    slice_data: Dict[str, Dict[str, Any]],
    gt: Dict[str, List[Tuple[float, float]]],
    params: Dict[str, Any],
    iou_threshold: float,
) -> Dict[str, Any]:
    per_slice: Dict[str, Dict[str, Any]] = {}
    sum_tp = 0
    sum_fp = 0
    sum_fn = 0
    sum_over_merge = 0
    sum_early_end = 0

    for name, data in slice_data.items():
        events_all = data["hit_events_all"]
        thr = float(params["prob_threshold"])
        if thr > 0:
            events = [e for e in events_all if float(e.get("p_hit", 0.0)) >= thr]
        else:
            events = list(events_all)

        motion_activity = data.get("motion_activity")
        mode = str(params["motion_bridge_mode"]).lower()
        if mode == "off":
            bridge_enabled = False
        else:
            bridge_enabled = motion_activity is not None

        min_bridge_gap = float(params["motion_bridge_min_gap_seconds"])
        if min_bridge_gap < 0:
            min_bridge_gap = float(params["max_hit_gap_seconds"]) + 0.6

        if events:
            rallies, _ = sr.cluster_rallies(
                hit_events=events,
                max_gap_seconds=float(params["max_hit_gap_seconds"]),
                min_hits=int(params["min_hits_per_rally"]),
                min_duration=float(params["min_rally_duration"]),
                internal_split_gap_seconds=float(params["internal_split_gap_seconds"]),
                internal_split_max_side_hits=int(params["internal_split_max_side_hits"]),
                internal_split_min_cluster_hits=int(params["internal_split_min_cluster_hits"]),
                motion_activity=motion_activity,
                motion_bridge_enabled=bool(bridge_enabled),
                motion_bridge_min_gap_seconds=float(min_bridge_gap),
                motion_bridge_max_gap_seconds=float(params["motion_bridge_max_gap_seconds"]),
                motion_bridge_min_active_ratio=float(params["motion_bridge_min_active_ratio"]),
                motion_bridge_max_active_ratio=float(params["motion_bridge_max_active_ratio"]),
                motion_bridge_min_presence_ratio=float(params["motion_bridge_min_presence_ratio"]),
                motion_bridge_min_active_bins=int(params["motion_bridge_min_active_bins"]),
                motion_bridge_min_presence_bins=int(params["motion_bridge_min_presence_bins"]),
                motion_bridge_max_side_hits=int(params["motion_bridge_max_side_hits"]),
                motion_bridge_allow_tiny_pair=bool(params["motion_bridge_allow_tiny_pair"]),
                motion_bridge_pause_seconds=float(params["motion_bridge_pause_seconds"]),
            )
        else:
            rallies = []

        if motion_activity is not None and rallies:
            rallies, _ = sr.extend_rallies_with_motion_tail(
                rallies=rallies,
                hit_events_all=events_all,
                motion_activity=motion_activity,
                max_extend_seconds=float(params["tail_max_extend_seconds"]),
                small_rally_max_extend_seconds=float(params["tail_small_rally_max_extend_seconds"]),
                small_rally_max_hits=int(params["tail_small_rally_max_hits"]),
                inactive_stop_seconds=float(params["tail_inactive_stop_seconds"]),
                next_hit_guard_seconds=float(params["tail_next_hit_guard_seconds"]),
                min_extend_seconds=float(params["tail_min_extend_seconds"]),
                min_active_bins=int(params["tail_min_active_bins"]),
                min_active_ratio=float(params["tail_min_active_ratio"]),
                pre_window_seconds=float(params["tail_pre_window_seconds"]),
                dynamic_speed_ratio=float(params["tail_dynamic_speed_ratio"]),
                oof_grace_seconds=float(params["tail_oof_grace_seconds"]),
                oof_presence_ratio=float(params["tail_oof_presence_ratio"]),
                tail_dual_slow_stop_seconds=float(params["tail_dual_slow_stop_seconds"]),
            )

        pred = [(float(r["start_sec"]), float(r["end_sec"])) for r in rallies if float(r["end_sec"]) > float(r["start_sec"])]
        metric = evaluate_slice(gt[name], pred, iou_threshold=iou_threshold)
        per_slice[name] = metric

        sum_tp += int(metric["tp"])
        sum_fp += int(metric["fp"])
        sum_fn += int(metric["fn"])
        sum_over_merge += int(metric["over_merge"])
        sum_early_end += int(metric["early_end"])

    precision = sum_tp / (sum_tp + sum_fp) if (sum_tp + sum_fp) > 0 else 0.0
    recall = sum_tp / (sum_tp + sum_fn) if (sum_tp + sum_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "overall": {
            "tp": sum_tp,
            "fp": sum_fp,
            "fn": sum_fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "over_merge": sum_over_merge,
            "early_end": sum_early_end,
        },
        "per_slice": per_slice,
    }


def pick_best_profiles(results: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    by_recall = sorted(
        results,
        key=lambda x: (
            x["metrics"]["overall"]["recall"],
            x["metrics"]["overall"]["f1"],
            x["metrics"]["overall"]["precision"],
            -x["metrics"]["overall"]["over_merge"],
            -x["metrics"]["overall"]["early_end"],
        ),
        reverse=True,
    )
    best_recall = by_recall[0]

    recall_floor = 0.60
    filtered = [r for r in results if r["metrics"]["overall"]["recall"] >= recall_floor]
    source = filtered if filtered else results
    by_precision = sorted(
        source,
        key=lambda x: (
            x["metrics"]["overall"]["precision"],
            x["metrics"]["overall"]["f1"],
            x["metrics"]["overall"]["recall"],
            -x["metrics"]["overall"]["over_merge"],
            -x["metrics"]["overall"]["early_end"],
        ),
        reverse=True,
    )
    best_precision = by_precision[0]
    return best_recall, best_precision


def to_cli_dict(p: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "prob_threshold": p["prob_threshold"],
        "max_hit_gap_seconds": p["max_hit_gap_seconds"],
        "min_hits_per_rally": p["min_hits_per_rally"],
        "min_rally_duration": p["min_rally_duration"],
        "internal_split_gap_seconds": p["internal_split_gap_seconds"],
        "internal_split_max_side_hits": p["internal_split_max_side_hits"],
        "internal_split_min_cluster_hits": p["internal_split_min_cluster_hits"],
        "motion_bridge_mode": p["motion_bridge_mode"],
        "motion_bridge_min_gap_seconds": p["motion_bridge_min_gap_seconds"],
        "motion_bridge_max_gap_seconds": p["motion_bridge_max_gap_seconds"],
        "motion_bridge_min_active_ratio": p["motion_bridge_min_active_ratio"],
        "motion_bridge_max_active_ratio": p["motion_bridge_max_active_ratio"],
        "motion_bridge_min_presence_ratio": p["motion_bridge_min_presence_ratio"],
        "motion_bridge_min_active_bins": p["motion_bridge_min_active_bins"],
        "motion_bridge_min_presence_bins": p["motion_bridge_min_presence_bins"],
        "motion_bridge_max_side_hits": p["motion_bridge_max_side_hits"],
        "motion_bridge_allow_tiny_pair": p["motion_bridge_allow_tiny_pair"],
        "motion_bridge_pause_seconds": p["motion_bridge_pause_seconds"],
        "tail_max_extend_seconds": p["tail_max_extend_seconds"],
        "tail_small_rally_max_extend_seconds": p["tail_small_rally_max_extend_seconds"],
        "tail_small_rally_max_hits": p["tail_small_rally_max_hits"],
        "tail_inactive_stop_seconds": p["tail_inactive_stop_seconds"],
        "tail_next_hit_guard_seconds": p["tail_next_hit_guard_seconds"],
        "tail_min_extend_seconds": p["tail_min_extend_seconds"],
        "tail_min_active_bins": p["tail_min_active_bins"],
        "tail_min_active_ratio": p["tail_min_active_ratio"],
        "tail_pre_window_seconds": p["tail_pre_window_seconds"],
        "tail_dynamic_speed_ratio": p["tail_dynamic_speed_ratio"],
        "tail_oof_grace_seconds": p["tail_oof_grace_seconds"],
        "tail_oof_presence_ratio": p["tail_oof_presence_ratio"],
        "tail_dual_slow_stop_seconds": p["tail_dual_slow_stop_seconds"],
        "camera_cut_guard_seconds": p["camera_cut_guard_seconds"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune split_rallies params using rallys.txt GT.")
    parser.add_argument("--gt", default="rallys.txt")
    parser.add_argument("--outputs", default="trajectory2d_outputs")
    parser.add_argument("--split-script", default="scripts/split_rallies.py")
    parser.add_argument("--trials", type=int, default=240)
    parser.add_argument("--seed", type=int, default=20260325)
    parser.add_argument("--iou-threshold", type=float, default=0.2)
    parser.add_argument("--save-dir", default="trajectory2d_outputs/tuning")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(".")
    gt_path = Path(args.gt)
    out_dir = Path(args.outputs)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    gt = parse_gt_tolerant(gt_path)
    if not gt:
        raise RuntimeError("Failed to parse any GT intervals from rallys.txt")

    strict_gt_path = save_dir / "rallys.strict.json"
    strict_gt_path.write_text(
        json.dumps({k: [[s, e] for s, e in v] for k, v in gt.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    sr = load_split_module(Path(args.split_script))
    base = default_params()

    slice_data: Dict[str, Dict[str, Any]] = {}
    for name in sorted(gt.keys()):
        hit_csv = out_dir / f"{name}.hit_events.csv"
        if not hit_csv.exists():
            raise FileNotFoundError(f"Missing hit events CSV for {name}: {hit_csv}")

        traj_path = pick_trajectory_path(out_dir, name)
        motion_activity = None
        if traj_path is not None:
            motion_activity = sr.load_motion_activity_from_trajectory(
                trajectory_json_path=traj_path,
                bin_seconds=float(base["tail_bin_seconds"]),
                speed_threshold=float(base["tail_speed_threshold"]),
                dual_slow_speed_threshold=float(base["dual_slow_speed_threshold"]),
                dual_slow_min_tracks=int(base["dual_slow_min_tracks"]),
                camera_cut_speed_threshold=float(base["camera_cut_speed_threshold"]),
                camera_cut_guard_seconds=float(base["camera_cut_guard_seconds"]),
            )

        hit_events_all = sr.load_hit_events_from_csv(hit_csv, prob_threshold=0.0)
        slice_data[name] = {
            "hit_csv": str(hit_csv),
            "trajectory_json": str(traj_path) if traj_path is not None else None,
            "hit_events_all": hit_events_all,
            "motion_activity": motion_activity,
        }

    rng = random.Random(args.seed)
    results: List[Dict[str, Any]] = []

    # Baseline
    baseline_metrics = evaluate_params(sr, slice_data, gt, base, iou_threshold=float(args.iou_threshold))
    results.append({"name": "baseline", "params": dict(base), "metrics": baseline_metrics})

    # Manual seeds
    for idx, cand in enumerate(manual_candidates(base), start=1):
        metrics = evaluate_params(sr, slice_data, gt, cand, iou_threshold=float(args.iou_threshold))
        results.append({"name": f"manual_{idx}", "params": cand, "metrics": metrics})

    # Random search
    for i in range(int(args.trials)):
        cand = random_candidate(rng, base)
        metrics = evaluate_params(sr, slice_data, gt, cand, iou_threshold=float(args.iou_threshold))
        results.append({"name": f"rand_{i+1}", "params": cand, "metrics": metrics})

    best_recall, best_precision = pick_best_profiles(results)

    top_f1 = sorted(
        results,
        key=lambda x: (
            x["metrics"]["overall"]["f1"],
            x["metrics"]["overall"]["recall"],
            x["metrics"]["overall"]["precision"],
        ),
        reverse=True,
    )[:20]

    report = {
        "baseline": {
            "name": results[0]["name"],
            "metrics": results[0]["metrics"],
            "params": to_cli_dict(results[0]["params"]),
        },
        "high_recall": {
            "name": best_recall["name"],
            "metrics": best_recall["metrics"],
            "params": to_cli_dict(best_recall["params"]),
        },
        "high_precision": {
            "name": best_precision["name"],
            "metrics": best_precision["metrics"],
            "params": to_cli_dict(best_precision["params"]),
        },
        "top20_by_f1": [
            {
                "name": r["name"],
                "overall": r["metrics"]["overall"],
                "params": to_cli_dict(r["params"]),
            }
            for r in top_f1
        ],
        "slice_inputs": {
            k: {"hit_csv": v["hit_csv"], "trajectory_json": v["trajectory_json"]}
            for k, v in slice_data.items()
        },
        "search_count": len(results),
        "seed": int(args.seed),
        "iou_threshold": float(args.iou_threshold),
        "strict_gt_json": str(strict_gt_path),
    }

    report_json = save_dir / "tuning_report.json"
    report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines: List[str] = []
    lines.append("Tuning summary\n")
    lines.append(f"GT strict json: {strict_gt_path}\n")
    lines.append(f"Search count: {len(results)}\n")
    lines.append(f"IOU threshold: {args.iou_threshold}\n\n")

    for key in ["baseline", "high_recall", "high_precision"]:
        node = report[key]
        o = node["metrics"]["overall"]
        lines.append(
            f"[{key}] {node['name']} "
            f"P={o['precision']:.3f} R={o['recall']:.3f} F1={o['f1']:.3f} "
            f"TP={o['tp']} FP={o['fp']} FN={o['fn']} over_merge={o['over_merge']} early_end={o['early_end']}\n"
        )
        for sname, sm in node["metrics"]["per_slice"].items():
            lines.append(
                f"  - {sname}: P={sm['precision']:.3f} R={sm['recall']:.3f} F1={sm['f1']:.3f} "
                f"TP={sm['tp']} FP={sm['fp']} FN={sm['fn']} startMAE={sm['start_mae']:.2f}s endMAE={sm['end_mae']:.2f}s\n"
            )
        lines.append("\n")

    summary_txt = save_dir / "summary.txt"
    summary_txt.write_text("".join(lines), encoding="utf-8")

    print(f"[GT] {strict_gt_path}")
    print(f"[Report] {report_json}")
    print(f"[Summary] {summary_txt}")
    print("[BestRecall]", report["high_recall"]["name"], report["high_recall"]["metrics"]["overall"])
    print("[BestPrecision]", report["high_precision"]["name"], report["high_precision"]["metrics"]["overall"])


if __name__ == "__main__":
    main()
