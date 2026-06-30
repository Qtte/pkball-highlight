import argparse
import importlib.util
import json
import random
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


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


def eval_slice(gt: Sequence[Tuple[float, float]], pred: Sequence[Tuple[float, float]], iou_thr: float) -> Dict[str, Any]:
    cand = []
    for i, g in enumerate(gt):
        for j, p in enumerate(pred):
            v = interval_iou(g, p)
            if v > 0:
                cand.append((v, i, j))
    cand.sort(reverse=True, key=lambda x: x[0])

    used_g = set()
    used_p = set()
    matches = []
    for v, i, j in cand:
        if i in used_g or j in used_p:
            continue
        if v >= iou_thr:
            used_g.add(i)
            used_p.add(j)
            matches.append((i, j, v))

    tp = len(matches)
    fp = len(pred) - tp
    fn = len(gt) - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    start_mae = 0.0
    end_mae = 0.0
    dur_mae = 0.0
    if matches:
        s_err = []
        e_err = []
        d_err = []
        for i, j, _ in matches:
            gs, ge = gt[i]
            ps, pe = pred[j]
            s_err.append(abs(ps - gs))
            e_err.append(abs(pe - ge))
            d_err.append(abs((pe - ps) - (ge - gs)))
        start_mae = sum(s_err) / len(s_err)
        end_mae = sum(e_err) / len(e_err)
        dur_mae = sum(d_err) / len(d_err)

    early_end = 0
    for i, j, _ in matches:
        gs, ge = gt[i]
        ps, pe = pred[j]
        if ge - pe >= 1.0:
            early_end += 1

    over_merge = 0
    for p in pred:
        hits = [idx for idx, g in enumerate(gt) if interval_overlap(g, p) >= 0.5]
        if len(hits) >= 2:
            over_merge += 1

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "start_mae": start_mae,
        "end_mae": end_mae,
        "dur_mae": dur_mae,
        "early_end": early_end,
        "over_merge": over_merge,
    }


def default_base_params() -> Dict[str, Any]:
    return {
        "prob_threshold": 0.0,
        "max_hit_gap_seconds": 3.0,
        "min_hits_per_rally": 3,
        "min_rally_duration": 1.8,
        "internal_split_gap_seconds": 2.8,
        "internal_split_max_side_hits": 4,
        "internal_split_min_cluster_hits": 6,
    }


def tuned_baseline_from_no1md(path: Path) -> Dict[str, Any]:
    rep = json.loads(path.read_text(encoding="utf-8"))
    src = rep.get("baseline", {}).get("params", {})
    keys = [
        "prob_threshold",
        "max_hit_gap_seconds",
        "min_hits_per_rally",
        "min_rally_duration",
        "internal_split_gap_seconds",
        "internal_split_max_side_hits",
        "internal_split_min_cluster_hits",
    ]
    out = default_base_params()
    for k in keys:
        if k in src:
            out[k] = src[k]
    return out


def random_candidate(rng: random.Random, base: Dict[str, Any]) -> Dict[str, Any]:
    p = dict(base)
    p["prob_threshold"] = round(rng.uniform(0.0, 0.20), 4)
    p["max_hit_gap_seconds"] = round(rng.uniform(2.6, 3.9), 3)
    p["min_hits_per_rally"] = int(rng.choice([2, 3, 3, 4]))
    p["min_rally_duration"] = round(rng.uniform(1.1, 2.4), 3)
    p["internal_split_gap_seconds"] = round(rng.uniform(1.8, 3.5), 3)
    p["internal_split_max_side_hits"] = int(rng.choice([3, 4, 5]))
    p["internal_split_min_cluster_hits"] = int(rng.choice([4, 5, 6, 7]))
    return p


def manual_candidates(base: Dict[str, Any]) -> List[Dict[str, Any]]:
    cands = []
    a = dict(base)
    a.update({
        "prob_threshold": 0.02,
        "max_hit_gap_seconds": 3.4,
        "min_hits_per_rally": 2,
        "min_rally_duration": 1.2,
        "internal_split_gap_seconds": 3.1,
        "internal_split_max_side_hits": 5,
        "internal_split_min_cluster_hits": 4,
    })
    cands.append(a)

    b = dict(base)
    b.update({
        "prob_threshold": 0.08,
        "max_hit_gap_seconds": 2.8,
        "min_hits_per_rally": 4,
        "min_rally_duration": 2.1,
        "internal_split_gap_seconds": 2.2,
        "internal_split_max_side_hits": 3,
        "internal_split_min_cluster_hits": 6,
    })
    cands.append(b)
    return cands


def evaluate_params(sr, slice_hits: Dict[str, List[Dict[str, float]]], gt: Dict[str, List[Tuple[float, float]]], params: Dict[str, Any], iou_thr: float) -> Dict[str, Any]:
    per_slice = {}
    tp = fp = fn = 0
    over_merge = 0
    early_end = 0

    for name, events_all in slice_hits.items():
        thr = float(params["prob_threshold"])
        events = [e for e in events_all if float(e.get("p_hit", 0.0)) >= thr] if thr > 0 else list(events_all)

        if events:
            rallies, _ = sr.cluster_rallies(
                hit_events=events,
                max_gap_seconds=float(params["max_hit_gap_seconds"]),
                min_hits=int(params["min_hits_per_rally"]),
                min_duration=float(params["min_rally_duration"]),
                internal_split_gap_seconds=float(params["internal_split_gap_seconds"]),
                internal_split_max_side_hits=int(params["internal_split_max_side_hits"]),
                internal_split_min_cluster_hits=int(params["internal_split_min_cluster_hits"]),
                motion_activity=None,
                motion_bridge_enabled=False,
                motion_bridge_min_gap_seconds=0.0,
                motion_bridge_max_gap_seconds=0.0,
                motion_bridge_min_active_ratio=0.0,
                motion_bridge_max_active_ratio=1.0,
                motion_bridge_min_presence_ratio=0.0,
                motion_bridge_min_active_bins=1,
                motion_bridge_min_presence_bins=1,
                motion_bridge_max_side_hits=1,
                motion_bridge_allow_tiny_pair=False,
                motion_bridge_pause_seconds=0.0,
            )
        else:
            rallies = []

        pred = [(float(r["start_sec"]), float(r["end_sec"])) for r in rallies if float(r["end_sec"]) > float(r["start_sec"])]
        m = eval_slice(gt[name], pred, iou_thr=iou_thr)
        per_slice[name] = m

        tp += int(m["tp"])
        fp += int(m["fp"])
        fn += int(m["fn"])
        over_merge += int(m["over_merge"])
        early_end += int(m["early_end"])

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "overall": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "over_merge": over_merge,
            "early_end": early_end,
        },
        "per_slice": per_slice,
    }


def to_cli_dict(p: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "prob_threshold": p["prob_threshold"],
        "max_hit_gap_seconds": p["max_hit_gap_seconds"],
        "min_hits_per_rally": p["min_hits_per_rally"],
        "min_rally_duration": p["min_rally_duration"],
        "internal_split_gap_seconds": p["internal_split_gap_seconds"],
        "internal_split_max_side_hits": p["internal_split_max_side_hits"],
        "internal_split_min_cluster_hits": p["internal_split_min_cluster_hits"],
    }


def make_outputs(report: Dict[str, Any], out_dir: Path, profile: str, slice_hits_csv: Dict[str, Path]) -> None:
    params = report[profile]["params"]
    target_profile_dir = out_dir / profile
    target_profile_dir.mkdir(parents=True, exist_ok=True)

    for s in ["slice1", "slice2", "slice3"]:
        hit_csv = slice_hits_csv[s]
        rallies_json = target_profile_dir / f"{s}.rallies.json"
        rallies_csv = target_profile_dir / f"{s}.rallies.csv"
        target_json = target_profile_dir / f"{s}.target.json"

        cmd = [
            sys.executable,
            "scripts/split_rallies.py",
            "--hit-events-csv",
            str(hit_csv),
            "--output-json",
            str(rallies_json),
            "--output-csv",
            str(rallies_csv),
            "--gameplay-gate-mode",
            "off",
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
            "--motion-bridge-mode",
            "off",
        ]
        subprocess.run(cmd, check=True)

        cmd2 = [
            sys.executable,
            "scripts/convert_rallies_format.py",
            "--input-rallies-json",
            str(rallies_json),
            "--output-json",
            str(target_json),
            "--match-id",
            s,
            "--fps",
            "30",
        ]
        subprocess.run(cmd2, check=True)


def parse_args():
    ap = argparse.ArgumentParser(description="Tune pure-audio rally split (no trajectory/no 1.md)")
    ap.add_argument("--gt", default="rallys.txt")
    ap.add_argument("--outputs", default="trajectory2d_outputs")
    ap.add_argument("--split-script", default="scripts/split_rallies.py")
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20260326)
    ap.add_argument("--iou-threshold", type=float, default=0.2)
    ap.add_argument("--save-dir", default="trajectory2d_outputs/tuning_audio_only_no1md")
    ap.add_argument("--ref-no1md-report", default="trajectory2d_outputs/tuning_no1md/tuning_report.json")
    return ap.parse_args()


def main():
    args = parse_args()
    gt = parse_gt_tolerant(Path(args.gt))
    for s in ["slice1", "slice2", "slice3"]:
        if s not in gt:
            raise RuntimeError(f"GT missing {s}")

    sr = load_split_module(Path(args.split_script))

    slice_hits = {}
    slice_hits_csv = {}
    for s in ["slice1", "slice2", "slice3"]:
        p = Path(args.outputs) / f"{s}.hit_events.csv"
        if not p.exists():
            raise FileNotFoundError(p)
        slice_hits[s] = sr.load_hit_events_from_csv(p, prob_threshold=0.0)
        slice_hits_csv[s] = p

    base_default = default_base_params()
    base_from_no1md = tuned_baseline_from_no1md(Path(args.ref_no1md_report))

    rng = random.Random(args.seed)
    results: List[Dict[str, Any]] = []

    m1 = evaluate_params(sr, slice_hits, gt, base_default, iou_thr=float(args.iou_threshold))
    results.append({"name": "baseline_audio_default", "params": dict(base_default), "metrics": m1})

    m2 = evaluate_params(sr, slice_hits, gt, base_from_no1md, iou_thr=float(args.iou_threshold))
    results.append({"name": "baseline_from_no1md", "params": dict(base_from_no1md), "metrics": m2})

    for idx, c in enumerate(manual_candidates(base_from_no1md), start=1):
        mm = evaluate_params(sr, slice_hits, gt, c, iou_thr=float(args.iou_threshold))
        results.append({"name": f"manual_{idx}", "params": c, "metrics": mm})

    for i in range(int(args.trials)):
        c = random_candidate(rng, base_from_no1md)
        mm = evaluate_params(sr, slice_hits, gt, c, iou_thr=float(args.iou_threshold))
        results.append({"name": f"rand_{i+1}", "params": c, "metrics": mm})

    best_recall = sorted(
        results,
        key=lambda x: (
            x["metrics"]["overall"]["recall"],
            x["metrics"]["overall"]["f1"],
            x["metrics"]["overall"]["precision"],
        ),
        reverse=True,
    )[0]

    recall_floor = 0.60
    pool = [r for r in results if r["metrics"]["overall"]["recall"] >= recall_floor]
    if not pool:
        pool = list(results)
    best_precision = sorted(
        pool,
        key=lambda x: (
            x["metrics"]["overall"]["precision"],
            x["metrics"]["overall"]["f1"],
            x["metrics"]["overall"]["recall"],
        ),
        reverse=True,
    )[0]

    baseline_pick = next(r for r in results if r["name"] == "baseline_from_no1md")

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    strict_gt = out_dir / "rallys.strict.json"
    strict_gt.write_text(
        json.dumps({k: [[a, b] for a, b in v] for k, v in gt.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report = {
        "note": "Pure audio only (no trajectory-json, motion bridge off, no tail extension)",
        "baseline": {
            "name": baseline_pick["name"],
            "metrics": baseline_pick["metrics"],
            "params": to_cli_dict(baseline_pick["params"]),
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
        "search_count": len(results),
        "seed": int(args.seed),
        "iou_threshold": float(args.iou_threshold),
    }

    report_path = out_dir / "tuning_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_lines = []
    summary_lines.append("Pure audio tuning summary\n")
    for key in ["baseline", "high_recall", "high_precision"]:
        node = report[key]
        o = node["metrics"]["overall"]
        summary_lines.append(
            f"[{key}] {node['name']} P={o['precision']:.3f} R={o['recall']:.3f} F1={o['f1']:.3f} "
            f"TP={o['tp']} FP={o['fp']} FN={o['fn']} over_merge={o['over_merge']} early_end={o['early_end']}\n"
        )
        for s in ["slice1", "slice2", "slice3"]:
            sm = node["metrics"]["per_slice"][s]
            summary_lines.append(
                f"  - {s}: P={sm['precision']:.3f} R={sm['recall']:.3f} F1={sm['f1']:.3f} "
                f"TP={sm['tp']} FP={sm['fp']} FN={sm['fn']}\n"
            )
        summary_lines.append("\n")
    (out_dir / "summary.txt").write_text("".join(summary_lines), encoding="utf-8")

    # Generate target outputs for visual checking
    report_for_output = {
        "baseline": {"params": report["baseline"]["params"]},
        "high_recall": {"params": report["high_recall"]["params"]},
        "high_precision": {"params": report["high_precision"]["params"]},
    }
    make_outputs(report_for_output, out_dir, "baseline", slice_hits_csv)
    make_outputs(report_for_output, out_dir, "high_recall", slice_hits_csv)
    make_outputs(report_for_output, out_dir, "high_precision", slice_hits_csv)

    print(f"[GT] {strict_gt}")
    print(f"[Report] {report_path}")
    print(f"[Summary] {out_dir / 'summary.txt'}")
    print("[Baseline]", report["baseline"]["metrics"]["overall"])
    print("[HighRecall]", report["high_recall"]["metrics"]["overall"])
    print("[HighPrecision]", report["high_precision"]["metrics"]["overall"])


if __name__ == "__main__":
    main()
