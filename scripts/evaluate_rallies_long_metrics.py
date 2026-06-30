import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate rally segmentation with long-rally focused metrics. "
            "GT is loaded from rallys.txt-like file."
        )
    )
    parser.add_argument("--gt", default="rallys.txt", help="Ground-truth intervals file.")
    parser.add_argument(
        "--pred",
        action="append",
        default=[],
        help=(
            "Prediction input, repeatable. Format: slice_name=path/to/file.json "
            "or just path (slice name inferred from file stem prefix)."
        ),
    )
    parser.add_argument("--slices", default="slice2,slice3", help="Comma-separated slice names to evaluate.")
    parser.add_argument("--long-threshold-seconds", type=float, default=8.0)
    parser.add_argument("--long-coverage-threshold", type=float, default=0.80)
    parser.add_argument("--early-end-seconds", type=float, default=1.0)
    parser.add_argument("--output-json", default=None, help="Optional output report JSON.")
    return parser.parse_args()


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
    try:
        payload = json.loads(text)
        out: Dict[str, List[Tuple[float, float]]] = {}
        if isinstance(payload, dict):
            for k, v in payload.items():
                if not str(k).lower().startswith("slice") or not isinstance(v, list):
                    continue
                arr: List[Tuple[float, float]] = []
                for it in v:
                    if not isinstance(it, (list, tuple)) or len(it) < 2:
                        continue
                    s = float(it[0])
                    e = float(it[1])
                    if e > s:
                        arr.append((s, e))
                if arr:
                    out[str(k)] = sorted(arr)
        if out:
            return out
    except Exception:
        pass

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
            gt[name] = sorted(pairs)
    return gt


def _collect_intervals_from_json(payload) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []

    def _pick_start_end(d: dict) -> Optional[Tuple[float, float]]:
        for sk, ek in [
            ("start_sec", "end_sec"),
            ("start_time", "end_time"),
            ("clip_start_sec", "clip_end_sec"),
        ]:
            s = d.get(sk)
            e = d.get(ek)
            if s is None or e is None:
                continue
            s_f = float(s)
            e_f = float(e)
            if e_f > s_f:
                return s_f, e_f
        return None

    if isinstance(payload, dict):
        rallies = payload.get("rallies")
        if isinstance(rallies, list):
            for r in rallies:
                if not isinstance(r, dict):
                    continue
                se = _pick_start_end(r)
                if se is not None:
                    out.append(se)
        if not out:
            pairs = payload.get("rally")
            if isinstance(pairs, list):
                for p in pairs:
                    if not isinstance(p, (list, tuple)) or len(p) < 2:
                        continue
                    s = float(p[0])
                    e = float(p[1])
                    if e > s:
                        out.append((s, e))
    elif isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                se = _pick_start_end(item)
                if se is not None:
                    out.append(se)
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                s = float(item[0])
                e = float(item[1])
                if e > s:
                    out.append((s, e))
    return sorted(out)


def load_pred_intervals(path: Path) -> List[Tuple[float, float]]:
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".csv":
        rows: List[Tuple[float, float]] = []
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                s = row.get("start_sec")
                e = row.get("end_sec")
                if s is None or e is None:
                    continue
                s_f = float(s)
                e_f = float(e)
                if e_f > s_f:
                    rows.append((s_f, e_f))
        return sorted(rows)
    payload = json.loads(path.read_text(encoding="utf-8"))
    return _collect_intervals_from_json(payload)

def overlap(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def coverage_of_gt(gt_i: Tuple[float, float], preds: Sequence[Tuple[float, float]]) -> float:
    s, e = gt_i
    dur = max(1e-6, e - s)
    clips: List[Tuple[float, float]] = []
    for p in preds:
        o = overlap(gt_i, p)
        if o <= 0:
            continue
        clips.append((max(s, p[0]), min(e, p[1])))
    if not clips:
        return 0.0
    clips.sort()
    merged: List[Tuple[float, float]] = []
    cur_s, cur_e = clips[0]
    for cs, ce in clips[1:]:
        if cs <= cur_e:
            cur_e = max(cur_e, ce)
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = cs, ce
    merged.append((cur_s, cur_e))
    cov = sum(max(0.0, b - a) for a, b in merged)
    return float(min(1.0, max(0.0, cov / dur)))


def best_match(gt_i: Tuple[float, float], preds: Sequence[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
    best = None
    best_o = 0.0
    for p in preds:
        o = overlap(gt_i, p)
        if o > best_o:
            best_o = o
            best = p
    return best


def eval_slice(
    gt: Sequence[Tuple[float, float]],
    pred: Sequence[Tuple[float, float]],
    long_threshold: float,
    long_cov_thr: float,
    early_end_sec: float,
) -> Dict[str, float]:
    if len(gt) == 0:
        return {
            "gt_count": 0,
            "pred_count": int(len(pred)),
            "duration_weighted_recall": 0.0,
            "long_rally_recall": 0.0,
            "long_missed_duration_ratio": 0.0,
            "coverage_mean": 0.0,
            "coverage_p50": 0.0,
            "coverage_p75": 0.0,
            "coverage_ge_0.8_ratio": 0.0,
            "early_end_rate": 0.0,
        }

    durs = np.asarray([max(1e-6, g[1] - g[0]) for g in gt], dtype=np.float64)
    cov = np.asarray([coverage_of_gt(g, pred) for g in gt], dtype=np.float64)
    long_mask = durs >= float(long_threshold)

    weighted = float(np.sum(cov * durs) / np.sum(durs))
    cov_ge_08 = float(np.mean(cov >= 0.8))

    if np.any(long_mask):
        long_cov = cov[long_mask]
        long_recall = float(np.mean(long_cov >= float(long_cov_thr)))
        long_miss_ratio = float(np.sum((1.0 - long_cov) * durs[long_mask]) / np.sum(durs[long_mask]))
    else:
        long_recall = 0.0
        long_miss_ratio = 0.0

    early_end_hits = 0
    matched = 0
    for g in gt:
        bm = best_match(g, pred)
        if bm is None:
            continue
        if overlap(g, bm) <= 0:
            continue
        matched += 1
        if float(g[1]) - float(bm[1]) >= float(early_end_sec):
            early_end_hits += 1
    early_rate = float(early_end_hits / matched) if matched > 0 else 0.0

    return {
        "gt_count": int(len(gt)),
        "pred_count": int(len(pred)),
        "duration_weighted_recall": round(weighted, 6),
        "long_rally_recall": round(long_recall, 6),
        "long_missed_duration_ratio": round(long_miss_ratio, 6),
        "coverage_mean": round(float(np.mean(cov)), 6),
        "coverage_p50": round(float(np.quantile(cov, 0.50)), 6),
        "coverage_p75": round(float(np.quantile(cov, 0.75)), 6),
        "coverage_ge_0.8_ratio": round(cov_ge_08, 6),
        "early_end_rate": round(early_rate, 6),
    }


def infer_slice_name(path: Path) -> Optional[str]:
    stem = path.stem.lower()
    m = re.search(r"(slice[0-9]+)", stem)
    if m:
        return m.group(1)
    return None


def parse_pred_map(pred_args: Sequence[str]) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    for raw in pred_args:
        item = str(raw).strip()
        if not item:
            continue
        if "=" in item:
            k, v = item.split("=", 1)
            out[k.strip()] = Path(v.strip())
            continue
        p = Path(item)
        k2 = infer_slice_name(p)
        if k2 is None:
            raise ValueError(f"Cannot infer slice name from path: {item}. Use slice=path format.")
        out[k2] = p
    return out


def main():
    args = parse_args()
    gt_path = Path(args.gt)
    if not gt_path.exists():
        raise FileNotFoundError(gt_path)

    gt = parse_gt_tolerant(gt_path)
    if not gt:
        raise RuntimeError(f"Failed to parse GT from: {gt_path}")

    pred_map = parse_pred_map(args.pred)
    if not pred_map:
        raise RuntimeError("--pred is required at least once.")

    slices = [s.strip() for s in str(args.slices).split(",") if s.strip()]
    report = {
        "gt_path": str(gt_path),
        "long_threshold_seconds": float(args.long_threshold_seconds),
        "long_coverage_threshold": float(args.long_coverage_threshold),
        "early_end_seconds": float(args.early_end_seconds),
        "per_slice": {},
    }

    for name in slices:
        if name not in gt:
            raise RuntimeError(f"Slice {name} not found in GT.")
        if name not in pred_map:
            raise RuntimeError(f"No prediction file specified for {name}.")
        pred_intervals = load_pred_intervals(pred_map[name])
        metrics = eval_slice(
            gt=gt[name],
            pred=pred_intervals,
            long_threshold=float(args.long_threshold_seconds),
            long_cov_thr=float(args.long_coverage_threshold),
            early_end_sec=float(args.early_end_seconds),
        )
        report["per_slice"][name] = {
            "pred_path": str(pred_map[name]),
            "metrics": metrics,
        }

    total_gt_dur = 0.0
    total_overlap_dur = 0.0
    long_total_dur = 0.0
    long_miss_dur = 0.0
    long_ok = 0
    long_cnt = 0
    all_cov: List[float] = []
    early_num = 0
    early_den = 0
    for name in slices:
        pred_intervals = load_pred_intervals(pred_map[name])
        for g in gt[name]:
            dur = max(1e-6, g[1] - g[0])
            cov = coverage_of_gt(g, pred_intervals)
            all_cov.append(cov)
            total_gt_dur += dur
            total_overlap_dur += cov * dur
            if dur >= float(args.long_threshold_seconds):
                long_total_dur += dur
                long_miss_dur += (1.0 - cov) * dur
                long_cnt += 1
                if cov >= float(args.long_coverage_threshold):
                    long_ok += 1
            bm = best_match(g, pred_intervals)
            if bm is not None and overlap(g, bm) > 0:
                early_den += 1
                if g[1] - bm[1] >= float(args.early_end_seconds):
                    early_num += 1

    overall = {
        "duration_weighted_recall": round(float(total_overlap_dur / max(1e-6, total_gt_dur)), 6),
        "long_rally_recall": round(float(long_ok / long_cnt) if long_cnt > 0 else 0.0, 6),
        "long_missed_duration_ratio": round(float(long_miss_dur / max(1e-6, long_total_dur)), 6),
        "coverage_mean": round(float(np.mean(all_cov)) if all_cov else 0.0, 6),
        "coverage_p50": round(float(np.quantile(all_cov, 0.50)) if all_cov else 0.0, 6),
        "coverage_p75": round(float(np.quantile(all_cov, 0.75)) if all_cov else 0.0, 6),
        "coverage_ge_0.8_ratio": round(float(np.mean(np.asarray(all_cov) >= 0.8)) if all_cov else 0.0, 6),
        "early_end_rate": round(float(early_num / early_den) if early_den > 0 else 0.0, 6),
    }
    report["overall"] = overall

    print("[Overall]", overall)
    for name in slices:
        print(f"[{name}]", report["per_slice"][name]["metrics"])

    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[Output] {out}")


if __name__ == "__main__":
    main()




