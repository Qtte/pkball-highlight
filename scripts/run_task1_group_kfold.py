#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Run group-based cross-validation for Task1 Stage-A training, grouped by match_id."
        )
    )
    p.add_argument("--cache-manifest", default="cache/task1_v2_v1/manifest.csv")
    p.add_argument("--output-dir", default="runs/task1_group_kfold")
    p.add_argument("--mode", choices=["kfold", "loo"], default="loo")
    p.add_argument("--num-folds", type=int, default=5, help="Used only when mode=kfold.")
    p.add_argument("--seed", type=int, default=9)
    p.add_argument("--python-exe", default=sys.executable)
    p.add_argument("--train-script", default="scripts/train_task1_stage_a.py")

    # forwarded training args
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-epochs", type=int, default=30)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--ff-dim", type=int, default=256)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--num-classes", type=int, default=3)
    p.add_argument("--target-mode", choices=["multiclass", "ordinal"], default="multiclass")
    p.add_argument(
        "--ordinal-threshold-mode",
        choices=["fixed", "val_macro_f1", "val_class1_f1"],
        default="fixed",
    )
    p.add_argument("--ordinal-threshold-step", type=float, default=0.02)
    p.add_argument("--ordinal-threshold-min", type=float, default=0.2)
    p.add_argument("--ordinal-threshold-max", type=float, default=0.8)
    p.add_argument("--label-column", default="highlight_label")
    p.add_argument("--class-weight-mode", choices=["none", "balanced"], default="balanced")
    p.add_argument("--aux-loss-mode", choices=["none", "constant", "schedule"], default="none")
    p.add_argument("--aux-lambda-term", type=float, default=0.1)
    p.add_argument("--aux-lambda-intensity", type=float, default=0.1)
    p.add_argument(
        "--fusion-mode",
        choices=["concat", "pose_guided", "kinematics_guided", "late_fusion", "cross_attn", "gmu"],
        default="concat",
    )
    p.add_argument(
        "--model-arch",
        choices=["transformer", "lstm", "tsn", "slowfast"],
        default="transformer",
    )
    p.add_argument("--tsn-segments", type=int, default=3)
    p.add_argument("--slowfast-alpha", type=int, default=4)
    p.add_argument(
        "--modalities",
        default="audio,kinematics,trajectory",
        help=(
            "Comma-separated active modalities from {audio,kinematics,trajectory}. "
            "Legacy aliases {pose,spatial} are still accepted."
        ),
    )
    p.add_argument(
        "--modality-dropout-prob",
        type=float,
        default=0.0,
        help="Drop probability for modality-dropout baseline (training only).",
    )
    p.add_argument(
        "--ball-quality-gate",
        choices=["none", "ratio", "learned_no_quality", "shuffled", "hard_filter"],
        default="none",
        help="Quality-aware gate for trajectory(Ball) branch.",
    )
    p.add_argument(
        "--ball-gate-source",
        choices=["visible", "missing"],
        default="visible",
        help="Quality source for ball gate.",
    )
    p.add_argument(
        "--ball-gate-min",
        type=float,
        default=0.2,
        help="Minimum gate weight when ball quality is low.",
    )
    p.add_argument(
        "--ball-hard-thr",
        type=float,
        default=0.5,
        help="Threshold for hard_filter quality gate.",
    )
    p.add_argument(
        "--ball-visible-index",
        type=int,
        default=0,
        help="Trajectory feature index interpreted as ball-visible proxy.",
    )
    p.add_argument(
        "--ball-missing-index",
        type=int,
        default=1,
        help="Trajectory feature index interpreted as ball-missing proxy.",
    )
    p.add_argument("--normalize", action="store_true")
    p.add_argument("--no-normalize", action="store_false", dest="normalize")
    p.set_defaults(normalize=True)
    p.add_argument("--save-last", action="store_true")
    return p.parse_args()


def read_manifest(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_manifest(path: Path, rows: List[Dict[str, str]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def chunk_list(items: List[str], k: int) -> List[List[str]]:
    out: List[List[str]] = [[] for _ in range(k)]
    for i, x in enumerate(items):
        out[i % k].append(x)
    return out


def build_folds(match_ids: List[str], mode: str, num_folds: int, seed: int) -> List[Tuple[List[str], List[str], List[str]]]:
    mids = list(match_ids)
    rng = random.Random(seed)
    rng.shuffle(mids)

    if mode == "loo":
        folds: List[Tuple[List[str], List[str], List[str]]] = []
        n = len(mids)
        for i, test_mid in enumerate(mids):
            rest = [m for m in mids if m != test_mid]
            if not rest:
                continue
            val_mid = rest[i % len(rest)]
            train = [m for m in rest if m != val_mid]
            folds.append((train, [val_mid], [test_mid]))
        return folds

    k = max(2, min(int(num_folds), len(mids)))
    groups = [g for g in chunk_list(mids, k) if g]
    k = len(groups)
    folds = []
    for i in range(k):
        test = groups[i]
        val = groups[(i + 1) % k]
        train: List[str] = []
        for j, g in enumerate(groups):
            if j in {i, (i + 1) % k}:
                continue
            train.extend(g)
        if not train:
            # fallback when match count is very small: use all except test for train, and choose one val from train
            train = [m for m in mids if m not in test]
            if train:
                val = [train[0]]
                train = train[1:] if len(train) > 1 else train
        folds.append((train, val, test))
    return folds


def format_split_counts(rows: List[Dict[str, str]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for r in rows:
        s = str(r.get("split", "")).strip().lower()
        out[s] = out.get(s, 0) + 1
    return out


def run_cmd(cmd: List[str], cwd: Path) -> None:
    print("[Run]", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]

    manifest_path = (repo_root / args.cache_manifest).resolve() if not Path(args.cache_manifest).is_absolute() else Path(args.cache_manifest)
    out_dir = (repo_root / args.output_dir).resolve() if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_manifest(manifest_path)
    if not rows:
        raise RuntimeError(f"empty manifest: {manifest_path}")
    fieldnames = list(rows[0].keys())

    mids = sorted({str(r["match_id"]).strip() for r in rows if str(r.get("match_id", "")).strip()})
    if len(mids) < 3:
        raise RuntimeError(f"need at least 3 matches for CV, got: {mids}")

    folds = build_folds(mids, mode=str(args.mode), num_folds=int(args.num_folds), seed=int(args.seed))
    if not folds:
        raise RuntimeError("failed to build folds")

    fold_results: List[Dict[str, object]] = []
    metrics_table: List[Dict[str, float]] = []

    train_script = (repo_root / args.train_script).resolve() if not Path(args.train_script).is_absolute() else Path(args.train_script)
    if not train_script.exists():
        raise FileNotFoundError(f"train script not found: {train_script}")

    for fold_idx, (train_mids, val_mids, test_mids) in enumerate(folds, start=1):
        split_map: Dict[str, str] = {}
        for m in train_mids:
            split_map[m] = "train"
        for m in val_mids:
            split_map[m] = "val"
        for m in test_mids:
            split_map[m] = "test"

        fold_rows: List[Dict[str, str]] = []
        for r in rows:
            m = str(r.get("match_id", "")).strip()
            if m not in split_map:
                continue
            rr = dict(r)
            rr["split"] = split_map[m]
            fold_rows.append(rr)

        counts = format_split_counts(fold_rows)
        if counts.get("train", 0) == 0 or counts.get("val", 0) == 0 or counts.get("test", 0) == 0:
            print(f"[Skip fold {fold_idx}] invalid split counts: {counts}")
            continue

        fold_dir = out_dir / f"fold_{fold_idx:02d}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        fold_manifest = fold_dir / "manifest_fold.csv"
        write_manifest(fold_manifest, fold_rows, fieldnames=fieldnames)

        run_out = fold_dir / "run"
        cmd = [
            str(args.python_exe),
            str(train_script),
            "--cache-manifest",
            str(fold_manifest),
            "--output-dir",
            str(run_out),
            "--seed",
            str(int(args.seed) + fold_idx),
            "--device",
            str(args.device),
            "--batch-size",
            str(int(args.batch_size)),
            "--num-epochs",
            str(int(args.num_epochs)),
            "--num-workers",
            str(int(args.num_workers)),
            "--lr",
            str(float(args.lr)),
            "--weight-decay",
            str(float(args.weight_decay)),
            "--dropout",
            str(float(args.dropout)),
            "--hidden-dim",
            str(int(args.hidden_dim)),
            "--ff-dim",
            str(int(args.ff_dim)),
            "--num-layers",
            str(int(args.num_layers)),
            "--num-heads",
            str(int(args.num_heads)),
            "--num-classes",
            str(int(args.num_classes)),
            "--target-mode",
            str(args.target_mode),
            "--ordinal-threshold-mode",
            str(args.ordinal_threshold_mode),
            "--ordinal-threshold-step",
            str(float(args.ordinal_threshold_step)),
            "--ordinal-threshold-min",
            str(float(args.ordinal_threshold_min)),
            "--ordinal-threshold-max",
            str(float(args.ordinal_threshold_max)),
            "--label-column",
            str(args.label_column),
            "--class-weight-mode",
            str(args.class_weight_mode),
            "--aux-loss-mode",
            str(args.aux_loss_mode),
            "--aux-lambda-term",
            str(float(args.aux_lambda_term)),
            "--aux-lambda-intensity",
            str(float(args.aux_lambda_intensity)),
            "--fusion-mode",
            str(args.fusion_mode),
            "--model-arch",
            str(args.model_arch),
            "--tsn-segments",
            str(int(args.tsn_segments)),
            "--slowfast-alpha",
            str(int(args.slowfast_alpha)),
            "--modalities",
            str(args.modalities),
            "--modality-dropout-prob",
            str(float(args.modality_dropout_prob)),
            "--ball-quality-gate",
            str(args.ball_quality_gate),
            "--ball-gate-source",
            str(args.ball_gate_source),
            "--ball-gate-min",
            str(float(args.ball_gate_min)),
            "--ball-hard-thr",
            str(float(args.ball_hard_thr)),
            "--ball-visible-index",
            str(int(args.ball_visible_index)),
            "--ball-missing-index",
            str(int(args.ball_missing_index)),
        ]
        if bool(args.normalize):
            cmd.append("--normalize")
        else:
            cmd.append("--no-normalize")
        if bool(args.save_last):
            cmd.append("--save-last")

        run_cmd(cmd, cwd=repo_root)

        m_path = run_out / "metrics.json"
        if not m_path.exists():
            raise FileNotFoundError(f"fold metrics missing: {m_path}")
        m = json.loads(m_path.read_text(encoding="utf-8"))

        test = m["test"]
        one = {
            "fold": float(fold_idx),
            "best_epoch": float(m.get("best_epoch", 0)),
            "best_val_macro_f1": float(m.get("best_val_macro_f1", 0.0)),
            "test_accuracy": float(test.get("accuracy", 0.0)),
            "test_macro_f1": float(test.get("macro_f1", 0.0)),
            "test_weighted_f1": float(test.get("weighted_f1", 0.0)),
            "test_class1_f1": float(test.get("class1_f1", 0.0)),
        }
        metrics_table.append(one)
        fold_results.append(
            {
                "fold_index": fold_idx,
                "train_match_ids": train_mids,
                "val_match_ids": val_mids,
                "test_match_ids": test_mids,
                "split_counts": counts,
                "metrics_path": str(m_path),
                "metrics": one,
            }
        )

    if not metrics_table:
        raise RuntimeError("no successful folds")

    def agg(key: str) -> Dict[str, float]:
        vals = np.asarray([float(r[key]) for r in metrics_table], dtype=np.float64)
        return {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=0)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }

    summary = {
        "mode": str(args.mode),
        "num_folds_requested": int(args.num_folds),
        "num_folds_completed": len(metrics_table),
        "match_ids": mids,
        "aggregate_test": {
            "accuracy": agg("test_accuracy"),
            "macro_f1": agg("test_macro_f1"),
            "weighted_f1": agg("test_weighted_f1"),
            "class1_f1": agg("test_class1_f1"),
        },
        "aggregate_val": {
            "best_val_macro_f1": agg("best_val_macro_f1"),
        },
        "folds": fold_results,
    }

    summary_json = out_dir / "cv_summary.json"
    summary_csv = out_dir / "cv_fold_metrics.csv"
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "fold",
            "best_epoch",
            "best_val_macro_f1",
            "test_accuracy",
            "test_macro_f1",
            "test_weighted_f1",
            "test_class1_f1",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in metrics_table:
            w.writerow(r)

    print(f"[Done] folds={len(metrics_table)}")
    print(f"[Aggregate test macro_f1] mean={summary['aggregate_test']['macro_f1']['mean']:.4f} std={summary['aggregate_test']['macro_f1']['std']:.4f}")
    print(f"[Output] {summary_json}")
    print(f"[Output] {summary_csv}")


if __name__ == "__main__":
    main()
